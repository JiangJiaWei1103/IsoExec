"""Check 4 -- the weight-bytes digest: what a sync actually moved, recomputed by the receiver.

This is the check with no predecessor, and the one that would have caught the only real production
divergence: a weight sync that delivered different bytes than it emitted. The handshake proves the
two sides resolved the same composition; nothing proved they held the same numbers.

**Hashed per emitted shard, at the destination layout.** ``sync/weights.extract_weights``
already yields exactly the bytes the destination rank receives. Hashing the logical full tensor
instead would need an all-gather over the engine's TP group per tensor on the receiver and a full
materialization on the sender that ``CrossEPGather`` deliberately avoids -- and it would not
localize a corrupt shard. Per-shard costs zero extra movement, and a receiver-side reshard or a
silent cast then SHOWS UP as a mismatch, which is the point.

**Order-independent.** ``yield_dtype_bucketed_chunks`` reorders tensors by dtype bucket, so emission
order is not arrival order. The digest is therefore a per-tensor leaf plus a sha256 root over the
leaves sorted by name: two integer sums in any order give the same bits, and the root sees a
canonical sequence whatever the wire did.

**Integer arithmetic on the tensor's own device.** The leaf is two independent 64-bit lanes of
``(u64_lanes * ODD_k + seed(name) + index * STRIDE_k).sum()`` evaluated in ``int64``. Integer
addition is associative, so any reduction order -- any block size, any GPU -- gives identical bits,
and the whole thing is memory-bound: about 5 ms for the ~9 GB a trainer rank emits at 35B. A CPU
sha256 over the same bytes (which is what SGLang's loader used to do, via ``.cpu()``) is 5-6
seconds per rank per sync.

The payload carries two uint8 sentinel tensors LAST, in their own tiny dtype bucket: our
``weight_version`` (``f"{run_id}:{global_step}"``) and the 32-byte root. The receiver verifies the
root, the tensor count, and that the version is strictly newer than the last one it applied.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Iterator, Mapping, Sequence

import torch

from . import Refusal

SENTINEL_PREFIX = "__isoexec__/"
SENTINEL_VERSION = SENTINEL_PREFIX + "weight_version"
SENTINEL_DIGEST = SENTINEL_PREFIX + "weights_digest"
#: The SENDER'S CHECK MESSAGE, riding the payload as uint8 JSON. The vLLM path does not need this --
#: ``WeightSyncInitInfo`` has a field for it -- but SGLang's ``update_weights_from_tensor`` carries
#: named tensors and nothing else, and the model lives in the scheduler SUBPROCESS, so the payload is
#: the only channel from the trainer to the process that resolved the engine's table.
SENTINEL_HANDSHAKE = SENTINEL_PREFIX + "handshake"
SENTINEL_CHUNK_HASHES = SENTINEL_PREFIX + "chunk_hashes"
#: Every ``__isoexec__/`` name a receiver may see. One elsewhere is a sender this build does not know.
KNOWN_SENTINELS = (SENTINEL_VERSION, SENTINEL_DIGEST, SENTINEL_HANDSHAKE, SENTINEL_CHUNK_HASHES)

#: Two odd 64-bit multipliers (MMIX and PCG's, both odd, so multiplication is a bijection on the
#: 64-bit ring and no lane collapses). Two independent lanes give a 128-bit leaf.
_K1 = 0x2545F4914F6CDD1D
_K2 = 0x5851F42D4C957F2D
#: Position strides, also odd. They enter MULTIPLICATIVELY (lane 1) and through an XOR (lane 2):
#: an additive position term would cancel out of the sum and a permutation of a tensor's own words
#: would hash equal, which is exactly the corruption a shard-wise transport can produce.
_S1 = 0x9E3779B97F4A7C1 * 2 + 1
_S2 = 0xBF58476D1CE4E5B * 2 + 1
_C2 = 0x1D8E4E27C47D124
_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1
#: Lanes per reduction block. Bounds the temporary at 128 MiB whatever the tensor's size, which
#: matters during a weight sync; integer sums are associative, so blocking cannot change the bits.
_BLOCK = 1 << 24


class WeightDigestMismatch(Refusal):
    """The bytes that arrived are not the bytes that were sent."""


def _wrap64(value: int) -> int:
    """A Python int as the int64 torch would hold, two's complement."""
    value &= (1 << 64) - 1
    return value - (1 << 64) if value > _I64_MAX else value


def _seed(name: str) -> int:
    """A per-name 64-bit constant, so two identically valued tensors do not hash the same."""
    return _wrap64(int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big"))


def _int64_lanes(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bytes as int64 lanes, zero-padded to a multiple of 8. No dtype semantics survive."""
    flat = t.detach().reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    raw = flat.view(torch.uint8)
    remainder = (-raw.numel()) % 8
    if remainder:
        raw = torch.cat([raw, torch.zeros(remainder, dtype=torch.uint8, device=raw.device)])
    try:
        return raw.view(torch.int64)
    except RuntimeError:
        # A shard whose storage offset is not 8-byte aligned; one copy, then the same view.
        return raw.clone().view(torch.int64)


def tensor_digest(t: torch.Tensor, name: str) -> bytes:
    """A 16-byte leaf over ``t``'s bytes: two int64 lanes, order-independent, computed on ``t``'s device.

    Empty tensors are legal and hash to the name's own seed pair, so an emitted-but-empty shard is
    still distinguishable from an absent one.
    """
    lanes = _int64_lanes(t)
    seed = _seed(name)
    acc1 = torch.zeros((), dtype=torch.int64, device=lanes.device)
    acc2 = torch.zeros((), dtype=torch.int64, device=lanes.device)
    total = lanes.numel()
    for start in range(0, max(total, 1), _BLOCK):
        block = lanes[start : start + _BLOCK]
        if block.numel() == 0:
            break
        index = torch.arange(start, start + block.numel(), dtype=torch.int64, device=lanes.device)
        acc1 += (block * (_K1 + index * _S1)).sum()
        acc2 += ((block ^ (index * _S2 + _C2)) * _K2).sum()
    h1 = _wrap64(int(acc1.item()) + seed)
    h2 = _wrap64(int(acc2.item()) + _wrap64(seed * _K2))
    return (h1 & ((1 << 64) - 1)).to_bytes(8, "big") + (h2 & ((1 << 64) - 1)).to_bytes(8, "big")


class WeightDigest:
    """An order-independent rolling digest over ``(name, tensor)`` pairs.

    ``update`` is called once per tensor, on whatever device it is on and BEFORE any cast or
    reshard. ``hexdigest`` folds the leaves in name order, so sender and receiver agree without
    agreeing on the wire order.
    """

    __slots__ = ("_leaves",)

    def __init__(self) -> None:
        self._leaves: dict[str, bytes] = {}

    def update(self, name: str, t: torch.Tensor) -> None:
        """Record one tensor. A repeated name is a refusal: a sync sends each tensor once."""
        if name in self._leaves:
            raise WeightDigestMismatch(
                f"digests.weights: {name!r} appeared twice in one weight sync; each tensor is emitted once"
            )
        self._leaves[name] = _leaf_line(name, t) + tensor_digest(t, name)

    def check_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Refuse if a live tensor differs from its recorded applied-state leaf."""
        leaf = _leaf_line(name, tensor) + tensor_digest(tensor, name)
        if self._leaves.get(name) != leaf:
            raise WeightDigestMismatch(
                f"digests.weights: applied tensor {name!r} changed after sync"
            )

    def merge(self, other: WeightDigest) -> None:
        """Merge disjoint chunk receipts without reading the tensors again."""
        duplicates = self._leaves.keys() & other._leaves.keys()
        if duplicates:
            raise WeightDigestMismatch(f"digests.weights: duplicate chunk tensors: {sorted(duplicates)[:8]}")
        self._leaves.update(other._leaves)

    @property
    def count(self) -> int:
        """How many tensors this digest has seen."""
        return len(self._leaves)

    def hexdigest(self) -> str:
        """sha256 over the leaves in name order, with the count folded in."""
        root = hashlib.sha256()
        root.update(f"isoexec/weights/1|{len(self._leaves)}\n".encode("utf-8"))
        for name in sorted(self._leaves):
            root.update(self._leaves[name])
        return root.hexdigest()


def _leaf_line(name: str, t: torch.Tensor) -> bytes:
    """The identity half of a leaf: name, dtype and shape, so a mis-shaped shard cannot hash equal."""
    return f"{name}|{t.dtype}|{tuple(t.shape)}|".encode("utf-8")


def digest_of(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    """The rolling digest of a whole ``(name, tensor)`` sequence, as hex."""
    digest = WeightDigest()
    for name, t in items:
        digest.update(name, t)
    return digest.hexdigest()


def encode_json(document: Mapping[str, object], *, device=None) -> torch.Tensor:
    """A JSON document as a uint8 tensor -- how a message rides a named-tensor payload."""
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8, device=device if device is not None else torch.device("cpu"))


def sentinel_bytes(name: str, t: torch.Tensor) -> bytes:
    """Validate metadata before decoding; no dtype conversion can repair a wire mismatch."""
    if name not in KNOWN_SENTINELS:
        raise WeightDigestMismatch(f"digests.weights: unknown sentinel entry {name!r}")
    if t.dtype != torch.uint8 or t.ndim != 1:
        raise WeightDigestMismatch(f"{name}: sentinel must be a one-dimensional uint8 tensor")
    if name == SENTINEL_DIGEST and t.numel() != 32:
        raise WeightDigestMismatch(f"{name}: digest must contain 32 bytes")
    return bytes(t.detach().cpu().tolist())


def decode_json(t: torch.Tensor) -> dict:
    """Decode a validated handshake sentinel."""
    try:
        result = json.loads(sentinel_bytes(SENTINEL_HANDSHAKE, t).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WeightDigestMismatch("handshake: invalid JSON sentinel") from exc
    if not isinstance(result, dict):
        raise WeightDigestMismatch("handshake: JSON sentinel must contain an object")
    return result


def sentinels(weight_version: str, digest_hex: str, *, device=None) -> list[tuple[str, torch.Tensor]]:
    """The two uint8 sentinel entries, in the order they ride the wire (version, then digest)."""
    dev = device if device is not None else torch.device("cpu")
    version = torch.tensor(list(weight_version.encode("utf-8")), dtype=torch.uint8, device=dev)
    root = torch.tensor(list(bytes.fromhex(digest_hex)), dtype=torch.uint8, device=dev)
    return [(SENTINEL_VERSION, version), (SENTINEL_DIGEST, root)]


def digest_stream(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    weight_version: str,
    receipt: dict | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield every ``(name, tensor)`` unchanged, then the two sentinels LAST.

    A generator on purpose: the sender streams shards it never holds all of at once, and the digest
    is complete only when the last one has gone by. The sentinels land in their own uint8 dtype
    bucket, so a bucketing emitter keeps them at the end of the wire too.

    ``receipt``, when given, is filled with ``{"weight_version", "digest", "count"}`` at the moment
    the digest closes -- the sender's own record of what it emitted, so its next handshake can say
    which weights it is scoring with instead of the receiver being the only side that knows.
    """
    digest = WeightDigest()
    device = None
    for name, t in weights:
        digest.update(name, t)
        if device is None:
            device = t.device
        yield name, t
    root = digest.hexdigest()
    if receipt is not None:
        receipt.clear()
        receipt.update({"weight_version": weight_version, "digest": root, "count": digest.count})
    yield from sentinels(weight_version, root, device=device)


def split_payload(
    items: Iterable[tuple[str, torch.Tensor]],
) -> tuple[list[tuple[str, torch.Tensor]], str | None, str | None]:
    """``(tensors, weight_version, digest_hex)``; an unknown ``__isoexec__/`` entry refuses."""
    payload: list[tuple[str, torch.Tensor]] = []
    version: str | None = None
    digest_hex: str | None = None
    seen = set()
    for name, t in items:
        if not name.startswith(SENTINEL_PREFIX):
            payload.append((name, t))
            continue
        if name in seen:
            raise WeightDigestMismatch(f"digests.weights: duplicate sentinel {name!r}")
        seen.add(name)
        raw = sentinel_bytes(name, t)
        if name == SENTINEL_VERSION:
            try:
                version = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise WeightDigestMismatch("weight_version: invalid UTF-8 sentinel") from exc
        elif name == SENTINEL_DIGEST:
            digest_hex = raw.hex()
        else:
            decode_json(t)
    return payload, version, digest_hex


def _version_key(version: str) -> tuple[str, int]:
    """``"run:step"`` split into its run id and step. A version with no step sorts as step 0."""
    run, _, step = version.rpartition(":")
    try:
        return run, int(step)
    except ValueError:
        return version, 0


def is_newer(version: str, last_version: str) -> bool:
    """Is ``version`` a legal successor of ``last_version``?

    Within one run the step must strictly increase -- re-applying a sync would leave the engine on
    weights the trainer has already moved past. A different run id is always accepted: a fresh run
    restarts the counter and the two processes were rebuilt together.
    """
    run, step = _version_key(version)
    last_run, last_step = _version_key(last_version)
    return run != last_run or step > last_step


def verify(
    received: WeightDigest,
    *,
    digest: str | None,
    version: str | None,
    last_version: str | None,
) -> str:
    """Judge a received sync BEFORE any parameter is written; returns the accepted ``weight_version``.

    Refuses an absent sentinel (a sender that did not stream through :func:`digest_stream` proves
    nothing), a digest disagreement, and a version that is not strictly newer than the last applied.
    """
    if digest is None:
        raise WeightDigestMismatch(
            f"digests.weights: no {SENTINEL_DIGEST!r} entry; the sender must stream through digest_stream()"
        )
    if version is None:
        raise WeightDigestMismatch(
            f"digests.weights: no {SENTINEL_VERSION!r} entry; every sync carries the version it produced"
        )
    ours = received.hexdigest()
    if ours != digest:
        raise WeightDigestMismatch(
            f"digests.weights: local={ours[:16]}... peer={digest[:16]}... over {received.count} tensors; "
            f"the bytes that arrived are not the bytes that were sent"
        )
    if last_version is not None and not is_newer(version, last_version):
        raise Refusal(
            f"weight_version: local={last_version!r} peer={version!r}; a sync must be strictly newer than "
            f"the last one applied"
        )
    return version


def digest_received(items: Sequence[tuple[str, torch.Tensor]]) -> tuple[WeightDigest, str | None, str | None]:
    """Split the sentinels off, hash what remains, and return ``(digest, version, digest_hex)``."""
    payload, version, digest_hex = split_payload(items)
    received = WeightDigest()
    for name, t in payload:
        received.update(name, t)
    return received, version, digest_hex


__all__ = [
    "KNOWN_SENTINELS",
    "SENTINEL_CHUNK_HASHES",
    "SENTINEL_DIGEST",
    "SENTINEL_HANDSHAKE",
    "SENTINEL_PREFIX",
    "SENTINEL_VERSION",
    "WeightDigest",
    "WeightDigestMismatch",
    "decode_json",
    "digest_of",
    "encode_json",
    "digest_received",
    "digest_stream",
    "is_newer",
    "sentinels",
    "split_payload",
    "tensor_digest",
    "verify",
]
