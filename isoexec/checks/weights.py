"""Check 4 -- the weight-bytes digest: what a sync actually moved, recomputed by the receiver.

This is the check with no predecessor, and the one that would have caught the only real production
divergence: a weight sync that delivered different bytes than it emitted. The handshake proves the
two sides resolved the same composition; nothing proved they held the same numbers.

**Hashed per emitted shard, at the destination layout.** ``sync/weights.extract_weights``
already yields exactly the bytes the destination rank receives. Hashing the logical full tensor
instead would need an all-gather over the engine's TP group per tensor on the receiver and a full
materialization on the sender that ``CrossEPGather`` deliberately avoids -- and it would not
localize a corrupt shard. Per-shard auditing avoids extra distributed reconstruction collectives;
the SHA-256 implementation still transfers audited device bytes to the CPU. A receiver-side
reshard or silent cast then SHOWS UP as a mismatch, which is the point.

**Order-independent arrival, ordered bytes.** Tensor leaves are SHA-256 over framed metadata
and the actual bytes in logical C order. The root folds leaves sorted by name, so bucketing cannot
change it. Reordering bytes within one tensor does change its leaf.

**Bounded CPU hashing.** Device tensors and non-contiguous views are read in at most 4 MiB pieces;
there is no full-tensor CPU copy or non-contiguous flatten. This transfers every audited byte to
the CPU and costs CPU hashing and device synchronization. CUDA throughput is not inferred from
the former integer checksum. Schema 2 replaces that checksum; mixed-schema peers fail closed.

The payload carries two uint8 sentinel tensors LAST, in their own tiny dtype bucket: our
``weight_version`` (``f"{run_id}:{global_step}"``) and the 32-byte root. The receiver verifies the
root, the tensor count, and that the version is strictly newer than the last one it applied.
"""

from __future__ import annotations

import hashlib
import json
import sys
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
#: Every ``__isoexec__/`` name a receiver may see. One elsewhere is a sender this build does not know.
KNOWN_SENTINELS = (SENTINEL_VERSION, SENTINEL_DIGEST, SENTINEL_HANDSHAKE)

WEIGHTS_DIGEST_SCHEMA = "isoexec/weights/2"
_HASH_BLOCK_BYTES = 4 << 20


class WeightDigestMismatch(Refusal):
    """The bytes that arrived are not the bytes that were sent."""


def _byte_chunks(tensor: torch.Tensor, *, host: bool = True) -> Iterator[torch.Tensor]:
    """Materialize bounded C-order pieces, with identical cuts for equal shapes."""
    if tensor.is_meta or tensor.layout != torch.strided or tensor.is_quantized:
        raise WeightDigestMismatch("digests.weights: byte auditing requires a real, strided, unquantized tensor")
    value = tensor.detach()
    limit = max(1, _HASH_BLOCK_BYTES // value.element_size())
    if value.numel() <= limit:
        flat = value.resolve_conj().resolve_neg().contiguous().reshape(-1)
        # Singleton/empty views can be contiguous while retaining stride 0/2.
        # A dtype-changing view still requires unit stride, even for one word.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        raw = flat.view(torch.uint8)
        yield raw.cpu() if host else raw
        return
    # Split the first non-singleton dimension, preserving C-order. In
    # particular, a column slice is copied in tiles rather than flattened into
    # an allocation as large as its complete logical tensor.
    dim = next(index for index, size in enumerate(value.shape) if size > 1)
    width = max(1, limit // (value.numel() // value.shape[dim]))
    for start in range(0, value.shape[dim], width):
        yield from _byte_chunks(value.narrow(dim, start, min(width, value.shape[dim] - start)), host=host)


def _tensor_header(tensor: torch.Tensor, name: str) -> bytes:
    metadata = json.dumps({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                           "nbytes": tensor.numel() * tensor.element_size(), "order": "C",
                           "byteorder": sys.byteorder}, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
    return b"isoexec/tensor-bytes/2\0" + len(metadata).to_bytes(8, "big") + metadata


def tensor_digest(t: torch.Tensor, name: str) -> bytes:
    """A 32-byte SHA-256 leaf over metadata and actual C-order tensor bytes.

    Shape, dtype, name, byte count and host byte order are explicit. Strides,
    storage offsets and chunk size do not affect the logical byte sequence.
    Empty tensors retain their complete metadata identity.
    """
    digest = hashlib.sha256(_tensor_header(t, name))
    for chunk in _byte_chunks(t):
        digest.update(memoryview(chunk.numpy()))
    return digest.digest()


def require_tensor_bytes_equal(expected: torch.Tensor, actual: torch.Tensor, *, name: str) -> None:
    """Attest a local copy directly, including signed zero and NaN payload bits."""
    if expected.dtype != actual.dtype or tuple(expected.shape) != tuple(actual.shape):
        raise WeightDigestMismatch(f"digests.weights: copied tensor {name!r} has different shape/dtype")
    for source, destination in zip(_byte_chunks(expected, host=False), _byte_chunks(actual, host=False), strict=True):
        if source.device != destination.device:
            source, destination = source.cpu(), destination.cpu()
        if not torch.equal(source, destination):
            raise WeightDigestMismatch(f"digests.weights: copied tensor {name!r} differs from source bytes")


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
        self._leaves[name] = tensor_digest(t, name)

    def check_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Refuse if a live tensor differs from its recorded applied-state leaf."""
        leaf = tensor_digest(tensor, name)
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
        root.update(WEIGHTS_DIGEST_SCHEMA.encode("ascii") + b"\0" + len(self._leaves).to_bytes(8, "big"))
        for name in sorted(self._leaves):
            root.update(self._leaves[name])
        return root.hexdigest()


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
            f"the bytes that arrived are not the bytes that were sent, or the peer uses a different "
            f"digest schema (required {WEIGHTS_DIGEST_SCHEMA})"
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
    "SENTINEL_DIGEST",
    "SENTINEL_HANDSHAKE",
    "SENTINEL_PREFIX",
    "SENTINEL_VERSION",
    "WeightDigest",
    "WeightDigestMismatch",
    "WEIGHTS_DIGEST_SCHEMA",
    "decode_json",
    "digest_of",
    "encode_json",
    "digest_received",
    "digest_stream",
    "is_newer",
    "require_tensor_bytes_equal",
    "sentinels",
    "split_payload",
    "tensor_digest",
    "verify",
]
