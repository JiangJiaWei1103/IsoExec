"""SGLang weight updates: pause, handshake, apply verified bytes, flush, resume.

The complete and bucketed loaders share :class:`isoexec.sync.receiver.WeightUpdate`.
Local payloads are hashed after copying, replacing the wire hash with proof of the
actual applied bytes. Full logical broadcasts also verify the incoming full stream
and its expected destination slices. Only a complete update publishes a new version
and refreshes derived layouts. A failed transfer must leave generation paused.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable

import torch

from ...checks import Refusal
from ...checks.weights import (
    SENTINEL_DIGEST,
    SENTINEL_HANDSHAKE,
    SENTINEL_PREFIX,
    SENTINEL_VERSION,
    WeightDigest,
    decode_json,
    encode_json,
    sentinel_bytes,
)

logger = logging.getLogger(__name__)

ENGINE_PREFIX = "core_model."
#: Kept as the name this host has always used for the digest sentinel; it IS ``SENTINEL_DIGEST``, so
#: a payload stamped by the Megatron sender and a payload stamped here are the same wire format.
SENTINEL_SHA = SENTINEL_DIGEST
LOADER_PATH = "isoexec.runtimes.sglang.weights.direct_loader"
FULL_LOADER_PATH = "isoexec.runtimes.sglang.weights.full_direct_loader"


class WeightUpdateRefused(Refusal):
    """The update could not be accepted. The loader validates shapes and dtypes before writing; the protocol driver
    leaves generation paused if an error occurs after the update starts.

    A :class:`~..checks.Refusal`, because that is what it is -- check 4 refusing on this host. It
    keeps its own name because the protocol driver catches it by type to distinguish "the gate said
    no" from "the RPC fell over", and it keeps ``Refusal``'s rule that the message names its field.
    """


# ======================================================================================================
# names
# ======================================================================================================


def logical_name(name: str) -> str:
    """Engine or logical spelling -> the logical FQN."""
    for pre in ("module.", ENGINE_PREFIX, "unimodel."):
        if name.startswith(pre):
            name = name[len(pre) :]
    return name


def engine_param_name(name: str) -> str:
    """Logical or engine spelling -> the wrapper's ``named_parameters()`` key."""
    return ENGINE_PREFIX + logical_name(name)


# ======================================================================================================
# checksum
# ======================================================================================================


def checksum(named_tensors: Iterable[tuple[str, torch.Tensor]]) -> bytes:
    """The 32-byte weight digest over the canonical stream, keyed by LOGICAL name.

    Delegates to ``checks.weights.WeightDigest``: order-independent by construction (the root folds
    the per-tensor leaves in name order), computed on whatever device the tensors arrived on, and
    identical to what the sender computed over the bytes it emitted. Sentinel entries are excluded --
    they carry the digest, they are not part of it.
    """
    digest = WeightDigest()
    for name, t in named_tensors:
        if name.startswith(SENTINEL_PREFIX):
            continue
        digest.update(logical_name(name), t)
    return bytes.fromhex(digest.hexdigest())


def stamp(
    named_tensors: list[tuple[str, torch.Tensor]],
    weight_version: str,
    device=None,
    handshake: dict | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """The sender's half: canonical names, the two digest sentinels, and the sender's CHECK MESSAGE.

    ``handshake`` is ``checks.handshake.handshake(model)`` on the sending side. It rides the payload
    because this host has nowhere else to put it: SGLang's model lives in the scheduler SUBPROCESS,
    so the driver that would stamp an init-info structure is not the process that resolved the
    engine's table, and ``update_weights_from_tensor`` carries named tensors and nothing else. The
    loader judges it BEFORE the checksum -- a composition mismatch is a more useful answer than a
    byte mismatch, and it is the answer that explains one.
    """
    dev = device if device is not None else (named_tensors[0][1].device if named_tensors else "cpu")
    out = [(engine_param_name(n), t) for n, t in named_tensors]
    sha = torch.tensor(list(checksum(named_tensors)), dtype=torch.uint8, device=dev)
    ver = torch.tensor(list(weight_version.encode("utf-8")), dtype=torch.uint8, device=dev)
    out.append((SENTINEL_VERSION, ver))
    out.append((SENTINEL_SHA, sha))
    if handshake is not None:
        out.append((SENTINEL_HANDSHAKE, encode_json(handshake, device=dev)))
    return out


# ======================================================================================================
# the engine-side loader (SGLang custom_weight_loader signature)
# ======================================================================================================


def split_sentinels(named_tensors) -> tuple[list[tuple[str, torch.Tensor]], str | None, bytes | None, dict | None]:
    """``(payload, weight_version, sha, sender handshake)``. An unknown ``__isoexec__/`` name refuses."""
    payload, version, sha, message = [], None, None, None
    seen = set()
    for name, t in named_tensors:
        if not name.startswith(SENTINEL_PREFIX):
            payload.append((name, t))
            continue
        if name in seen:
            raise WeightUpdateRefused(f"digests.weights: duplicate sentinel {name!r}")
        seen.add(name)
        try:
            raw = sentinel_bytes(name, t)
            if name == SENTINEL_VERSION:
                version = raw.decode("utf-8")
            elif name == SENTINEL_SHA:
                sha = raw
            else:
                message = decode_json(t)
        except (Refusal, UnicodeDecodeError) as exc:
            raise WeightUpdateRefused(f"{name}: {exc}") from exc
    return payload, version, sha, message


def direct_loader(model, named_tensors) -> dict:
    """Apply a complete stream of this rank's logical weight shards."""
    return _direct_loader(model, named_tensors, layout="local")


def full_direct_loader(model, named_tensors) -> dict:
    """Apply a complete logical stream broadcast by SGLang to every TP rank."""
    return _direct_loader(model, named_tensors, layout="full")


def _direct_loader(model, named_tensors, *, layout: str) -> dict:
    payload, version, sha, message = split_sentinels(named_tensors)
    if sha is None:
        raise WeightUpdateRefused(f"checksum gate: no {SENTINEL_SHA!r} entry; the sender must use weights.stamp()")
    if version is None:
        raise WeightUpdateRefused(f"no {SENTINEL_VERSION!r} entry; every update carries a weight_version (A32)")
    from ... import api

    if message is None:
        raise WeightUpdateRefused(f"handshake: no {SENTINEL_HANDSHAKE!r} entry")
    api.check(model, message)
    from ...checks.handshake import record_weights, state_of
    from ...checks.weights import is_newer

    last = state_of(model).weight_version
    if not is_newer(version, last):
        raise WeightUpdateRefused(f"weight_version: local={last!r} peer={version!r}; a sync must be strictly newer")
    from ...sync.receiver import WeightUpdate

    update = WeightUpdate(model.core_model, version=version, layout=layout)
    missing = sorted(update.required - {logical_name(name) for name, _ in payload})
    if missing:
        raise WeightUpdateRefused(f"digests.weights: {len(missing)} missing parameters or buffers, e.g. {missing[:3]}")
    try:
        update.apply([(logical_name(name), tensor) for name, tensor in payload], expected_digest=sha.hex())
        receipt = update.finish(sha.hex())
    except Exception as exc:
        raise WeightUpdateRefused(str(exc)) from exc
    record_weights(model, digest=sha.hex(), version=version)
    model._isoexec_applied_weights = receipt
    if hasattr(model, "weight_version"):
        model.weight_version = version
    hook = getattr(model, "on_weights_updated", None)
    if callable(hook):
        hook(version, [logical_name(n) for n, _ in payload])
    report = {"updated": len(payload), "weight_version": version, "sha256": sha.hex()}
    logger.info("[isoexec-sglang] weights updated: %s", report)
    print(
        f"[ISOEXEC-ISOEXEC-SGLANG] update_weights: {len(payload)} tensors, weight_version={version}, sha256={sha.hex()[:16]}...",
        flush=True,
    )
    return report


# ======================================================================================================
# the protocol driver (in-process sglang.Engine)
# ======================================================================================================


PAUSE_MODE = "retract"  # keeps queued requests and permits the cache flush (io_struct.PauseGenerationReqInput)
PAUSE_TIMEOUT_S = 30.0


def _pause_resume(engine, *, mode: str = PAUSE_MODE, timeout_s: float = PAUSE_TIMEOUT_S):
    """``(pause, resume, surface)`` -- callables that pause and continue generation, or
    ``(None, None, "unavailable")``. ``surface`` names WHERE they came from so a report never implies a
    step ran that did not.

    The offline ``Engine`` exposes no pause API of its own; the HTTP server's ``/pause_generation`` and
    ``/continue_generation`` are thin wrappers over the tokenizer manager's coroutines, so this drives
    those on the engine's own event loop. Both are bounded by ``timeout_s``: a pause that cannot be
    taken is REPORTED, never waited on forever.
    """
    p, r = getattr(engine, "pause_generation", None), getattr(engine, "continue_generation", None)
    if callable(p) and callable(r):
        return p, r, "engine"
    tm, loop = getattr(engine, "tokenizer_manager", None), getattr(engine, "loop", None)
    if tm is None or loop is None or not hasattr(tm, "pause_generation"):
        return None, None, "unavailable"
    import asyncio

    from sglang.srt.managers.io_struct import (
        ContinueGenerationReqInput,
        PauseGenerationReqInput,
    )

    def _run(coro):
        return loop.run_until_complete(asyncio.wait_for(coro, timeout=timeout_s))

    def _pause():
        return _run(tm.pause_generation(PauseGenerationReqInput(mode=mode)))

    def _resume():
        return _run(tm.continue_generation(ContinueGenerationReqInput()))

    return _pause, _resume, f"tokenizer_manager(mode={mode})"


HANDSHAKE_MAX_BYTES = 65536


def read_handshake(engine) -> dict:
    """Read the scheduler's check message over SGLang's existing weight metadata RPC."""
    data = engine.get_weights_by_name(SENTINEL_HANDSHAKE, truncate_size=HANDSHAKE_MAX_BYTES)
    if not isinstance(data, list) or not data or len(data) > HANDSHAKE_MAX_BYTES:
        raise WeightUpdateRefused("handshake: engine returned no bounded byte message")
    if any(type(x) is not int or not 0 <= x <= 255 for x in data):
        raise WeightUpdateRefused("handshake: engine metadata must contain uint8 values")
    try:
        message = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WeightUpdateRefused("handshake: engine returned invalid JSON") from exc
    if not isinstance(message, dict):
        raise WeightUpdateRefused("handshake: engine message must be an object")
    return message


def run_update_protocol(
    engine,
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    weight_version: str,
    *,
    sender,
    loader_path: str | None = None,
    layout: str = "local",
    bucket_bytes: int | None = None,
    device: torch.device | None = None,
) -> dict:
    """Pause, check both peers, update, verify the receipt, flush, then resume.

    A failure after the update starts leaves generation paused: the scheduler may have written
    weights before its RPC failed, so resuming would serve an unverified model.
    """
    from ... import api
    from ...checks.handshake import record_weights

    if layout not in ("local", "full"):
        raise WeightUpdateRefused(f"weight_sync.layout: unsupported {layout!r}")
    if bucket_bytes is not None and (layout != "full" or bucket_bytes <= 0):
        raise WeightUpdateRefused("weight_sync.bucket_bytes: positive bound requires layout='full'")
    loader_path = loader_path or (FULL_LOADER_PATH if layout == "full" else LOADER_PATH)
    t0 = time.time()
    pause, resume, how = _pause_resume(engine)
    if pause is None or resume is None:
        raise WeightUpdateRefused("weight_sync.pause: engine exposes no pause/resume protocol")
    pause()
    try:
        api.check(sender, read_handshake(engine))
        sender_message = api.handshake(sender)
        if bucket_bytes is None:
            # Non-streaming path requires complete payload and digest.
            named_tensors = list(named_tensors)
            stamped = stamp(named_tensors, weight_version, device=device, handshake=sender_message)
            digest = next(bytes(t.cpu().tolist()).hex() for name, t in stamped if name == SENTINEL_SHA)
            tensor_count = len(named_tensors)
    except Exception:
        # No update was attempted; the old model and cache are still intact.
        resume()
        raise
    if bucket_bytes is None:
        ok, msg = engine.update_weights_from_tensor(named_tensors=stamped, load_format=loader_path, flush_cache=False)
        if not ok:
            raise WeightUpdateRefused(f"weight_sync.update: engine refused the update: {msg}")
    else:
        def send_bucket(payload, phase, expected_digest=None):
            envelope = stamp_update_chunk(
                payload,
                weight_version,
                phase=phase,
                handshake=sender_message,
                expected_digest=expected_digest,
                device=device,
            )
            accepted, detail = engine.update_weights_from_tensor(
                named_tensors=envelope,
                load_format=STREAMING_FULL_LOADER_PATH,
                flush_cache=False,
            )
            if not accepted:
                raise WeightUpdateRefused(f"weight_sync.{phase}: engine refused: {detail}")

        send_bucket([], "begin")
        weight_digest = WeightDigest()
        tensor_count = 0
        bucket, size = [], 0
        for name, tensor in named_tensors:
            weight_digest.update(logical_name(name), tensor)
            tensor_count += 1
            nbytes = tensor.numel() * tensor.element_size()
            if bucket and size + nbytes > bucket_bytes:
                send_bucket(bucket, "chunk")
                bucket, size = [], 0
            bucket.append((name, tensor))
            size += nbytes
        if bucket:
            send_bucket(bucket, "chunk")
        digest = weight_digest.hexdigest()
        send_bucket([], "end", expected_digest=digest)
        msg = "stream complete"
    peer = read_handshake(engine)
    if peer.get("weight_version") != weight_version or peer.get("digests", {}).get("weights") != digest:
        raise WeightUpdateRefused("weight_sync.receipt: engine did not apply the sent digest and weight_version")
    receipts = peer.get("weight_update", {}).get("ranks")
    if receipts is not None:
        tp = peer["topology"]["tp"]
        if len(receipts) != tp or any(
            row["source_sha256"] != digest
            or row["weight_version"] != weight_version
            or row["updated"] != tensor_count
            for row in receipts
        ):
            raise WeightUpdateRefused("weight_sync.receipt: an engine TP rank did not apply the complete stream")
    record_weights(sender, digest=digest, version=weight_version)
    api.check(sender, peer)
    flushed = engine.flush_cache()
    if not bool(getattr(flushed, "success", flushed)):
        raise WeightUpdateRefused("weight_sync.flush_cache: engine did not flush its cache")
    resume()
    return {
        "weight_version": weight_version,
        "n_tensors": tensor_count,
        "handshake_sent": True,
        "handshake_received": True,
        "applied_ranks": receipts,
        "pause_surface": how,
        "paused": True,
        "update": {"ok": True, "message": str(msg)},
        "flushed": True,
        "resumed": True,
        "wall_s": round(time.time() - t0, 3),
    }


__all__ = [
    "ENGINE_PREFIX",
    "SENTINEL_VERSION",
    "SENTINEL_SHA",
    "LOADER_PATH",
    "FULL_LOADER_PATH",
    "full_direct_loader",
    "WeightUpdateRefused",
    "logical_name",
    "engine_param_name",
    "checksum",
    "SENTINEL_HANDSHAKE",
    "stamp",
    "split_sentinels",
    "direct_loader",
    "run_update_protocol",
    "PAUSE_MODE",
    "STREAMING_FULL_LOADER_PATH",
    "stamp_update_chunk",
    "streaming_full_loader",
]


STREAMING_FULL_LOADER_PATH = "isoexec.runtimes.sglang.weights.streaming_full_loader"


def stamp_update_chunk(
    named_tensors, weight_version: str, *, phase: str, handshake: dict, expected_digest: str | None = None,
    device: torch.device | None = None,
):
    """Envelope one bounded bucket of a paused full-layout weight update.

    Send empty ``begin`` and ``end`` envelopes around the ``chunk`` envelopes.
    A failed update must remain paused until a complete new update replaces it.
    """
    if phase not in ("begin", "chunk", "end"):
        raise WeightUpdateRefused(f"weight_sync.phase: unsupported {phase!r}")
    if phase != "chunk" and named_tensors:
        raise WeightUpdateRefused(f"weight_sync.{phase}: control envelopes must be empty")
    message = dict(handshake)
    message["weight_sync"] = {"phase": phase, "layout": "full", "expected_digest": expected_digest}
    return stamp(named_tensors, weight_version, device=device, handshake=message)


def streaming_full_loader(model, named_tensors) -> dict:
    """Apply a bucketed full-layout update through SGLang's custom loader seam."""
    from ... import api
    from ...checks.handshake import record_weights, state_of
    from ...checks.weights import is_newer
    from ...sync.receiver import WeightUpdate

    payload, version, sha, message = split_sentinels(named_tensors)
    if message is None or version is None or sha is None:
        raise WeightUpdateRefused("weight_sync: each envelope requires handshake, version, and digest")
    control = message.get("weight_sync")
    if not isinstance(control, dict) or control.get("layout") != "full":
        raise WeightUpdateRefused("weight_sync.layout: streaming loader requires an explicit full layout")
    phase = control.get("phase")
    if phase not in ("begin", "chunk", "end"):
        raise WeightUpdateRefused(f"weight_sync.phase: unsupported {phase!r}")
    if phase != "chunk" and checksum(payload) != sha:
        raise WeightUpdateRefused("digests.weights: control checksum differs from sender")
    if phase != "chunk" and payload:
        raise WeightUpdateRefused(f"weight_sync.{phase}: control envelope contains tensors")
    if phase == "begin":
        api.check(model, message)
        if not is_newer(version, state_of(model).weight_version):
            raise WeightUpdateRefused(f"weight_version: {version!r} is not strictly newer")
        # Beginning again is the explicit recovery boundary after a failed partial
        # transfer. Coverage is reset so no bytes from that transfer count as new.
        model._isoexec_stream_update = WeightUpdate(model.core_model, version=version, layout="full")
        return {"phase": phase, "weight_version": version, "updated": 0}
    session = getattr(model, "_isoexec_stream_update", None)
    if not isinstance(session, WeightUpdate) or session.version != version or session.failed:
        raise WeightUpdateRefused("weight_sync.session: no active, healthy begin envelope for this version")
    try:
        if phase == "chunk":
            session.apply([(logical_name(name), tensor) for name, tensor in payload], expected_digest=sha.hex())
        else:
            receipt = session.finish(control.get("expected_digest"))
            record_weights(model, digest=receipt["source_sha256"], version=version)
            model._isoexec_applied_weights = receipt
            model.weight_version = version
            model.on_weights_updated(version, sorted(session.seen))
            del model._isoexec_stream_update
        return {"phase": phase, "weight_version": version, "updated": len(session.seen)}
    except Exception as exc:
        session.failed = True
        if isinstance(exc, WeightUpdateRefused):
            raise
        raise WeightUpdateRefused(str(exc)) from exc
