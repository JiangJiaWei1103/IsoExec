"""SM90 rank-ordered byte movement for vocabulary columns and embedding owners.

Each call owns its output. A trailing group barrier completes every peer read
before the staging buffer can be reused, including one-call CUDA graph replays.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from weakref import ref

import torch
import torch.distributed as dist

_ENABLED = os.environ.get("ISOEXEC_SGLANG_BYTE_GATHER", "1") == "1"
_WIDEN_ENABLED = _ENABLED
_SUPPORTED_WORLDS = (4,)
_MAX_LOCAL_BYTES = 128 << 20
_ADMIT = {}
_POOLS = {}
_CAPTURED = []
_DECLINED = set()
_COUNTS = {"p2p_columns": 0, "p2p_owners": 0, "declined": 0, "capture_skips": 0}
_FIRST_CAPTURE_SKIP = {}
_ADMIT_REASONS = {}
_POOL_EVENTS = []
_CAPTURE_PATHS = {}
_OBSERVATION = ContextVar("isoexec_byte_gather_capture", default=None)


def transport_counts():
    return dict(_COUNTS) | {"first_capture_skip":dict(_FIRST_CAPTURE_SKIP) or None,
        "eager_pool_preparations":copy.deepcopy(_POOL_EVENTS),
        "capture_paths":copy.deepcopy(list(_CAPTURE_PATHS.values()))}


@contextmanager
def observe_capture():
    """Collect this initialization's Python capture decisions, never replay counters."""
    record = {"capture_paths":{}, "eager_pool_preparations":[]}
    token = _OBSERVATION.set(record)
    try:
        yield record
    finally:
        _OBSERVATION.reset(token)


def _capturing(x):
    return type(x) is torch.Tensor and x.is_cuda and torch.cuda.is_current_stream_capturing()


def _emit(record):
    print("[ISOEXEC-SGLANG] byte gather " + json.dumps(record, sort_keys=True), flush=True)


def _record_capture(x, world, group, *, owner, out_dtype, transport, reason, pool=None):
    mode = "owners" if owner is not None else "columns"
    row = {"phase":"capture_python_path", "mode":mode, "shape":list(x.shape),
           "device":str(x.device),
           "input_dtype":str(x.dtype), "output_dtype":str(out_dtype), "world":world,
           "local_bytes":x.numel()*x.element_size(), "maximum_local_bytes":_MAX_LOCAL_BYTES,
           "transport":transport, "reason":reason, "capture_python_calls":1,
           "pool_capacity_bytes":None if pool is None else pool.cap*x.element_size()}
    try:
        identity = ref(group)
    except TypeError:
        identity = id(group)
    key = (identity, x.device, mode, tuple(x.shape), x.dtype, out_dtype, world, transport, reason)
    found = _CAPTURE_PATHS.get(key)
    if found is None:
        _CAPTURE_PATHS[key] = dict(row)
        _emit(row)
    else:
        found["capture_python_calls"] += 1
    observing = _OBSERVATION.get()
    if observing is not None:
        found = observing["capture_paths"].get(key)
        if found is None:
            observing["capture_paths"][key] = dict(row)
        else:
            found["capture_python_calls"] += 1


def _capture_skip(x, world):
    _COUNTS["capture_skips"] += 1
    if not _FIRST_CAPTURE_SKIP:
        _FIRST_CAPTURE_SKIP.update(shape=tuple(x.shape), dtype=str(x.dtype), world=world)
        logging.getLogger(__name__).warning(
            "P2P byte gather has no eager-prepared pool during capture; retaining NCCL. "
            "Read byte_gather.transport_counts() for the skipped geometry.")


def _ar():
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    import pik.allreduce as ar

    return ar


def _pool_for(x, world, group, *, capturing=None, details=None):
    def decline(reason):
        if details is not None:
            details["reason"] = reason

    ar = _ar()
    metadata = ar._group_metadata(group)
    if metadata is None or metadata.world != world:
        return decline("group_metadata_not_qualified")
    identity = (metadata.reference, x.device)
    capturing = _capturing(x) if capturing is None else capturing
    if identity not in _ADMIT:
        if capturing:
            _capture_skip(x, world)
            return decline("group_not_eagerly_admitted")
        if dist.get_backend(group) != "nccl":
            _ADMIT[identity] = False
            _ADMIT_REASONS[identity] = "non_nccl_group"
            return decline("non_nccl_group")
        from isoexec.core.arch import device_capability

        hosts = [None] * world
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        okay = (os.environ.get("ISOEXEC_PIK_P2P", "1") != "0" and len(set(hosts)) == 1
                and torch.cuda.device_count() >= world and device_capability(x.device) == (9, 0)
                and ar.p2p_available(group))
        if okay:
            okay = all(i == x.device.index or torch.cuda.can_device_access_peer(x.device.index, i)
                       for i in range(torch.cuda.device_count()))
        _ADMIT[identity] = ar._agree(okay, group, x.device)
        if not _ADMIT[identity]:
            _ADMIT_REASONS[identity] = "group_declined_topology_or_policy"
    if not _ADMIT[identity]:
        return decline(_ADMIT_REASONS.get(identity, "group_declined_topology_or_policy"))
    key = (*identity, x.dtype)
    n = x.numel()
    pool = _POOLS.get(key)
    if pool is None or pool.cap < n:
        if capturing:
            _capture_skip(x, world)
            return decline("pool_capacity_not_eagerly_prepared")
        # Geometric growth stays inside the byte ceiling; captured old buffers
        # remain alive because graphs refer to their original pointers.
        cap = min(max(n, 2 * pool.cap if pool is not None else 1 << 20),
                  _MAX_LOCAL_BYTES // x.element_size())
        declined = (key, cap)
        if declined in _DECLINED:
            return decline("group_declined_memory_budget")
        enough = torch.cuda.mem_get_info(x.device)[0] >= cap * x.element_size() + (64 << 20)
        if not ar._agree(enough, group, x.device):
            _DECLINED.add(declined)
            return decline("group_declined_memory_budget")
        previous = pool
        pool = ar._SymOutPool(cap, x.device, group, x.dtype)
        pool._captured = False
        words_dtype = torch.int16 if x.element_size() == 2 else torch.int32
        peers = [pool.h_out.get_buffer(rank, (pool.cap,), x.dtype).view(words_dtype) for rank in range(world)]
        peers += [peers[rank % world].view(-1) for rank in range(world, 8)]
        pool._peer_words = tuple(peers)
        pool._stage_words = pool.out.view(words_dtype)
        _POOLS[key] = pool
        if previous is not None and previous._captured:
            _CAPTURED.append(previous)
        ready = {"phase":"eager_pool_ready", "world":world, "rank":metadata.rank,
                 "device":str(x.device),
                 "shape":list(x.shape), "input_dtype":str(x.dtype),
                 "local_bytes":x.numel()*x.element_size(),
                 "pool_capacity_bytes":pool.cap*x.element_size()}
        _POOL_EVENTS.append(ready)
        observing = _OBSERVATION.get()
        if observing is not None:
            observing["eager_pool_preparations"].append(dict(ready))
        _emit(ready)
    if capturing:
        pool._captured = True
    return pool


def _eligible(x, world, out_dtype):
    return (_ENABLED and type(x) is torch.Tensor and x.is_cuda and x.ndim == 2
            and not x.is_neg() and not x.is_conj()
            and world in _SUPPORTED_WORLDS and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and 0 < x.numel() * x.element_size() <= _MAX_LOCAL_BYTES
            and x.numel() * world < 2**31
            and (out_dtype == x.dtype or
                 (_WIDEN_ENABLED and x.dtype == torch.bfloat16 and out_dtype == torch.float32)))


def try_gather(x, world, group, *, select=None, owner=None, out_dtype=None):
    """Return a fresh gathered output, or None before any P2P launch if unsupported.

    Shapes/dtypes are identical on the group, as required by the original
    all-gather. ``owner`` has one valid (possibly negative) rank index per row.
    Unsupported metadata and unprepared capture pools retain the NCCL path.
    """
    out_dtype = x.dtype if out_dtype is None else out_dtype
    capturing = _capturing(x)
    def declined(reason):
        _COUNTS["declined"] += 1
        if capturing:
            _record_capture(x, world, group, owner=owner, out_dtype=out_dtype,
                            transport="nccl", reason=reason)

    if not _eligible(x, world, out_dtype):
        reason = "disabled" if not _ENABLED else ("world_not_qualified" if world not in _SUPPORTED_WORLDS
                  else "local_byte_limit" if x.numel()*x.element_size() > _MAX_LOCAL_BYTES
                  else "tensor_or_cast_metadata_not_qualified")
        return declined(reason)
    if owner is not None and not (type(owner) is torch.Tensor and owner.device == x.device
            and owner.dtype in (torch.int32, torch.int64) and owner.shape == (x.shape[0],)
            and out_dtype == x.dtype and select is None):
        return declined("owner_metadata_not_qualified")
    lo, hi = (0, world) if select is None else select
    if not 0 <= lo < hi <= world:
        return declined("rank_selection_not_qualified")
    x = x.contiguous()
    owner = owner.contiguous() if owner is not None else None
    details = {} if capturing else None
    pool = _pool_for(x, world, group, capturing=capturing, details=details)
    if pool is None:
        return declined(details.get("reason", "pool_unavailable") if details is not None else "pool_unavailable")
    from isoexec.ops.collectives._byte_gather_kernel import gather

    words_dtype = torch.int16 if x.element_size() == 2 else torch.int32
    pool._stage_words[:x.numel()].copy_(x.view(words_dtype).view(-1))
    pool.h_out.barrier()
    output = gather(x, pool._peer_words, world, lo, hi, owner, out_dtype)
    pool.h_out.barrier()
    _COUNTS["p2p_owners" if owner is not None else "p2p_columns"] += 1
    if capturing:
        _record_capture(x, world, group, owner=owner, out_dtype=out_dtype,
                        transport="p2p", reason="eager_pool_ready", pool=pool)
    return output
