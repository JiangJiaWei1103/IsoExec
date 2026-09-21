"""Resident weight fingerprints outside generation, including packed operand views."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

CHUNK_BYTES = 65536
_HASH_MASK = (1 << 64) - 1
_K1, _K2 = 0x2545F4914F6CDD1D, 0x5851F42D4C957F2D


@lru_cache(maxsize=1)
def _cpu_hash_coefficients(chunk_bytes):
    ix = np.arange(chunk_bytes, dtype=np.uint64)
    odd = ix * 2 + 1
    mask = (ix + 1) * np.uint64(0x1D8E4E27C47D124)
    odd.flags.writeable = mask.flags.writeable = False
    return odd, mask


def hash_tensors(items):
    """Batch all CUDA chunk reductions, then one host copy per device; no per-tensor sync."""
    items = list(items)
    groups = defaultdict(list)
    for name, tensor in items:
        groups[tensor.device].append((name, tensor.detach().contiguous()))
    result = {}
    for device, group in groups.items():
        descriptors, owners = [], []
        for name, tensor in group:
            nbytes = tensor.numel() * tensor.element_size()
            for start in range(0, nbytes, CHUNK_BYTES):
                descriptors.append((tensor.data_ptr() + start, min(CHUNK_BYTES, nbytes - start)))
                owners.append(name)
            result[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "nbytes": nbytes,
                "chunk_bytes": CHUNK_BYTES,
                "chunks": [],
            }
        if device.type == "cuda" and descriptors:
            desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
            output = torch.empty((len(descriptors), 2), dtype=torch.int64, device=device)
            from .weight_hash_kernel import chunk_hash_kernel

            chunk_hash_kernel[(len(descriptors),)](desc[:, 0].contiguous(), desc[:, 1].contiguous(), output, 4096)
            hashes = output.cpu().tolist()
        elif device.type == "cpu":
            hashes = []
            odd, mask = _cpu_hash_coefficients(CHUNK_BYTES)
            for _, tensor in group:
                raw = tensor.reshape(-1).view(torch.uint8).numpy()
                for start in range(0, raw.size, CHUNK_BYTES):
                    values = raw[start : start + CHUNK_BYTES].astype(np.uint64)
                    # Factor constants out of each sum modulo 2**64.
                    a = int((values * odd[: values.size]).sum(dtype=np.uint64)) * _K1
                    b = int((values ^ mask[: values.size]).sum(dtype=np.uint64)) * _K2
                    hashes.append((a & _HASH_MASK, b & _HASH_MASK))
        elif descriptors:
            raise ValueError(f"refusal hashes require CPU or CUDA tensors, got {device}")
        else:
            hashes = []
        for name, lanes in zip(owners, hashes, strict=True):
            result[name]["chunks"].append("".join(f"{int(v) & _HASH_MASK:016x}" for v in lanes))
    for value in result.values():
        value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return result


def resident_weights(model):
    """Logical weights plus physical packed slices, using the packers' own membership maps."""
    from ...sync.native_weight_sync import is_synced_buffer
    from ...sync.weights import DECLARED_SYNCED_BUFFERS

    logical = dict(model.named_parameters())
    logical.update((n, b) for n, b in model.named_buffers() if is_synced_buffer(n, declared=DECLARED_SYNCED_BUFFERS))
    module_names = {id(module): name for name, module in model.named_modules()}
    tensors, aliases = dict(logical), {}
    for module_name, module in model.named_modules():
        expert = getattr(module, "_isoexec_packed_experts", None)
        if expert is not None:
            for role, pack in expert.items():
                if role.startswith("_"):
                    continue
                buf = pack.buf
                for i, param in enumerate(pack.params):
                    slot, part = divmod(i, pack.per_slot)
                    view = buf[slot]
                    if pack.per_slot > 1:
                        width = view.shape[0] // pack.per_slot
                        view = view[part * width : (part + 1) * width]
                    key = f"@packed/{module_name}/{pack.role}/{i}"
                    owner, attr = pack.owners[i]
                    tensors[key] = view
                    aliases[key] = ".".join(filter(None, (module_names[id(owner)], attr)))
        proj = getattr(module, "_isoexec_packed_proj", None)
        if proj is not None:
            for i, param in enumerate(proj.params):
                key = f"@packed/{module_name}/{proj.bufname}/{i}"
                tensors[key] = proj.buf[proj.offsets[i] : proj.offsets[i + 1]]
                aliases[key] = ".".join(filter(None, (module_name, proj.attrs[i])))
    return tensors, aliases


def resident_constants(model):
    """Existing immutable op operands; these are local constants, not synchronized weights."""
    table = getattr(model, "ops", None)
    if table is None:
        return {}
    tensors = {}
    for op_id in table.op_ids():
        expose = getattr(table[op_id].fn, "resident_tensors", None)
        if expose is not None:
            tensors.update((f"@constant/{op_id}/{name}", tensor) for name, tensor in expose().items())
    return tensors


def compare_hashes(expected, actual, aliases=None):
    aliases = aliases or {}
    mismatches = {}
    for name in sorted(actual.keys() | expected.keys()):
        before, after = expected.get(aliases.get(name, name)), actual.get(name)
        if before == after:
            continue
        if before is None or after is None or before["shape"] != after["shape"] or before["dtype"] != after["dtype"]:
            mismatches[name] = {"reason": "coverage/shape/dtype", "chunks": None}
            continue
        mismatches[name] = {
            "chunks": [i for i, (a, b) in enumerate(zip(before["chunks"], after["chunks"], strict=True)) if a != b]
        }
    return mismatches


def timed_hash(items):
    start = time.perf_counter()
    result = hash_tensors(items)
    return result, time.perf_counter() - start


def storage_receipt(model, tensors):
    from ...ops.moe.moe_sm90 import param_storage

    pointers = {
        name: {
            "data_ptr": tensor.data_ptr(),
            "storage_ptr": tensor.untyped_storage().data_ptr(),
            "storage_nbytes": tensor.untyped_storage().nbytes(),
            "storage_offset": tensor.storage_offset(),
            "stride": list(tensor.stride()),
        }
        for name, tensor in tensors.items()
    }
    physical_mismatches = {}
    for module_name, module in model.named_modules():
        expert = getattr(module, "_isoexec_packed_experts", None)
        packs = [(role, pack) for role, pack in expert.items() if not role.startswith("_")] if expert else []
        projection = getattr(module, "_isoexec_packed_proj", None)
        if projection is not None:
            packs.append((projection.bufname, projection))
        for role, pack in packs:
            actual = pack.buf.data_ptr()
            identity = {
                "expected_data_ptr": pack.buf_ptr,
                "actual_data_ptr": actual,
                "expected_storage_nbytes": pack.buf_bytes,
                "actual_storage_nbytes": pack.buf.untyped_storage().nbytes(),
            }
            if actual != pack.buf_ptr or identity["actual_storage_nbytes"] != pack.buf_bytes:
                physical_mismatches[f"{module_name}/{role}"] = identity
    return {
        "parameter_epoch": param_storage.EPOCH,
        "sync_epoch": param_storage.SYNC_EPOCH,
        "tensors": pointers,
        "physical_mismatches": physical_mismatches,
    }


def record_trainer_sync(stage, version, *, run_name):
    """Fingerprint the trainer's resident shards before any transport gathers or copies."""
    import os
    import shutil
    from pathlib import Path

    from .bundle import output_path, root_dir

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("refusal run_name must be one path component")
    ordinal = int(version.rsplit(":", 1)[1])
    parent = output_path(root_dir() / run_name / ".trainer" / f"rank{rank}-pid{os.getpid()}")
    path = output_path(parent / f"step{ordinal}")
    path.mkdir(parents=True, exist_ok=True)
    for previous in parent.glob("step*"):
        if int(previous.name[4:]) < ordinal - 1 and not (previous / "mismatch").exists():
            shutil.rmtree(previous)
    tensors, aliases = resident_weights(stage.unified)
    hashes, seconds = timed_hash(tensors.items())
    logical_hashes = {name: value for name, value in hashes.items() if name not in aliases}
    stage._isoexec_trainer_sync = {
        "weight_version": version,
        "artifact_dir": str(path),
        "hashes": hashes,
        "logical_hashes": logical_hashes,
        "physical_mismatches": compare_hashes(logical_hashes, hashes, aliases),
        "aliases": aliases,
        "storage": storage_receipt(stage.unified, tensors),
        "hash_seconds": seconds,
    }
    stage._isoexec_trainer_scoring_receipt = None
    if stage._isoexec_trainer_sync["physical_mismatches"]:
        (path / "mismatch").touch()
    (path / "sync.json").write_text(json.dumps(stage._isoexec_trainer_sync, sort_keys=True))


def record_trainer_transport(stage, receipt):
    from pathlib import Path

    stage._isoexec_trainer_sync["transport"] = dict(receipt)
    (Path(stage._isoexec_trainer_sync["artifact_dir"]) / "sync.json").write_text(
        json.dumps(stage._isoexec_trainer_sync, sort_keys=True)
    )


def check_trainer_scoring(stage):
    """Check restored scoring weights once per sync, before its first scoring microbatch."""
    from .provenance import collectively

    synced = getattr(stage, "_isoexec_trainer_sync", None)
    previous = getattr(stage, "_isoexec_trainer_scoring_receipt", None)
    if synced is not None and previous is not None and previous["weight_version"] == synced["weight_version"]:
        return previous
    receipt = collectively(lambda: _trainer_scoring_receipt(stage), "trainer-scoring")
    stage._isoexec_trainer_scoring_receipt = receipt
    return receipt


def _trainer_scoring_receipt(stage):
    import logging
    from pathlib import Path

    from ...checks import Refusal

    synced = getattr(stage, "_isoexec_trainer_sync", None)
    if synced is None or "transport" not in synced:
        raise Refusal("trainer scoring: no completed trainer weight-sync fingerprint")
    tensors, aliases = resident_weights(stage.unified)
    actual, seconds = timed_hash(tensors.items())
    mismatches = compare_hashes(synced["logical_hashes"], actual, aliases)
    verdict = "trainer-state-mismatch" if mismatches or synced["physical_mismatches"] else "clean"
    path = Path(synced["artifact_dir"])
    if verdict != "clean":
        (path / "mismatch").touch()
    report = {
        "weight_version": synced["weight_version"],
        "verdict": verdict,
        "transport": synced["transport"],
        "sync_physical_mismatches": synced["physical_mismatches"],
        "aliases": aliases,
        "hashes": actual,
        "mismatches": mismatches,
        "hash_seconds": seconds,
        "storage": storage_receipt(stage.unified, tensors),
    }
    (path / "scoring.json").write_text(json.dumps(report, sort_keys=True))
    receipt = {
        "weight_version": synced["weight_version"],
        "verdict": verdict,
        "mismatches": mismatches,
        "artifact_dir": str(path),
        "sync_hash_seconds": synced["hash_seconds"],
        "scoring_hash_seconds": seconds,
        "transport": synced["transport"],
    }
    logging.getLogger(__name__).info(
        "[ISOEXEC-TRAINER-WEIGHTS] version=%s verdict=%s mismatched_tensors=%s",
        synced["weight_version"],
        verdict,
        len(mismatches),
    )
    return receipt
