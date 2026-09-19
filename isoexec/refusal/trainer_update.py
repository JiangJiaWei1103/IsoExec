"""Compare complete TP replicas at the trainer's existing update boundaries."""

from __future__ import annotations

# All local failures must reach the CPU rendezvous before a peer resumes training.
# ruff: noqa: BLE001
import json
import shutil
import time
from pathlib import Path

import torch

from isoexec.checks import Refusal

from .bundle import output_path
from .provenance import SCRATCH_BYTES, _tiles, exchange
from .weights import hash_tensors

_PHASES = ("before-finalize", "after-finalize", "after-step")


def _owned_parameters(optimizer):
    """Use native parameter/shard pairs and native ranges, never inferred buffer offsets."""
    result, known = {}, set()
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        for buffer in opt.buffers:
            known.update(buffer.param_index_map)
        if opt.ddp_config.overlap_grad_reduce:
            raise ValueError("trainer update checks require deferred gradient reduction")
        pairs = [(opt.model_fp32_groups, opt.shard_fp32_groups)]
        halves = (
            opt.shard_float16_groups
            if opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            else opt.shard_fp32_from_float16_groups
        )
        pairs.append((opt.model_float16_groups, halves))
        for models, shards in pairs:
            for model_group, shard_group in zip(models, shards, strict=True):
                for parameter, shard in zip(model_group, shard_group, strict=True):
                    if not parameter.requires_grad or not getattr(parameter, "isoexec_tp_replicated", False):
                        continue
                    if parameter in result:
                        raise ValueError("parameter belongs to multiple optimizer shards")
                    interval = opt._get_model_param_range_map(parameter)["param"]
                    lo, hi = interval.start, interval.end
                    if not 0 <= lo < hi <= parameter.numel() or shard.numel() != hi - lo:
                        raise ValueError("invalid native optimizer ownership range")
                    result[parameter] = (opt.optimizer, shard, lo, hi)
    return result, known


def _counter(state):
    value = state.get("step", 0)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("optimizer step counter is not scalar")
        value = value.item()
    if not isinstance(value, (int, float)) or not float(value).is_integer() or value < 0:
        raise ValueError("optimizer step counter is not a nonnegative integer")
    return int(value)


def _collect(stage, optimizer, phase, state, tensors=None, layout=None):
    owned, known = _owned_parameters(optimizer)
    tensors = {} if tensors is None else tensors
    layout = {} if layout is None else layout
    counters, owners = {}, {}
    selected = {
        name: p
        for name, p in stage.named_parameters()
        if p.requires_grad and getattr(p, "isoexec_tp_replicated", False)
    }
    if not selected:
        raise ValueError("no trainable parameters declare TP replica semantics")
    if any(p not in known for p in selected.values()):
        raise ValueError("selected TP replicas are absent from native optimizer buffer mappings")
    for name, parameter in sorted(selected.items()):
        partial = bool(getattr(parameter, "reduce_grad_over_tp", False))
        row = layout[name] = {
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "partial_before_finalize": partial,
        }
        if phase == "before-finalize":
            if partial:
                row["status"] = "partial-gradient-excluded"
                continue
            grad = parameter.main_grad
            tensors[f"{name}/gradient"] = grad
            if grad.shape != parameter.shape:
                raise ValueError(f"{name}: full gradient shape differs")
            row["status"] = "complete-gradient"
            continue
        if phase == "after-step":
            tensors[f"{name}/model"] = parameter
        if parameter not in owned:
            row["status"] = "not-owned"
            continue
        inner, shard, lo, hi = owned[parameter]
        row.update(status="owned", interval=[lo, hi])
        grad = parameter.main_grad.reshape(-1)[lo:hi]
        if phase == "after-finalize":
            tensors[f"{name}/owned-gradient"] = grad
        cpu_master = getattr(inner, "gpu_params_map_cpu_copy", {}).get(shard)
        master = cpu_master if cpu_master is not None else shard
        owners[name] = (id(inner), id(shard), id(master), lo, hi)
        if phase == "after-step" and owners[name] != state["owners"].get(name):
            raise ValueError(f"{name}: optimizer owner/master mapping changed during update")
        tensors[f"{name}/master"] = master
        native_state = inner.state.get(shard, {})
        if cpu_master is not None and native_state and "step" not in native_state:
            raise ValueError(f"{name}: CPU optimizer state has no update counter")
        if master.numel() != hi - lo:
            raise ValueError(f"{name}: master size differs from owned range")
        row["state_keys"] = sorted(native_state)
        row["state_values"] = {}
        for key, value in native_state.items():
            if isinstance(value, torch.Tensor):
                tensors[f"{name}/state/{key}"] = value
            elif isinstance(value, (int, float, bool, str)) or value is None:
                row["state_values"][key] = value
            else:
                raise ValueError(f"{name}: unsupported optimizer state {key}: {type(value).__name__}")
        counters[name] = _counter(native_state)
        if phase == "after-step":
            before = state["counters"][name]
            delta = counters[name] - before
            if delta not in (0, 1):
                raise ValueError(f"{name}: optimizer step advanced by {delta}")
            row["update_status"] = "advanced" if delta else "not-advanced"
            if cpu_master is not None and delta:
                # Native DistributedOptimizer supplies every owned main_grad; HDO waits
                # for its D2H copy before advancing this parameter's Adam counter.
                copied = inner.cpu_copy_map_grad.get(cpu_master)
                if copied is None or copied.shape != master.shape or copied.dtype != master.dtype:
                    raise ValueError(f"{name}: advanced CPU optimizer has no matching retained input gradient")
                tensors[f"{name}/cpu-input-gradient"] = copied
            elif cpu_master is not None:
                row["cpu_input_gradient"] = "not-current: optimizer counter did not advance"
    if phase == "after-finalize":
        state["counters"] = counters
        state["owners"] = owners
    elif phase == "after-step" and owners.keys() != state["owners"].keys():
        raise ValueError("optimizer ownership coverage changed during update")
    return tensors, layout


def _fingerprint(tensors):
    views, hashes, nonfinite, pending, used = {}, {}, {}, [], 0

    def flush():
        devices = {tile.device for _, tile in pending}
        for device in devices:
            items = [(key, tile) for key, tile in pending if tile.device == device]
            counts = torch.stack([(~torch.isfinite(tile)).sum() for _, tile in items]).cpu().tolist()
            nonfinite.update((key, count) for (key, _), count in zip(items, counts, strict=True) if count)
        hashes.update(hash_tensors(pending))
        pending.clear()

    for name, tensor in sorted(tensors.items()):
        for index, tile in enumerate(_tiles(tensor, SCRATCH_BYTES)):
            key = f"{name}/tile{index}"
            size = tile.numel() * tile.element_size()
            if pending and used + size > SCRATCH_BYTES:
                flush()
                used = 0
            views[key] = tile
            pending.append((key, tile))
            used += size
    flush()
    return views, hashes, nonfinite


def _compare(peers):
    failures, bad = [], set()
    if len({(p["update"], p["phase"], p["version"]) for p in peers}) != 1:
        failures.append({"reason": "trainer ranks disagree on update identity"})
    for rank, peer in enumerate(peers):
        if peer["error"]:
            failures.append({"rank": rank, "reason": peer["error"]})
        for name, count in peer["nonfinite"].items():
            bad.add((tuple(peer["tp_ranks"]), name))
            failures.append({"rank": rank, "tensor": name, "reason": "nonfinite", "count": count})
    groups = {tuple(p["tp_ranks"]) for p in peers}
    for group in sorted(groups):
        if not group or any(r < 0 or r >= len(peers) or tuple(peers[r]["tp_ranks"]) != group for r in group):
            failures.append({"reason": "invalid TP group membership", "group": group})
            continue
        reference = peers[group[0]]
        for rank in group[1:]:
            peer = peers[rank]
            if (peer["update"], peer["phase"], peer["version"], peer["layout"]) != (
                reference["update"],
                reference["phase"],
                reference["version"],
                reference["layout"],
            ):
                failures.append({"rank": rank, "reason": "replica layout, state schema or update identity differs"})
                bad.update((group, n) for n in peer["hashes"].keys() | reference["hashes"].keys())
            for name in peer["hashes"].keys() | reference["hashes"].keys():
                if peer["hashes"].get(name) != reference["hashes"].get(name):
                    bad.add((group, name))
                    failures.append(
                        {
                            "rank": rank,
                            "reference_rank": group[0],
                            "tensor": name,
                            "reason": "replica bytes or tensor metadata differ",
                        }
                    )
    return failures, bad


def _persist(path, receipt, views, bad):
    path.mkdir(parents=True, exist_ok=True)
    if receipt["failures"]:
        (path / "mismatch").touch()
    dumps = receipt["dumps"] = []
    group = tuple(receipt["tp_ranks"])
    for index, key in enumerate(sorted(n for g, n in bad if g == group and n in views)):
        tensor = views[key]
        entry = {"tensor": key, "rank": receipt["rank"]}
        dumps.append(entry)
        try:
            if shutil.disk_usage(path).free < tensor.numel() * tensor.element_size() + (1 << 30):
                raise OSError("insufficient space for trainer update mismatch")
            saved = tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            captured = receipt["hashes"][key]
            dumped = hash_tensors([(key, saved)])[key]
            entry.update(captured=captured, dumped=dumped, dump_matches_capture=captured == dumped)
            destination = path / f"{receipt['phase']}-{index}.pt"
            torch.save({"tensor": saved, "proof": dict(entry)}, destination)
            entry["tensor_file"] = str(destination)
        except Exception as exc:
            entry["dump_error"] = f"{type(exc).__name__}: {exc}"
    destination = path / f"{receipt['phase']}.json"
    destination.write_text(json.dumps(receipt, sort_keys=True))
    for old in path.parent.glob("update*"):
        if int(old.name[6:]) < receipt["update"] - 1 and not (old / "mismatch").exists():
            shutil.rmtree(old)


def check_update(stage, optimizer, phase):
    """Collectively capture/refuse before the next update mutation; never alter tensor values."""
    started = time.perf_counter()
    dist = torch.distributed
    rank = dist.get_rank() if dist.is_initialized() else 0
    state = getattr(stage, "_isoexec_update_state", None)
    if state is None:
        state = stage._isoexec_update_state = {"update": 0, "phase": "after-step"}
    receipt = {
        "rank": rank,
        "tp_ranks": [rank],
        "phase": phase,
        "update": state["update"],
        "version": None,
        "layout": {},
        "hashes": {},
        "nonfinite": {},
        "error": None,
    }
    tensors, views, path = {}, {}, None
    try:
        if phase not in _PHASES or phase != _PHASES[(_PHASES.index(state["phase"]) + 1) % 3]:
            raise ValueError(f"trainer update phase {state['phase']} -> {phase} is out of order")
        if phase == "before-finalize":
            state["update"] += 1
        receipt["update"] = state["update"]
        state["phase"] = phase
        placement = stage.unified.placement
        receipt["tp_ranks"] = (
            dist.get_process_group_ranks(placement.tp.group)
            if dist.is_initialized() and placement.tp.size > 1
            else [rank]
        )
        synced = stage._isoexec_trainer_sync
        receipt["version"] = synced["weight_version"]
        # Sibling to step directories: sync rotation must not discard a bad update.
        path = output_path(Path(synced["artifact_dir"]).parent / f"update{state['update']}")
        receipt["artifact_dir"] = str(path)
        _collect(stage, optimizer, phase, state, tensors, receipt["layout"])
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    try:
        views, receipt["hashes"], receipt["nonfinite"] = _fingerprint(tensors)
    except Exception as exc:
        receipt["error"] = f"{receipt['error'] or ''}; fingerprint: {type(exc).__name__}: {exc}"
    peers = exchange(receipt, "trainer-update-capture")
    failures, bad = _compare(peers)
    receipt.update(
        failures=failures,
        verdict="trainer-update-mismatch" if failures else "clean",
        seconds=time.perf_counter() - started,
    )
    stage._isoexec_trainer_update = receipt
    error = None
    try:
        if path is None:
            raise ValueError("no validated trainer update output path")
        _persist(path, receipt, views, bad)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = exchange(error, "trainer-update-persist")
    if failures or any(errors):
        receipt["persistence_errors"] = errors
        receipt["verdict"] = "trainer-update-mismatch" if failures else "trainer-update-diagnostic-failure"
        if path is not None:
            try:
                (path / f"{phase}.json").write_text(json.dumps(receipt, sort_keys=True))
            except Exception as exc:
                receipt["final_metadata_error"] = f"{type(exc).__name__}: {exc}"
        raise Refusal(f"trainer-update: {phase} update {state['update']}: {failures}; persistence errors: {errors}")
    return receipt
