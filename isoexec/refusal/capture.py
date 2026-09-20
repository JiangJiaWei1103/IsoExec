"""Engine step boundary receipts; preserve corrupt bytes before level-2 sleep discards weights."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import torch

from .bundle import output_path, process_receipt, root_dir
from .runtime_inventory import worker_inventory
from .trace import StepTrace, install_trace_hook
from .weights import compare_hashes, resident_constants, resident_weights, storage_receipt, timed_hash

logger = logging.getLogger(__name__)


class EngineCapture:
    def __init__(self, runner, run_name, step, request_map, expected, source):
        self.runner, self.run_name, self.step = runner, run_name, int(step)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if Path(run_name).name != run_name or run_name in ("", ".", ".."):
            raise ValueError("refusal run_name must be one path component")
        base = output_path(root_dir() / run_name / ".engine")
        base.mkdir(parents=True, exist_ok=True)
        self.path = output_path(base / f"step{self.step}" / f"rank{rank}-pid{os.getpid()}")
        self.path.mkdir(parents=True, exist_ok=True)
        # Each rank removes only its own stale artifacts.
        for directory in base.glob("step*"):
            if int(directory.name[4:]) < self.step - 1:
                old = directory / self.path.name
                if old.exists() and not (old / "mismatch").exists():
                    shutil.rmtree(old)
        self.expected, self.source = expected, source
        self.tensors, self.aliases = resident_weights(runner.model.core_model)
        constants = resident_constants(runner.model.core_model)
        self.tensors.update(constants)
        all_before, seconds = timed_hash(self.tensors.items())
        self.constants_before = {name: all_before[name] for name in constants}
        self.before = {name: value for name, value in all_before.items() if name not in constants}
        previous_constants = getattr(runner, "_isoexec_refusal_previous_constants", {})
        self.constant_sync_changes = compare_hashes(
            previous_constants,
            {name: self.constants_before[name] for name in previous_constants if name in self.constants_before},
        )
        self.before_storage = storage_receipt(runner.model.core_model, self.tensors)
        previous = getattr(runner, "_isoexec_refusal_previous_storage", None)
        logical_storage = {
            name: value
            for name, value in self.before_storage["tensors"].items()
            if name not in self.aliases and name not in constants
        }
        self.cross_step_storage_changes = {}
        if previous is not None:
            for name in previous["logical_tensors"].keys() | logical_storage.keys():
                before, after = previous["logical_tensors"].get(name), logical_storage.get(name)
                if before != after:
                    self.cross_step_storage_changes[name] = {"previous_pre_sleep": before, "post_sync": after}
        self.sync_mismatches = compare_hashes(expected, self.before, self.aliases)
        self.report = {
            "step": self.step,
            "post_sync_seconds": seconds,
            "source_hashes": source,
            "trainer_local_hashes": expected,
            "aliases": self.aliases,
            "post_sync": self.before,
            "post_sync_constants": self.constants_before,
            "cross_step_constant_changes": self.constant_sync_changes,
            "constant_reference": "local previous boundary; not trainer/source equality",
            "sync_mismatches": self.sync_mismatches,
            "post_sync_storage": self.before_storage,
            "cross_step_storage_changes": self.cross_step_storage_changes,
        }
        if (
            self.sync_mismatches
            or self.cross_step_storage_changes
            or self.constant_sync_changes
            or self.before_storage["physical_mismatches"]
        ):
            (self.path / "mismatch").touch()
        self._dump(self.sync_mismatches | self.cross_step_storage_changes | self.constant_sync_changes, "post-sync")
        self._save_boundary("post-sync.json", "post_sync_runtime")
        self.trace = StepTrace(self.path / "trace.jsonl", request_map or {})
        install_trace_hook()
        runner._isoexec_refusal_capture = self
        self.ended = False

    def _save(self, name, document):
        (self.path / name).write_text(json.dumps(document, sort_keys=True))

    def _save_boundary(self, name, inventory_key):
        try:
            self.report[inventory_key] = worker_inventory(self.runner)
        except Exception as exc:
            # Keep the completed weight/trace evidence, then propagate the inventory failure.
            self.report[inventory_key] = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                self._save(name, self.report)
            except Exception as persistence_error:
                exc.add_note(f"Boundary evidence persistence failed: {persistence_error}")
            raise
        self._save(name, self.report)

    def _dump(self, mismatches, stage):
        if not mismatches:
            return
        required = sum(
            self.tensors[name].numel() * self.tensors[name].element_size()
            for name in mismatches
            if name in self.tensors
        )
        if shutil.disk_usage(self.path).free < required + (1 << 30):
            self.report.setdefault("omitted_weights", {})[stage] = f"insufficient free space for {required} bytes"
            return
        weights = {name: self.tensors[name].detach().cpu().clone() for name in mismatches if name in self.tensors}
        torch.save(
            {
                "weights": weights,
                "aliases": self.aliases,
                "mismatches": mismatches,
                "stage": stage,
                "rank": torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                "tp": int(self.runner.model.core_model.placement.tp.size),
                "placement": str(self.runner.model.core_model.placement),
            },
            self.path / f"{stage}-weights.pt",
        )

    def end(self):
        if self.ended:
            return self.receipt
        tensors, _aliases = resident_weights(self.runner.model.core_model)
        constants = resident_constants(self.runner.model.core_model)
        tensors.update(constants)
        self.tensors = tensors
        all_after, seconds = timed_hash(tensors.items())
        constants_after = {name: all_after[name] for name in constants}
        after = {name: value for name, value in all_after.items() if name not in constants}
        constant_changes = compare_hashes(
            self.constants_before,
            {name: constants_after[name] for name in self.constants_before if name in constants_after},
        )
        initialized_constants = sorted(constants_after.keys() - self.constants_before.keys())
        changed = compare_hashes(self.before, after)
        after_storage = storage_receipt(self.runner.model.core_model, tensors)
        storage_changed = {
            name: value
            for name, value in after_storage["tensors"].items()
            if self.before_storage["tensors"].get(name) != value and name not in initialized_constants
        }
        # Preserve evidence even when the sampled logprob gate remains clean.
        if changed or constant_changes or storage_changed or after_storage["physical_mismatches"]:
            (self.path / "mismatch").touch()
        self._dump(changed | constant_changes, "pre-sleep")
        trace_receipt = self.trace.close()
        self.trace = None
        verdict = (
            "sync-mismatch"
            if self.sync_mismatches
            or self.before_storage["physical_mismatches"]
            or self.cross_step_storage_changes
            or self.constant_sync_changes
            else "corrupted-during-generation"
            if changed or constant_changes or storage_changed or after_storage["physical_mismatches"]
            else "clean"
        )
        process = process_receipt()
        process["engine_config"] = engine_config(self.runner)
        self.report.update(
            pre_sleep=after,
            pre_sleep_constants=constants_after,
            constant_generation_mismatches=constant_changes,
            initialized_constants=initialized_constants,
            pre_sleep_seconds=seconds,
            generation_mismatches=changed,
            pre_sleep_storage=after_storage,
            storage_changed=storage_changed,
            verdict=verdict,
            trace=trace_receipt,
            process_receipt=process,
        )
        self._save_boundary("pre-sleep.json", "pre_sleep_runtime")
        self.receipt = {
            "step": self.step,
            "verdict": verdict,
            "artifact_dir": str(self.path),
            "weight_hashes": {
                "verdict": verdict,
                "sync_mismatches": self.sync_mismatches,
                "generation_mismatches": changed,
                "constant_generation_mismatches": constant_changes,
                "cross_step_constant_changes": self.constant_sync_changes,
                "constant_tensor_count": len(constants_after),
                "constant_nbytes": sum(value["nbytes"] for value in constants_after.values()),
                "initialized_constants": initialized_constants,
                "sync_epoch_before": self.before_storage["sync_epoch"],
                "sync_epoch_after": after_storage["sync_epoch"],
                "storage_changed": storage_changed,
                "cross_step_storage_changes": self.cross_step_storage_changes,
                "post_sync_seconds": self.report["post_sync_seconds"],
                "pre_sleep_seconds": seconds,
            },
            "process_receipt": self.report["process_receipt"],
            "trace": [trace_receipt],
        }
        self.runner._isoexec_refusal_previous_storage = {
            "step": self.step,
            "logical_tensors": {
                name: value
                for name, value in after_storage["tensors"].items()
                if name not in _aliases and name not in constants
            },
        }
        self.runner._isoexec_refusal_previous_constants = constants_after
        self.ended = True
        self.tensors.clear()
        logger.info(
            "[ISOEXEC-WEIGHTS] step=%s verdict=%s sync=%s generation=%s constants_changed=%s hash_seconds=%.3f trace_host_seconds=%.6f",
            self.step,
            verdict,
            len(self.sync_mismatches),
            len(changed),
            len(constant_changes) + len(self.constant_sync_changes),
            seconds + self.report["post_sync_seconds"],
            trace_receipt["host_seconds"],
        )
        return self.receipt


def save_sync_failure(update, expected, received_source, trainer_source, refusal):
    """Persist a transport refusal that occurs before an engine step can begin."""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    path = output_path(root_dir() / ".sync-refusals" / update.version / f"rank{rank}-pid{os.getpid()}")
    path.mkdir(parents=True, exist_ok=True)
    tensors, aliases = resident_weights(update.model)
    resident, seconds = timed_hash(tensors.items())
    bad = compare_hashes(expected, resident, aliases)
    source_bad = compare_hashes(trainer_source or {}, received_source)
    names = (bad.keys() | source_bad.keys()) & tensors.keys()
    report = {
        "refusal": str(refusal),
        "weight_version": update.version,
        "verdict": "sync-mismatch",
        "trainer_source": trainer_source,
        "received_source": received_source,
        "expected_local": expected,
        "resident": resident,
        "resident_mismatches": bad,
        "source_mismatches": source_bad,
        "hash_seconds": seconds,
    }
    required = sum(tensors[name].numel() * tensors[name].element_size() for name in names)
    if shutil.disk_usage(path).free >= required + (1 << 30):
        torch.save(
            {
                "weights": {name: tensors[name].detach().cpu().clone() for name in names},
                "aliases": aliases,
                "rank": rank,
                "stage": "sync-refusal",
            },
            path / "weights.pt",
        )
    else:
        report["omitted_weights"] = f"insufficient free space for {required} bytes"
    (path / "manifest.json").write_text(json.dumps(report, sort_keys=True))
    logger.error("[ISOEXEC-WEIGHTS] sync-mismatch artifacts=%s", path)


def engine_config(runner):
    config = runner.vllm_config
    return {
        "block_size": config.cache_config.block_size,
        "num_gpu_blocks": runner.kv_cache_config.num_blocks,
        "mamba_cache_mode": config.cache_config.mamba_cache_mode,
        "enable_prefix_caching": config.cache_config.enable_prefix_caching,
        "max_model_len": config.model_config.max_model_len,
        "max_num_seqs": config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "cudagraph_mode": str(config.compilation_config.cudagraph_mode),
        "cudagraph_capture_sizes": config.compilation_config.cudagraph_capture_sizes,
        "kv_cache_groups": [
            {
                "layer_names": group.layer_names,
                "block_size": group.kv_cache_spec.block_size,
                "spec": repr(group.kv_cache_spec),
            }
            for group in runner.kv_cache_config.kv_cache_groups
        ],
    }
