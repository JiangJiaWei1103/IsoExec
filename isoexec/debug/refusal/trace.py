"""Host scheduler snapshots, written by a background writer outside CUDA graph execution."""

from __future__ import annotations

import queue
import threading
import time

import msgspec


def request_state(runner, scheduler_output):
    """Host state at input preparation, shared by capture and exact-schedule validation."""
    ib = runner.input_batch
    ids = ib.req_ids[: ib.num_reqs]
    positions = ib.num_computed_tokens_cpu[: ib.num_reqs]
    record = {"request_ids": ids, "num_computed_tokens": positions.tolist()}
    from ...ops.gdn.gdn_sm90.gdn_cpr_state import CPR_LAYERS

    if CPR_LAYERS:
        from ...runtimes.vllm.gdn_engine_patch import _DRIVER_SLOT_BY_REQ, _slot_ids

        slots = (
            [_DRIVER_SLOT_BY_REQ[rid] for rid in ids]
            if CPR_LAYERS[0].lazy_resync
            else _slot_ids(runner, scheduler_output, ib.num_reqs, positions).tolist()
        )
        record["gdn_slots"] = slots
        record["gdn_rows"] = [CPR_LAYERS[0]._slot2row.get(slot) for slot in slots]
    return record


class StepTrace:
    def __init__(self, path, request_map):
        self.path = path
        self.request_map = dict(request_map)
        self.request_aliases = {}
        self.queue = queue.Queue(maxsize=4096)
        self.error = None
        self._seen_requests = set()
        self.steps = 0
        self.host_seconds = 0.0
        self.thread = threading.Thread(target=self._write, name="isoexec-refusal-trace", daemon=True)
        self.thread.start()

    def _write(self):
        try:
            with self.path.open("ab") as stream:
                while (record := self.queue.get()) is not None:
                    stream.write(record)
        except OSError as exc:
            self.error = repr(exc)

    def append(self, record):
        if self.error:
            raise RuntimeError(f"refusal trace writer: {self.error}")
        self.queue.put_nowait(msgspec.json.encode(record) + b"\n")
        self.steps += 1

    def close(self):
        if self.thread.is_alive():
            self.queue.put(None, timeout=1)
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise RuntimeError("refusal trace writer did not finish within 30 seconds")
        if self.error:
            raise RuntimeError(f"refusal trace writer: {self.error}")
        return {
            "steps": self.steps,
            "host_seconds": self.host_seconds,
            "path": str(self.path),
            "request_aliases": self.request_aliases,
        }

    def record(self, runner, scheduler_output):
        start = time.perf_counter()
        state = request_state(runner, scheduler_output)
        ids = state["request_ids"]
        new_ids = set(ids) - self._seen_requests
        self._seen_requests.update(new_ids)
        aliases = {
            request.req_id: request.sampling_params.extra_args["isoexec_request_id"]
            for request in scheduler_output.scheduled_new_reqs
            if request.sampling_params is not None
            and request.sampling_params.extra_args
            and "isoexec_request_id" in request.sampling_params.extra_args
        }
        for rid, external in aliases.items():
            if rid in self.request_aliases and self.request_aliases[rid] != external:
                raise RuntimeError(f"refusal trace: request alias changed for {rid}")
        self.request_aliases.update(aliases)
        record = {
            "scheduler_step": self.steps,
            **state,
            "request_map": {
                rid: self.request_map.get(
                    self.request_aliases.get(rid, rid).removeprefix("generate-tokens-").split("--", 1)[0]
                )
                for rid in new_ids
            },
            "request_aliases": aliases,
            "scheduler_output": scheduler_output,
        }
        # Native scheduler_output carries exact new/cached KV block deltas and lifecycle events.
        self.append(record)
        self.host_seconds += time.perf_counter() - start


def install_trace_hook():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if getattr(GPUModelRunner._prepare_inputs, "_isoexec_refusal_trace", False):
        return
    prepare = GPUModelRunner._prepare_inputs

    def traced(runner, *args, **kwargs):
        result = prepare(runner, *args, **kwargs)
        capture = getattr(runner, "_isoexec_refusal_capture", None)
        if capture is not None and capture.trace is not None:
            capture.trace.record(runner, args[0] if args else kwargs["scheduler_output"])
        return result

    traced._isoexec_refusal_trace = True
    GPUModelRunner._prepare_inputs = traced
    update = GPUModelRunner._update_states

    def update_states(runner, scheduler_output):
        result = update(runner, scheduler_output)
        capture = getattr(runner, "_isoexec_refusal_capture", None)
        if capture is not None and capture.trace is not None and not scheduler_output.total_num_scheduled_tokens:
            capture.trace.record(runner, scheduler_output)
        return result

    GPUModelRunner._update_states = update_states
