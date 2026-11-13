"""Report the byte transports selected while SGLang records decode graphs."""

from __future__ import annotations

import json
from functools import wraps


def observe_cuda_graphs(initialize):
    """Observe native warmup/capture without adding forwards, pools or collectives.

    SGLang 0.5.23's FullCudaGraphBackend already executes the same forward
    twice eagerly before recording it. The records here distinguish those
    calls from the Python decisions that become CUDA graph nodes.
    """
    @wraps(initialize)
    def observed(self, *args, **kwargs):
        from .model import SglangModel

        model = self.model
        if not isinstance(model, SglangModel):
            return initialize(self, *args, **kwargs)
        from isoexec.ops.collectives import byte_gather

        expected = []
        world = model._tp_group.size()
        if world > 1:
            if getattr(model, "_embedding_name", None) is not None:
                expected.append("owners")
            if getattr(model, "head", None) is not None:
                expected.append("columns")
        error = None
        with byte_gather.observe_capture() as observation:
            try:
                result = initialize(self, *args, **kwargs)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                records = list(observation["capture_paths"].values())
                modes = {row["mode"] for row in records}
                report = {"phase":"decode_cuda_graph_initialization", "world":world,
                          "capture_bs":list(getattr(self, "decode_cuda_graph_capture_bs", []) or []),
                          "expected_modes":expected, "captured_modes":sorted(modes),
                          "all_expected_modes_observed":bool(expected) and set(expected) <= modes,
                          "captured_p2p_python_calls":sum(row["capture_python_calls"] for row in records
                                                          if row["transport"] == "p2p"),
                          "captured_nccl_python_calls":sum(row["capture_python_calls"] for row in records
                                                           if row["transport"] == "nccl"),
                          "capture_python_paths":records,
                          "eager_pool_preparations":observation["eager_pool_preparations"],
                          "error_type":error,
                          "counts_are_cuda_graph_replays":False}
                self._isoexec_byte_gather_capture = report
                print("[ISOEXEC-SGLANG] byte gather " + json.dumps(report, sort_keys=True), flush=True)
        return result

    return observed
