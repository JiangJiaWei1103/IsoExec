"""vLLM 0.28 native Worker bookkeeping with an explicit in-place raw engine.

Native IPC/NCCL start/finish assume checkpoint-format layerwise reload. Their
transport is reused, while this raw engine follows WeightTransferEngine's
documented in-place lifecycle and preserves existing parameter addresses.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.storage.parameter import supports_inplace_parameter_copy
from .residency_v028 import require_version


class _RawTransfer:
    supports_draft_weight_update = False

    def __init__(self, session: VLLM028WeightSession, engine: Any) -> None:
        self.session, self.engine = session, engine

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)

    def start_weight_update(self) -> None:
        if self.session._operation != "start":
            raise Refusal("V2 raw weights require the verified native session adapter")

    def finish_weight_update(self) -> None:
        if self.session._operation != "finish":
            raise Refusal("V2 raw weights require the verified native session adapter")
        self.session._close_importer()

    def update_weights(self, update_info: dict) -> None:
        # The native checkpoint endpoint cannot accept the canonical sentinel
        # envelope. Existing SkyRL IPC/NCCL decoding calls receive_weights with
        # its verified load callback instead.
        raise Refusal("V2 canonical weights require the registered SkyRL IPC/NCCL envelope")


class VLLM028WeightSession:
    def __init__(self, worker: Any, model: nn.Module, *, backend: str, version: str) -> None:
        require_version(version)
        if backend not in ("ipc", "nccl"):
            raise Refusal("V2 native raw session supports only IPC/NCCL main-model weights")
        self.worker, self.model, self.backend = worker, model, backend
        self.engine = worker.weight_transfer_engine
        self.facade = _RawTransfer(self, self.engine)
        self.active = False
        self._operation: str | None = None

    def validate(self, *, is_checkpoint_format: bool) -> None:
        if is_checkpoint_format is not False:
            raise Refusal("V2 native raw session rejects checkpoint-format weights")
        config = self.worker.vllm_config
        if (getattr(config.model_config, "quantization", None) is not None
                or getattr(config, "speculative_config", None) is not None
                or getattr(config, "lora_config", None) is not None
                or config.model_config.dtype != torch.bfloat16):
            raise Refusal("V2 native raw session requires BF16 unquantized main-model execution")
        invalid = tuple(
            f"{name}: type={type(parameter).__module__}.{type(parameter).__qualname__}, "
            f"dtype={parameter.dtype}, device={parameter.device}"
            for name, parameter in self.model.named_parameters()
            if not supports_inplace_parameter_copy(parameter) or parameter.dtype not in (torch.bfloat16, torch.float32)
        )
        if invalid:
            raise Refusal("V2 native raw session requires ordinary BF16/FP32 parameter storage: " + "; ".join(invalid))
        if self.active or getattr(self.worker, "_weight_update_active", False):
            raise Refusal("V2 native weight update is already active")
        if self.worker.weight_transfer_engine not in (self.engine, self.facade):
            raise Refusal("V2 native transport owner changed")

    def start(self, *, is_checkpoint_format: bool) -> None:
        self.validate(is_checkpoint_format=is_checkpoint_format)
        self.worker.weight_transfer_engine = self.facade
        self._operation = "start"
        self.active = True  # Own partial native start failures as well.
        try:
            self.worker.start_weight_update()
        finally:
            self._operation = None

    def finish(self) -> None:
        if not self.active or self.worker.weight_transfer_engine is not self.facade:
            raise Refusal("V2 native finish has no owned raw session")
        self._operation = "finish"
        try:
            self.worker.finish_weight_update()
            self.active = False
        finally:
            self._operation = None

    def _close_importer(self) -> None:
        if self.backend == "ipc":
            self.engine._packed_importer.close()  # Pinned IPC finish/shutdown ownership.

    def abort(self) -> None:
        if self.worker.weight_transfer_engine is not self.facade or not self.active:
            return
        try:
            self._close_importer()
            self.engine.reset_weight_update_target()
        finally:
            # vLLM 0.28 exposes no abort method. Mirror only this owned session's
            # native Worker.update_weights failure cleanup, never another owner.
            self.worker._weight_update_active = False
            self.active = False


def native_weight_session(worker: Any, model: nn.Module) -> VLLM028WeightSession:
    native = import_module("vllm")
    require_version(native.__version__)
    nccl = import_module("vllm.distributed.weight_transfer.nccl_engine").NCCLWeightTransferEngine
    ipc = import_module("vllm.distributed.weight_transfer.ipc_engine").IPCWeightTransferEngine
    engine = worker.weight_transfer_engine
    backend = "nccl" if type(engine) is nccl else "ipc" if type(engine) is ipc else None
    if backend is None:
        raise Refusal("V2 native raw session rejects unqualified transport/draft/RDT engines")
    return VLLM028WeightSession(worker, model, backend=backend, version=native.__version__)


__all__ = ["VLLM028WeightSession", "native_weight_session"]
