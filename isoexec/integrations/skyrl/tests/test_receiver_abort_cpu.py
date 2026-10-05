"""Worker-local native cleanup does not require another coordinator RPC."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver
from isoexec.runtimes.vllm.weight_session_v028 import VLLM028WeightSession


@pytest.mark.parametrize("operation", ["payload", "finish", "abort"])
@pytest.mark.parametrize("host_cleanup_fails", [False, True])
def test_failed_updates_close_the_owned_native_bracket(monkeypatch, operation, host_cleanup_fails):
    worker: Any = AppliedWeightReceiver()
    calls = []
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None),
                                         speculative_config=None, lora_config=None)
    worker.weight_transfer_engine = SimpleNamespace(reset_weight_update_target=lambda: calls.append("native_abort"))
    worker._weight_update_active = False

    def native_start():
        worker.weight_transfer_engine.start_weight_update()
        worker._weight_update_active = True

    worker.start_weight_update = native_start
    session = VLLM028WeightSession(worker, nn.Linear(1, 1, dtype=torch.bfloat16), backend="nccl", version="0.28.0")
    worker._ix_native_session = session
    session.start(is_checkpoint_format=False)
    worker._skyrl_weight_update_active = True
    worker._ix_applied_receipt = {"phase": "APPLIED"}
    worker._ix_update = None
    host = SimpleNamespace(phase="UPDATING")

    def host_fail(reason):
        calls.append("host_failed")
        host.phase = "FAILED"
        if host_cleanup_fails:
            raise RuntimeError("host context cleanup failed")

    host.fail_weight_update = host_fail
    monkeypatch.setattr("isoexec.integrations.skyrl.receiver._v2_host", lambda receiver: host)
    if operation == "payload":
        with pytest.raises(Refusal, match="handshake"):
            worker._skyrl_load_kernel_weights([("weight", torch.ones(1))])
    elif operation == "finish":
        with pytest.raises(Refusal, match="payload or handshake"):
            worker.skyrl_finish_weight_update()
    elif host_cleanup_fails:
        with pytest.raises(RuntimeError, match="host context cleanup failed"):
            worker.isoexec_abort_weight_update("coordinator abort")
    else:
        assert worker.isoexec_abort_weight_update("coordinator abort")["phase"] == "FAILED"
    assert calls == ["native_abort", "host_failed"]
    assert not session.active and not worker._weight_update_active
    assert not worker._skyrl_weight_update_active and worker._ix_applied_receipt is None
    assert host.phase == "FAILED"
