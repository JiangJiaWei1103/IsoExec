"""Native completion makes updated registered weights visible before export."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.integrations.skyrl.tests import test_native_weight_sync_cpu

framework = test_native_weight_sync_cpu.framework
worker = test_native_weight_sync_cpu.worker
qwen_stage = test_native_weight_sync_cpu.qwen_stage
production_bindings = test_native_weight_sync_cpu.production_bindings
tp_group = test_native_weight_sync_cpu.tp_group
vllm_config = test_native_weight_sync_cpu.vllm_config
pair = test_native_weight_sync_cpu.pair


@pytest.mark.parametrize("overlap", [False, True])
def test_optimizer_completion_exports_current_weights_and_preserves_ties(pair, framework, monkeypatch, overlap):
    from megatron.core.distributed import DistributedDataParallel

    policy, source, _ = pair
    parameter = policy.graph_module.embed.weight
    ddp = DistributedDataParallel(policy.config, SimpleNamespace(), policy, pg_collection=policy.pg_collection)
    def finish_gather(*, skip_next_bucket_dispatch):
        assert overlap and skip_next_bucket_dispatch
        with torch.no_grad():
            parameter.fill_(0.75)

    ddp.bucket_groups = [SimpleNamespace(ddp_config=SimpleNamespace(overlap_param_gather=overlap),
                                         finish_param_sync=finish_gather)]
    ddp.expert_parallel_bucket_groups = []
    ddp.start_param_sync = lambda **kwargs: pytest.fail("Completion must not restart parameter gathers")

    def step(optimizer, model, scheduler, *, name):
        assert name == "actor"
        if not overlap:
            with torch.no_grad():
                parameter.fill_(0.75)
        return 2.0

    worker = SimpleNamespace(actor_module=[ddp], optimizer=object(), model=object(), scheduler=object(),
                             strategy=SimpleNamespace(optimizer_step=step))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    result = framework.integration.optimizer_step(worker)

    assert result == 2.0
    assert policy.graph_module.embed.weight is policy.graph_module.head.weight is parameter
    assert torch.equal(dict(source.iter_full())["body.embed.weight"], torch.full_like(parameter, 0.75))


def test_native_optimizer_failure_is_propagated_without_param_sync(pair, framework, monkeypatch):
    policy, _, _ = pair

    def failed(*args, **kwargs):
        raise RuntimeError("optimizer failed")

    worker = SimpleNamespace(actor_module=[policy], optimizer=object(), model=object(), scheduler=object(),
                             strategy=SimpleNamespace(optimizer_step=failed))
    completed = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: completed.append(True))

    with pytest.raises(RuntimeError, match="optimizer failed"):
        framework.integration.optimizer_step(worker)
    assert not completed
