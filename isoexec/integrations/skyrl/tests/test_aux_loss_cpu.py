"""Actual Qwen programs and SkyRL loss callbacks; no CUDA/scheduler qualification."""

from dataclasses import replace
from datetime import timedelta
from contextlib import ExitStack
import importlib
from types import SimpleNamespace

import pytest
import torch

from isoexec.integrations.skyrl.aux_loss import bind, microbatch_aux_loss
from isoexec.integrations.skyrl.tests.test_optimizer_update_cpu import framework  # noqa: F401
from isoexec.model.v2 import ModelSource
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.tests.test_source_cpu import author_package  # noqa: F401
from isoexec.models.v2.qwen2_moe.tests.test_qwen1_5_moe_a2_7b_cpu import (
    checkpoint_fixture,
    configuration,
)
from isoexec.ops.table import OpTable
from isoexec.runtimes.megatron import v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis

pytestmark = pytest.mark.parametrize("framework", [
    "skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper"
], indirect=True)

SOURCE = ModelSource("isoexec.models.v2.qwen2_moe")


def _settings(coefficient=0.001, mode="aux_loss"):
    return SimpleNamespace(moe_aux_loss_coeff=coefficient, moe_router_load_balancing_type=mode)


def _native_scale(monkeypatch, scale=1.0):
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

    monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", torch.tensor(scale))


def _hosts(tmp_path, monkeypatch, recompute=False):
    _abi(monkeypatch)
    captured, preparation, checkpoint = checkpoint_fixture(tmp_path)
    stage = partition(captured, ((0, 2),))[0]
    hosts = []
    for _ in range(2):
        runtime = RuntimeStage(materialize_stage(stage, preparation, trivial_placement(),
            device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference")))
        config = _carrier(1)
        config.finalize_model_grads_func = None
        config.mtp_num_layers = None
        config.num_moe_experts = next(facts["num_experts"] for facts in preparation.metadata.component_facts.values()
                                     if facts.get("kind") == "moe")
        config.calculate_per_token_loss = False
        hosts.append(v2.build_host(runtime, config,
            topo=HostTopology.from_placement(runtime.prepared.placement), recompute=recompute))
    return hosts


@pytest.mark.parametrize("recompute", [False, True])
def test_actual_qwen_aux_loss_padding_gradients_and_two_updates(framework, tmp_path, monkeypatch, recompute):
    _native_scale(monkeypatch)
    actual, expected = _hosts(tmp_path, monkeypatch, recompute)
    helper = bind(actual, SOURCE, configuration(), _settings())
    expected_helper = bind(expected, SOURCE, configuration(), _settings())
    assert helper is not None and expected_helper is not None
    # Two sequences, lengths three and one, packed into aligned four/two rows.
    ids = torch.tensor([[1, 2, 3, 0, 4, 0]])
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=torch.tensor([0, 4, 6], dtype=torch.int32))
    data = {"attention_mask": torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]]),
            "packed_seq_params": packed, "num_microbatches": 1, "num_real_microbatches": 1}
    mask = torch.tensor([True, True, True, False, True, False])
    optimizers = [torch.optim.SGD(host.parameters(), lr=0.1) for host in (actual, expected)]
    for _ in range(2):
        observations = []
        for host, optimizer in zip((actual, expected), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            if host is actual:
                with microbatch_aux_loss(host, helper, [data]) as reports:
                    logits = host(ids, packed_seq_params=packed)
                    logits.float().square().mean().backward()
                assert reports[0]["moe_aux_loss"] > 0
                assert reports[0]["moe_aux_loss_coeff"] == 0.001
                assert host.last_aux == {}
                assert host.aux_loss_injector is None
            else:
                logits = host(ids, packed_seq_params=packed)
                weighted, _ = expected_helper(host.last_aux, mask, packed.cu_seqlens_q_padded)
                (logits.float().square().mean() + weighted).backward()
            gradients = {name: p.grad.clone() for name, p in host.named_parameters() if p.grad is not None}
            assert any(grad.abs().sum() > 0 for name, grad in gradients.items() if name.endswith("router.weight"))
            observations.append((logits.detach(), gradients))
            optimizer.step()
        assert torch.equal(observations[0][0], observations[1][0])
        assert observations[0][1].keys() == observations[1][1].keys()
        for name in observations[0][1]:
            torch.testing.assert_close(observations[0][1][name], observations[1][1][name], rtol=0, atol=0)
        for left, right in zip(actual.parameters(), expected.parameters(), strict=True):
            assert torch.equal(left, right)


@pytest.mark.parametrize("probabilities,top_k,expected_loss,expected_gradients", [
    ([[0.9, 0.1], [0.1, 0.9]], 1, 3.6, [[0.18, -0.18], [-0.18, 0.18]]),
    ([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]], 2, 2.8,
     [[0.24, 0.18, -0.28, -0.14], [-0.14, -0.28, 0.18, 0.24]]),
])
def test_aux_loss_balances_each_layer(framework, tmp_path, monkeypatch,
                                     probabilities, top_k, expected_loss, expected_gradients):
    raw = {**configuration(), "num_experts": len(probabilities[0]), "num_experts_per_tok": top_k}
    monkeypatch.setattr(
        "isoexec.models.v2.qwen2_moe.tests.test_qwen1_5_moe_a2_7b_cpu.configuration", lambda: raw
    )
    host, _ = _hosts(tmp_path, monkeypatch)
    helper = bind(host, SOURCE, raw, _settings(1.0))
    assert helper is not None
    # Each row is one layer's token. Pooling layers would hide their imbalance
    # and cancel the router-logit gradients; these expectations are hand-derived.
    logits = torch.tensor(probabilities).log().requires_grad_()
    scores = tuple(layer.unsqueeze(0) for layer in logits.softmax(-1).unbind(0))
    names = tuple(name for name, _ in host.runtime.plan.aux_outputs)
    actual, _ = helper(dict(zip(names, scores, strict=True)), torch.ones(1, dtype=torch.bool), torch.tensor([0, 1]))
    torch.testing.assert_close(actual, torch.tensor(expected_loss))
    actual.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad, torch.tensor(expected_gradients))


def test_aux_loss_matches_masked_probability_formula(framework, tmp_path, monkeypatch):
    host, _ = _hosts(tmp_path, monkeypatch)
    helper = bind(host, SOURCE, configuration(), _settings(1.0))
    assert helper is not None
    logits = torch.tensor([[2., 0., -1., -2.], [0., 3., -1., -2.], [9., -1., 0., -2.]], requires_grad=True)
    scores = logits.softmax(-1)
    aux = {name: scores for name, _ in host.runtime.plan.aux_outputs}
    actual, _ = helper(aux, torch.tensor([True, True, False]), torch.tensor([0, 3]))
    # In each of two layers, both valid tokens select experts 0 and 1, each
    # taking half the assignments: 2 layers * 4 experts * 1/2 assignment share.
    expected = 4 * scores[:2, :2].mean(0).sum()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad is not None
    assert torch.equal(logits.grad[2], torch.zeros(4))
    assert logits.grad[:2].abs().sum() > 0


def test_microbatch_grouping_defines_the_objective(framework, tmp_path, monkeypatch):
    raw = {**configuration(), "num_experts": 2, "num_experts_per_tok": 1}
    monkeypatch.setattr(
        "isoexec.models.v2.qwen2_moe.tests.test_qwen1_5_moe_a2_7b_cpu.configuration", lambda: raw
    )
    host, _ = _hosts(tmp_path, monkeypatch)
    helper = bind(host, SOURCE, raw, _settings(1.0))
    assert helper is not None
    scores = torch.tensor([[0.9, 0.1], [0.1, 0.9]], requires_grad=True)
    names = tuple(name for name, _ in host.runtime.plan.aux_outputs)
    separate = [helper({name: row[None] for name in names}, torch.ones(1), torch.tensor([0, 1]))[0]
                for row in scores]
    merged = helper({name: scores for name in names}, torch.ones(2), torch.tensor([0, 2]))[0]
    # Two layers: per-layer losses are 1.8 for separate one-token batches and
    # 1.0 for the combined batch. Averaging must retain the chosen grouping.
    torch.testing.assert_close(torch.stack(separate).mean(), torch.tensor(3.6))
    torch.testing.assert_close(merged, torch.tensor(2.0))


def test_synthetic_rows_are_excluded_without_dropping_real_loss_masked_rows(framework, tmp_path, monkeypatch):
    _native_scale(monkeypatch)
    host, _ = _hosts(tmp_path, monkeypatch)
    helper = bind(host, SOURCE, configuration(), _settings(1.0))
    assert helper is not None
    logits = torch.tensor([[2., 1., 0., -1.]] * 4 + [[0., -1., 8., 7.]] * 2, requires_grad=True)
    scores = logits.softmax(-1)
    aux = {name: scores for name, _ in host.runtime.plan.aux_outputs}
    packed = SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 2, 4, 6]))
    batch = {"attention_mask": torch.ones(3, 2), "loss_mask": torch.zeros(3, 1),
             "isoexec_aux_valid_rows": torch.tensor([True, True, False]),
             "num_microbatches": 1, "num_real_microbatches": 1}
    with microbatch_aux_loss(host, helper, [batch]) as reports:
        assert host.aux_loss_injector is not None
        output = host.aux_loss_injector(torch.zeros((), requires_grad=True), aux, packed)
    output.backward()
    reference = logits.detach().clone().requires_grad_()
    expected = reference.softmax(-1)[:4, :2].sum()  # Two layers, four valid tokens, top-2 of four experts.
    expected.backward()
    assert reports[0]["moe_aux_loss"] == pytest.approx(float(expected.detach()))
    assert logits.grad is not None and reference.grad is not None
    torch.testing.assert_close(logits.grad, reference.grad)
    assert logits.grad[:4].abs().sum() > 0
    assert torch.count_nonzero(logits.grad[4:]) == 0


def test_aux_metric_matches_real_microbatch_and_dp_averaging(framework, tmp_path, monkeypatch):
    from isoexec.integrations.skyrl.aux_loss import _merge_metrics
    from skyrl.backends.skyrl_train.workers.worker_utils import reduce_metrics

    host, _ = _hosts(tmp_path, monkeypatch)
    host.runtime.prepared.placement = replace(host.runtime.prepared.placement, dp=Axis(2, 0))
    raw = [{"moe_aux_loss": 1.8, "moe_aux_loss_coeff": 0.01}] * 2
    reports = _merge_metrics(host.runtime.prepared.placement, raw, real_count=2)
    worker_metrics = reduce_metrics({key: [report[key] for report in reports] for key in raw[0]},
                                    sum_loss_metrics=True)
    assert 2 * worker_metrics["moe_aux_loss"] == pytest.approx(1.8)  # DP SUM of two identical ranks.
    assert worker_metrics["moe_aux_loss_coeff"] == 0.01


@pytest.mark.parametrize("recompute", [False, True])
def test_pipeline_aux_reaches_every_stage_router(framework, tmp_path, monkeypatch, recompute):
    """Actual generated stage graphs and PP tensor/autograd boundaries; no native PP scheduler."""
    _abi(monkeypatch)
    _native_scale(monkeypatch)
    captured, preparation, checkpoint = checkpoint_fixture(tmp_path)

    def build(stages):
        hosts = []
        for rank, stage in enumerate(stages):
            placement = replace(trivial_placement(), pp=Axis(len(stages), rank))
            runtime = RuntimeStage(materialize_stage(stage, preparation, placement, device="cpu",
                checkpoint=checkpoint, op_table=OpTable(mode="reference")))
            config = _carrier(len(stages))
            config.num_moe_experts, config.calculate_per_token_loss = 4, False
            hosts.append(v2.build_host(runtime, config, topo=HostTopology.from_placement(placement),
                                       recompute=recompute))
        return hosts

    full = build(partition(captured, ((0, 2),)))[0]
    hosts = build(partition(captured, ((0, 1), (1, 2))))
    helpers = [bind(host, SOURCE, configuration(), _settings(1.0)) for host in hosts]
    ids = torch.tensor([[1, 2, 3, 4]])
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=torch.tensor([0, 4], dtype=torch.int32))
    batch = {"attention_mask": torch.ones(1, 4), "num_microbatches": 1, "num_real_microbatches": 1}
    # Repeat schedules to exercise cleanup and fresh score collection without
    # adding an optimizer update to the GPU validation lifecycle.
    for _ in range(2):
        for host in (*hosts, full):
            host.zero_grad(set_to_none=True)
        with ExitStack() as stack:
            for host, helper in zip(hosts, helpers, strict=True):
                assert helper is not None
                stack.enter_context(microbatch_aux_loss(host, helper, [batch]))
            output = None
            for host in hosts:
                host.set_input_tensor([output])
                output = host(ids, packed_seq_params=packed)
            assert output is not None
            (output.sum() * 0).backward()

        reference_output = full(ids, packed_seq_params=packed)
        expected = reference_output.sum() * 0
        for scores in full.last_aux.values():
            # Independent Switch formula, one layer at a time. No Megatron
            # helper or IsoExec loss helper participates in this oracle.
            selections = torch.nn.functional.one_hot(scores.topk(2, dim=-1).indices, 4).sum((0, 1))
            expected = expected + (scores.sum(0) * selections).sum() * (4 / (2 * 4 * 4))
        expected.backward()
        reference_parameters = dict(full.named_parameters())
        routers = 0
        for host in hosts:
            assert host.last_aux == {} and host.aux_loss_injector is None
            for name, parameter in host.named_parameters():
                if name.endswith("router.weight"):
                    routers += 1
                    assert parameter.grad is not None and parameter.grad.abs().sum() > 0
                    torch.testing.assert_close(parameter.grad, reference_parameters[name].grad, rtol=1e-5, atol=1e-7)
        assert routers == 2


def test_invalid_native_options_are_checked_before_model_build(framework):
    from skyrl.train.config.config import MegatronConfig

    _, integration = framework
    for invalid in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite nonnegative"):
            integration.validate_model_options(MegatronConfig(moe_aux_loss_coeff=invalid))
    for mode in ("seq_aux_loss", "global_aux_loss", "sinkhorn"):
        with pytest.raises(ValueError, match="supports only"):
            integration.validate_model_options(MegatronConfig(moe_router_load_balancing_type=mode))


def test_disabled_and_distributed_refusal(framework, tmp_path, monkeypatch):
    host, _ = _hosts(tmp_path, monkeypatch)
    raw = configuration()
    assert bind(object(), SOURCE, raw, _settings(0, "none")) is None
    assert bind(host, SOURCE, raw, _settings(0)) is None
    assert bind(host, SOURCE, raw, _settings(0.001, "none")) is None
    # Standard aux loss is controlled by training settings, not HF checkpoint defaults.
    assert bind(host, SOURCE, {**raw, "router_aux_loss_coef": 0}, _settings()) is not None
    placement = host.runtime.prepared.placement
    host.runtime.prepared.placement = replace(placement, pp=Axis(2, 0, object()))
    assert bind(host, SOURCE, raw, _settings()) is not None
    host.runtime.prepared.placement = replace(placement, cp=Axis(2, 0, object()))
    with pytest.raises(ValueError, match="requires CP=1"):
        bind(host, SOURCE, raw, _settings())
    host.runtime.prepared.placement = placement


def test_masked_padding_and_subsequence_layout(framework, tmp_path, monkeypatch):
    _native_scale(monkeypatch)
    host, _ = _hosts(tmp_path, monkeypatch)
    helper = bind(host, SOURCE, configuration(), _settings())
    assert helper is not None
    names = tuple(name for name, _ in host.runtime.plan.aux_outputs)
    logits = torch.tensor([[1., 0., -1., 2.], [0., 1., -2., 2.], [8., -1., 0., 0.],
                           [1., 3., 0., 2.], [2., 0., 4., 1.], [9., -2., 0., 1.]], requires_grad=True)
    probabilities = logits.softmax(-1)
    data = {"attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]]),
            "packed_seq_params": SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 3, 6])),
            "sub_seq_lengths": [torch.tensor([2, 2])], "num_microbatches": 1, "num_real_microbatches": 1}
    with microbatch_aux_loss(host, helper, [data]) as reports:
        assert host.aux_loss_injector is not None
        loss = host.aux_loss_injector(torch.zeros((), requires_grad=True),
            {name: probabilities for name in names}, data["packed_seq_params"])
    loss.backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[[2, 5]]) == 0
    assert logits.grad[[0, 1, 3, 4]].abs().sum() > 0
    data["attention_mask"] = torch.zeros(1, 6)
    data.pop("sub_seq_lengths")
    data["packed_seq_params"] = SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 6]))
    with microbatch_aux_loss(host, helper, [data]) as reports:
        assert host.aux_loss_injector is not None
        zero = host.aux_loss_injector(torch.zeros((), requires_grad=True),
            {name: probabilities for name in names}, data["packed_seq_params"])
    assert float(zero.detach()) == reports[0]["moe_aux_loss"] == 0.0
    # Schedule padding still has attended tokens, but contributes no aux loss.
    data["attention_mask"] = torch.ones(1, 6)
    data["is_padding_batch"] = True
    data["num_real_microbatches"] = 0
    with microbatch_aux_loss(host, helper, [data]) as reports:
        assert host.aux_loss_injector is not None
        zero = host.aux_loss_injector(torch.zeros((), requires_grad=True),
            {name: probabilities for name in names}, data["packed_seq_params"])
    assert float(zero.detach()) == reports[0]["moe_aux_loss"] == 0.0


def test_model_selected_helper_uses_packing_and_gradients_without_qwen_loss_selection(
    framework, tmp_path, monkeypatch, author_package,
):
    """Exercise a different authored scalar objective through the same adapter."""
    _native_scale(monkeypatch)
    host, _ = _hosts(tmp_path, monkeypatch)
    (author_package / "model.py").write_text(
        "import torch\n"
        "def build_aux_loss(raw, *, metadata, placement, aux_outputs):\n"
        "    name, coefficient = aux_outputs[0], raw['sequence_coefficient']\n"
        "    def loss(aux, token_mask, cu_seqlens):\n"
        "        rows = torch.arange(token_mask.numel(), device=token_mask.device)\n"
        "        weights = ((rows >= cu_seqlens[:-1, None]) &\n"
        "                   (rows < cu_seqlens[1:, None])) * token_mask\n"
        "        count = weights.sum(-1)\n"
        "        means = (weights * aux[name][:, 0]).sum(-1) / count.clamp_min(1)\n"
        "        value = means.sum() / (count > 0).sum().clamp_min(1)\n"
        "        return coefficient * value, {'sequence_mean': value}\n"
        "    return loss\n"
    )
    # The generic adapter must not use Qwen's coefficient to choose or disable
    # this helper. Only the selected package interprets its loss configuration.
    raw = {"sequence_coefficient": 0.25, "router_aux_loss_coef": 0}
    helper = bind(host, ModelSource(author_package.name), raw, _settings(0, "none"))
    assert helper is not None
    with pytest.raises(ValueError, match="not both"):
        bind(host, ModelSource(author_package.name), raw, _settings())
    name = host.runtime.plan.aux_outputs[0][0]
    values = torch.arange(24, dtype=torch.float32).reshape(6, 4).requires_grad_()
    host.last_aux = {name: values}
    data = {"attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
            "packed_seq_params": SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 3, 6])),
            "num_microbatches": 1, "num_real_microbatches": 1}
    with microbatch_aux_loss(host, helper, [data]) as reports:
        assert host.aux_loss_injector is not None
        loss = host.aux_loss_injector(torch.zeros((), requires_grad=True), host.last_aux, data["packed_seq_params"])
    expected = (values[:2, 0].mean() + values[3, 0]) / 2
    assert loss.item() == 0  # Native aux injection leaves the forward value unchanged.
    assert reports == [{"sequence_mean": float(expected.detach())}]
    assert host.last_aux == {}
    loss.backward()
    assert values.grad is not None
    assert torch.equal(values.grad[:, 0], torch.tensor([0.0625, 0.0625, 0., 0.125, 0., 0.]))
    assert torch.count_nonzero(values.grad[:, 1:]) == 0

    # A failure must also consume the old outputs; retrying cannot reuse them.
    host.last_aux = {"unrelated_output": values}
    with pytest.raises(KeyError):
        with microbatch_aux_loss(host, helper, [data]):
            assert host.aux_loss_injector is not None
            host.aux_loss_injector(torch.zeros((), requires_grad=True), host.last_aux, data["packed_seq_params"])
    assert host.last_aux == {}
    assert host.aux_loss_injector is None


@pytest.mark.parametrize("loss_name", ["ppo", "cross_entropy"])
@pytest.mark.parametrize("recompute", [False, True])
def test_native_worker_wires_aux_into_real_skyrl_loss_and_updates(
    framework, tmp_path, monkeypatch, loss_name, recompute,
):
    """Normal imports and actual loss closure; CPU scheduling analogue only."""
    from skyrl.train.config.config import TrainerConfig
    from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
    from skyrl.backends.skyrl_train.workers.worker_utils import BaseBatchIterator
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
    from isoexec.integrations.skyrl.aux_batch import worker_microbatches

    _native_scale(monkeypatch)

    _, integration = framework
    wrapper_module = importlib.import_module("skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper")
    mpu = wrapper_module.mpu
    assert not torch.distributed.is_initialized()
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1,
                                         timeout=timedelta(seconds=10))
    try:
        group = torch.distributed.group.WORLD
        for name in ("get_tensor_model_parallel_world_size", "get_data_parallel_world_size",
                     "get_context_parallel_world_size", "get_pipeline_model_parallel_world_size"):
            monkeypatch.setattr(mpu, name, lambda *args, **kwargs: 1)
        for name in ("get_tensor_model_parallel_rank", "get_context_parallel_rank",
                     "get_pipeline_model_parallel_last_rank"):
            monkeypatch.setattr(mpu, name, lambda *args, **kwargs: 0)
        for name in ("get_tensor_model_parallel_group", "get_context_parallel_group",
                     "get_pipeline_model_parallel_group"):
            monkeypatch.setattr(mpu, name, lambda *args, **kwargs: group)
        for name in ("is_pipeline_first_stage", "is_pipeline_last_stage"):
            monkeypatch.setattr(mpu, name, lambda *args, **kwargs: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
        actual, expected = _hosts(tmp_path, monkeypatch, recompute)
        raw = configuration()
        cfg = TrainerConfig()
        cfg.remove_microbatch_padding = True
        cfg.policy.model.path = str(tmp_path)
        cfg.policy.megatron_config.moe_router_load_balancing_type = "aux_loss"
        cfg.policy.megatron_config.moe_aux_loss_coeff = 0.001
        cfg.algorithm.policy_loss_type = loss_name
        cfg.algorithm.use_kl_loss = cfg.algorithm.use_entropy_loss = False
        cfg.algorithm.enable_sample_support_replay = False
        # SkyRL's Worker carries the root IsoExec fields. A zero task loss makes a disconnected auxiliary
        # branch fail the test.
        worker = SimpleNamespace(cfg=cfg, enable_isoexec=True, isoexec_model=None, strategy=SimpleNamespace(),
            policy_loss_fn=lambda scores, *args, **kwargs: (scores.sum() * 0, {}),
            forward_backward=lambda *args, **kwargs: None,
            _set_expandable_segments=lambda enabled: None)

        def build(worker, **kwargs):
            worker._isoexec_optimizer = None
            return [actual]

        monkeypatch.setattr(integration, "build_module", build)
        monkeypatch.setattr(integration, "install_residency", lambda worker: None)
        monkeypatch.setattr(integration.model_folder, "configuration_path", lambda path: path)
        monkeypatch.setattr(integration.model_folder, "source_config", lambda *args: (SOURCE, raw))
        monkeypatch.setattr("transformers.AutoConfig.from_pretrained", lambda *args, **kwargs: SimpleNamespace())
        monkeypatch.setattr("skyrl.utils.tok.get_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr("skyrl.backends.skyrl_train.distributed.megatron.optimizer.get_megatron_optimizer_param_scheduler",
                            lambda **kwargs: None)
        monkeypatch.setattr("skyrl.backends.skyrl_train.utils.profiler.build_profiler_from_policy_cfg", lambda cfg: None)
        monkeypatch.setattr("isoexec.integrations.skyrl.online_prescore.install_worker", lambda worker: None)
        integration.init_model(worker, str(tmp_path), 2)
        expected_helper = bind(expected, SOURCE, raw, cfg.policy.megatron_config)
        assert expected_helper is not None
        assert not hasattr(worker.model, "_aux_loss_fn")
        assert type(worker.model).__module__ == "isoexec.integrations.skyrl.aux_loss"

        def schedule(*, forward_step_func, data_iterator, model, num_microbatches, **kwargs):
            metrics = []
            MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0 / num_microbatches))
            for _ in range(num_microbatches):
                outputs, loss_fn = forward_step_func(data_iterator, model[0])
                loss, report = loss_fn(outputs)
                # Megatron's two-output loss callback uses this exact PP1 scaling.
                (loss / num_microbatches).backward()
                metrics.append(report)
            return metrics

        monkeypatch.setattr(wrapper_module, "get_forward_backward_func", lambda: schedule)

        def batch(padding=False):
            return {"sequences": torch.tensor([[1, 2, 3, 4]]),
                    "attention_mask": torch.ones(1, 4, dtype=torch.long),
                    "position_ids": torch.arange(4).unsqueeze(0), "num_actions": 3,
                    "old_action_log_probs": torch.zeros(1, 3), "base_action_log_probs": torch.zeros(1, 3),
                    "advantages": torch.ones(1, 3), "loss_mask": torch.ones(1, 3),
                    "rollout_action_logprobs": torch.zeros(1, 3), "rollout_expert_indices": None,
                    "num_microbatches": 2, "num_real_microbatches": 1, "is_padding_batch": padding}

        optimizers = [torch.optim.SGD(host.parameters(), lr=0.1) for host in (actual, expected)]
        for _ in range(2):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            micro_batches = [batch(), batch(True)]
            with worker_microbatches(worker):
                for item in micro_batches:
                    native_batch = TrainingInputBatch({"sequences": item["sequences"],
                                                       "attention_mask": item["attention_mask"]})
                    native_batch.metadata = {"response_length": 3, "is_padding_batch": item["is_padding_batch"]}
                    BaseBatchIterator.batch_to_experience(native_batch)
                reports = worker.model.forward_backward_mini_batch(micro_batches, 4, 1,
                                                                    temperature=1.0, return_per_token_outputs=False)
            assert reports[0]["moe_aux_loss"] > 0
            assert reports[1]["moe_aux_loss"] == 0
            assert actual.last_aux == {}
            assert actual.aux_loss_injector is None
            expected(batch()["sequences"], packed_seq_params=SimpleNamespace(
                qkv_format="thd", cu_seqlens_q_padded=torch.tensor([0, 4], dtype=torch.int32)))
            auxiliary, _ = expected_helper(expected.last_aux, torch.ones(4, dtype=torch.bool), torch.tensor([0, 4]))
            auxiliary.backward()
            left, right = dict(actual.named_parameters()), dict(expected.named_parameters())
            for name in left:
                if name.endswith("router.weight"):
                    assert left[name].grad is not None and left[name].grad.abs().sum() > 0
                    torch.testing.assert_close(left[name].grad, right[name].grad, rtol=0, atol=0)
            for optimizer in optimizers:
                optimizer.step()
            for name in left:
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()
