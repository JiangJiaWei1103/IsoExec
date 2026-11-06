"""Native provider contracts with CPU allocation and DDP/optimizer collaborators."""

import importlib
import json
import math
import re
import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file
from torch import nn

from isoexec.config import IsoExecConfig
from isoexec.integrations.skyrl import config as integration_config
from isoexec.integrations.skyrl.tests.test_config_cpu import config as skyrl_config
from isoexec.compiler.realization.tests.test_weights_cpu import qwen_config
from isoexec.compiler.realization.weights import ignored_patterns
from isoexec.compiler.source import ModelSource
from isoexec.ops.table import OpTable


@pytest.fixture
def framework(monkeypatch):
    from megatron.core import distributed, optimizer
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.ops.collectives import pik_tp_invariant
    from isoexec.runtimes import trainer_installs
    from isoexec.runtimes.megatron import _binding, model

    config = ModuleType("skyrl.train.config")
    config.get_config_as_dict = lambda value: vars(value)
    config.DEFAULT_TRANSFORMER_CONFIG_KWARGS = {"deterministic_mode": False}
    optim = ModuleType("skyrl.backends.skyrl_train.distributed.megatron.optimizer")
    optim.init_megatron_optim_config = lambda section, kwargs: OptimizerConfig(
        lr=section.lr, bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=True, **kwargs,
    )
    for module in (config, optim):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "skyrl.train.config.config", config)
    integration = importlib.import_module("isoexec.integrations.skyrl.megatron")
    installs, transports = [], []

    def install(path, *, source, raw_config, deterministic_attention_backward):
        installs.append((path, source, raw_config, deterministic_attention_backward))
        return {}

    def select_transport(side):
        transports.append(side)
        return "nccl"

    monkeypatch.setattr(trainer_installs, "install_trainer_kernels", install)
    monkeypatch.setattr(pik_tp_invariant, "select_trainer_transport", select_transport)
    group = torch.distributed.ProcessGroup(0, 1)
    groups = SimpleNamespace(tp=group, pp=group)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: groups)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    allocate = model.allocate_tensors
    monkeypatch.setattr(model, "allocate_tensors", lambda module, **kwargs: allocate(module, device=torch.device("cpu")))
    reference = OpTable(mode="reference")
    monkeypatch.setattr(_binding, "OpTable", lambda: reference)
    monkeypatch.setattr(_binding, "bind_row_parallel",
                        lambda **kwargs: reference.bind("collectives.row_parallel", site=kwargs["site"]))
    factory = importlib.import_module("isoexec.runtimes.megatron.factory")
    inputs = factory.text_inputs
    bounds = []

    def cpu_inputs(author, **kwargs):
        bounds.append(kwargs["max_tokens"])
        return inputs(author, **{**kwargs, "device": "cpu"})

    monkeypatch.setattr(factory, "text_inputs", cpu_inputs)

    class DDP(nn.Module):
        def __init__(self, config, ddp_config, module, *, pg_collection):
            super().__init__()
            self.config, self.ddp_config, self.module = config, ddp_config, module
            self.pg_collection = pg_collection

        def no_sync(self):
            raise AssertionError("CPU provider test executed DDP synchronization")

    def optimizer_for(config, model_chunks, **kwargs):
        return SimpleNamespace(config=config, model_chunks=model_chunks, pg_collection=kwargs["pg_collection"],
                               param_groups=[{"params": list(model_chunks[0].parameters())}])

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    monkeypatch.setattr(optimizer, "get_megatron_optimizer", optimizer_for)
    return SimpleNamespace(integration=integration, model=model, groups=groups, bounds=bounds,
                           installs=installs, transports=transports)


def test_tp2_provider_keeps_current_parameters_in_ddp_and_optimizer(framework, worker, monkeypatch):
    from isoexec.ops import _dispatch
    from isoexec.runtimes.megatron import _binding

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    production, reference = OpTable(), OpTable(mode="reference")

    def bind(op, **kwargs):
        return (production if op == "logprobs.log_softmax" else reference).bind(op, **kwargs)

    monkeypatch.setattr(_binding, "OpTable", lambda: SimpleNamespace(bind=bind))
    framework.groups.tp = torch.distributed.ProcessGroup(0, 2)
    worker.cfg.policy.megatron_config.tensor_model_parallel_size = 2
    modules = framework.integration.build_module(
        worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
    )
    model = modules[0].module
    graph = model.graph_module
    assert graph.embed.weight.shape == (64, 16) and graph.head.weight is graph.embed.weight
    assert graph.get_parameter("layers.0.mlp.down").shape == (16, 16)
    assert graph.get_submodule("layers.1.mixer").kv_heads_local == 1
    from isoexec.compiler.capture.export_normalize import _checked_output

    guard = next(node for node in graph.graph.nodes if node.target is _checked_output and node.args[2] == "head")
    assert guard.args[3][-1] == guard.args[4][-2] == 64
    assert all(not parameter.is_meta for parameter in model.parameters())
    assert graph.embed.weight.tensor_model_parallel
    assert not graph.norm.weight.tensor_model_parallel
    assert modules[0].pg_collection is framework.groups
    assert {id(parameter) for group in worker._isoexec_optimizer.param_groups for parameter in group["params"]} == {
        id(parameter) for parameter in model.parameters()
    }


@pytest.mark.parametrize("rank", [0, 1])
def test_pp2_provider_loads_local_layers_and_shared_hf_aliases(framework, worker, rank):
    framework.groups.pp = torch.distributed.ProcessGroup(rank, 2)
    worker.cfg.policy.megatron_config.pipeline_model_parallel_size = 2
    modules = framework.integration.build_module(
        worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
    )
    model = modules[0].module
    graph = model.graph_module
    assert model.pre_process == (rank == 0) and model.post_process == (rank == 1)
    assert model._mrope
    assert set(graph.layers._modules) == {str(rank)}
    shared = model.shared_embedding_or_output_weight()
    assert shared.shared_embedding
    assert bool(getattr(shared, "shared", False)) == (rank == 1)
    assert torch.equal(shared, torch.full_like(shared, 0.25))
    assert all(not parameter.is_meta for parameter in model.parameters())
    assert {id(parameter) for group in worker._isoexec_optimizer.param_groups for parameter in group["params"]} == {
        id(parameter) for parameter in model.parameters()
    }


@pytest.fixture(params=["original", "renamed_without_config"])
def worker(tmp_path, framework, monkeypatch, request):
    source = ModelSource("isoexec.models.qwen3_5")
    if request.param != "original":
        package = tmp_path / ("custom_weight_author" if request.param == "custom_weights" else "another_author")
        package.mkdir()
        (package / "model.py").write_text(
            "from isoexec.models.qwen3_5.model import Qwen3_5ForConditionalGeneration as Base\n"
            "class Qwen3_5ForConditionalGeneration(Base):\n"
            "    def __init__(self, config):\n"
            "        super().__init__(config)\n"
            "        del self.config\n"
        )
        if request.param == "custom_weights":
            (package / "weight.py").write_text(
                "from transformers.core_model_loading import WeightRenaming\n"
                "from isoexec.models.qwen3_5.weight import checkpoint_conversion_mapping as base_mapping\n"
                "def checkpoint_conversion_mapping(config):\n"
                "    return [WeightRenaming(r'^custom\\.', ''), *base_mapping(config)]\n"
            )
        else:
            (package / "weight.py").write_text(
                "from isoexec.models.qwen3_5.weight import checkpoint_conversion_mapping\n"
            )
        monkeypatch.syspath_prepend(str(tmp_path))
        source = ModelSource(package.name)
    raw = json.loads(qwen_config().to_json_string())
    author = source.build_meta(raw)
    # HF's own model names the checkpoint tensors that conversion consumes.
    config = source.build_config(raw)
    with torch.device("meta"):
        reference = transformers.Qwen3_5ForConditionalGeneration(config)
    ignored = ignored_patterns(config)
    weights = {name: torch.full(tensor.shape, 0.25) for name, tensor in reference.state_dict().items()
               if not any(re.search(pattern, name) for pattern in ignored)}
    if request.param == "custom_weights":
        weights = {f"custom.{name}": tensor for name, tensor in weights.items()}
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(raw))
    mc = SimpleNamespace(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, expert_tensor_parallel_size=1,
        fp8=None, fp8_recipe=None, fp8_param=None, fp8_amax_compute_algo=None, model_config_kwargs={},
        mtp_num_layers=None, moe_router_load_balancing_type="none", moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32", moe_router_score_function=None, moe_router_enable_expert_bias=False,
        transformer_config_kwargs={"deterministic_mode": True}, optimizer_config_kwargs={},
    )
    policy = SimpleNamespace(model=SimpleNamespace(path=str(tmp_path)), megatron_config=mc,
                             optimizer_config=SimpleNamespace(lr=3e-5))
    ref = deepcopy(policy)
    ref.megatron_config.transformer_config_kwargs["deterministic_mode"] = False
    cfg = SimpleNamespace(policy=policy, ref=ref, gradient_checkpointing=False,
                          _isoexec_config=IsoExecConfig(trainer_capture_max_tokens=16))
    worker = SimpleNamespace(cfg=cfg, _isoexec_section_name="policy", isoexec_model={"source": source.to_dict()})
    monkeypatch.setattr(framework.integration.model_folder, "source_config", lambda *args: (source, raw))
    worker.source, worker.raw = source, raw
    worker.parameter_dtypes = {name: parameter.dtype for name, parameter in author.named_parameters(remove_duplicate=False)}
    yield worker
    if request.param != "original":
        for name in (f"{source.package}.model", f"{source.package}.weight", source.package):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("role,training", [("policy", True), ("policy", False), ("ref", False)])
def test_policy_and_reference_use_loaded_native_parameters(framework, worker, role, training):
    worker._isoexec_section_name = role
    original = deepcopy(worker.raw)
    modules = framework.integration.build_module(
        worker, wrap_with_ddp=training,
        ddp_config=SimpleNamespace(grad_reduce_in_fp32=True, overlap_grad_reduce=False),
        lora_config=None, bf16=True,
    )
    wrapped = modules[0]
    model = wrapped.module if training else wrapped

    assert isinstance(model, framework.model.MegatronModel)
    assert model.source == worker.source
    assert model.training is model.graph_module.training is training
    assert model.hf_config.to_dict() == worker.source.build_config(worker.raw).to_dict()
    assert model.pg_collection is framework.groups
    assert model.config.deterministic_mode is (role == "policy")
    assert model.config.hidden_size == 16 and model.config.num_layers == 2
    assert model.config.bf16 and model.config.pipeline_dtype == torch.bfloat16
    assert not model.config.gradient_accumulation_fusion and model.config.variable_seq_lengths
    assert model.graph_module.embed.weight is model.graph_module.head.weight
    assert {name: parameter.dtype for name, parameter in model.graph_module.named_parameters(remove_duplicate=False)} == (
        worker.parameter_dtypes
    )
    assert torch.equal(model.graph_module.embed.weight, torch.full_like(model.graph_module.embed.weight, 0.25))
    assert framework.bounds == [16] and worker.raw == original
    # The census inputs are the same source and config the model was built from.
    assert [(path, source, deterministic) for path, source, _, deterministic in framework.installs] == [
        (getattr(worker.cfg, role).model.path, worker.source, role == "policy")
    ]
    assert worker.source.build_config(framework.installs[0][2]).to_dict() == model.hf_config.to_dict()
    assert framework.transports == ["TRAINER"]
    if training:
        optimizer = worker._isoexec_optimizer
        assert optimizer.model_chunks == modules and optimizer.pg_collection is framework.groups
        assert optimizer.config.lr == 3e-5
        assert wrapped.ddp_config.grad_reduce_in_fp32 and not wrapped.ddp_config.overlap_grad_reduce
        assert all(actual is expected for actual, expected in
                   zip(optimizer.param_groups[0]["params"], model.parameters(), strict=True))
        assert model.config.no_sync_func == wrapped.no_sync
        assert model.config.finalize_model_grads_func.keywords == {"pg_collection": framework.groups}
    else:
        assert worker._isoexec_optimizer is None


def test_initial_loading_requires_every_registered_parameter(framework, worker):
    checkpoint = worker.cfg.policy.model.path + "/model.safetensors"
    weights = load_file(checkpoint)
    del weights["model.language_model.layers.0.mlp.gate_proj.weight"]
    save_file(weights, checkpoint)

    with pytest.raises(ValueError, match=r"missing model parameters.*graph_module.layers.0.mlp.gate"):
        framework.integration.build_module(worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True)


@pytest.mark.parametrize("bf16,recompute,message", [
    (False, False, "trainer.bf16=True"),
])
def test_native_construction_rejects_unsupported_settings(framework, worker, bf16, recompute, message):
    worker.cfg.gradient_checkpointing = recompute

    with pytest.raises(ValueError, match=re.escape(message)):
        framework.integration.build_module(worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=bf16)
    assert not framework.installs


@pytest.mark.parametrize("span", [1, 2, 3])
def test_native_construction_enables_full_layer_checkpointing(framework, worker, span):
    worker.cfg.gradient_checkpointing = True
    worker.cfg.policy.megatron_config.transformer_config_kwargs["recompute_num_layers"] = span
    wrapped, = framework.integration.build_module(
        worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
    )
    model = wrapped.module
    assert model.config.recompute_granularity == "full"
    assert model.config.recompute_num_layers == span
    assert sum(len(paths) for paths in model.activation_checkpoint_layers) == 2
    assert len(model.activation_checkpoint_layers) == (2 if span == 1 else 1)
    model.set_activation_checkpointing(False)
    assert all(not region.enabled for region in model._activation_checkpoint_regions)
    model.set_activation_checkpointing(True)
    assert all(region.enabled for region in model._activation_checkpoint_regions)


def test_native_checkpointing_rejects_invalid_spans_before_kernel_install(framework, worker):
    worker.cfg.gradient_checkpointing = True
    worker.cfg.policy.megatron_config.transformer_config_kwargs["recompute_num_layers"] = 0
    with pytest.raises(ValueError, match="recompute_num_layers must be positive"):
        framework.integration.build_module(
            worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
        )
    assert not framework.installs


def test_precision_aware_optimizer_installs_mixed_dtype_grad_kernels(framework, worker, monkeypatch):
    from isoexec.runtimes.megatron import grad_kernels

    installed = []
    monkeypatch.setattr(grad_kernels, "install_mixed_dtype_grad_kernels", lambda: installed.append(True))
    worker.cfg.policy.megatron_config.optimizer_config_kwargs["use_precision_aware_optimizer"] = True

    framework.integration.build_module(worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True)

    assert worker._isoexec_optimizer.config.use_precision_aware_optimizer
    assert installed == [True]


def test_wrapper_uses_the_registered_head_without_extra_forward_kwargs(framework, worker):
    from isoexec.integrations.skyrl import scoring

    modules = framework.integration.build_module(
        worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True,
    )
    wrapper = SimpleNamespace(actor_module=modules, remove_microbatch_padding=True)

    scoring.bind(wrapper, modules[0].config)

    assert scoring._find_isoexec_stage(modules) is modules[0]
    assert wrapper._packed_logprobs.args == (modules[0].graph_module.head.log_probs,)
    assert wrapper._forward_kwargs == {} and wrapper._scale_logits is scoring.scale_logits


def test_native_model_full_logprobs_check_accepts_equal_rows_and_rejects_a_bit_difference(
    framework, worker, monkeypatch,
):
    from isoexec.checks import Refusal
    from isoexec.integrations.skyrl import scoring
    from isoexec.ops import logprobs

    modules = framework.integration.build_module(
        worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
    )
    wrapper = SimpleNamespace(actor_module=modules)
    vocab = modules[0].module.hf_config.get_text_config().vocab_size
    logits = torch.stack((torch.zeros(vocab), torch.arange(vocab, dtype=torch.float32))).unsqueeze(0)
    # Uniform logits have logprob -log(vocab); the next row must not be selected.
    data = {
        "sequences": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
        "full_logprob_mask": torch.ones((1, 1)),
        "rollout_full_logprobs": torch.full((1, 1, vocab), -math.log(vocab)),
        "rollout_logprobs": torch.full((1, 1), -math.log(vocab)),
    }
    packed = SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 2], dtype=torch.int32))
    # Keep the real shared API, stage lookup and comparator; substitute only the CUDA producer.
    monkeypatch.setitem(logprobs.__dict__, "full_logprobs_for_check", lambda rows: torch.log_softmax(rows, dim=-1))

    assert scoring.verify_full_distribution(wrapper, logits, data, packed) == 1
    # Token 0 was not sampled; checking only the sampled token would miss this change.
    row = data["rollout_full_logprobs"][0, 0]
    row[0] = torch.nextafter(row[0], torch.tensor(0.0))
    with pytest.raises(Refusal, match="full_distribution.bits"):
        scoring.verify_full_distribution(wrapper, logits, data, packed)


def test_rollout_uses_native_registration_and_preserves_transport(worker, monkeypatch):
    from isoexec.runtimes.vllm import registration

    cfg = skyrl_config()
    cfg.trainer.algorithm.temperature = 0.7
    cfg.trainer.policy.model.path = worker.cfg.policy.model.path
    cfg.generator.inference_engine.tensor_parallel_size = 1
    # Without an explicit cudagraph_mode, an eager engine resolves to NONE.
    cfg.generator.inference_engine.enforce_eager = True
    monkeypatch.setattr(integration_config, "prepare_checkpoints", lambda *args: None)
    monkeypatch.setattr(integration_config, "source_config", lambda *args: (worker.source, worker.raw))
    monkeypatch.setattr(integration_config.dependencies, "check", lambda **kwargs: [])
    monkeypatch.setattr("isoexec.integrations.skyrl.trainer_profile.trainer_capture_bound", lambda cfg: 16)
    monkeypatch.setattr("isoexec.runtimes.trainer_installs.apply_trainer_env", lambda *args: {})
    monkeypatch.setattr("isoexec.runtimes.vllm.vllm_patches.apply_vllm_isoexec_env", lambda: None)
    monkeypatch.setattr("isoexec.runtimes.vllm.vllm_patches.neutralize_vllm_nccl_channel_pin", lambda: None)
    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    installed = []
    monkeypatch.setattr("isoexec.integrations.skyrl.aux_batch.install_padding_tracking",
                        lambda: installed.append("padding"))
    monkeypatch.setattr("isoexec.integrations.skyrl.aux_worker.install_policy_worker",
                        lambda: installed.append("policy_worker"))
    monkeypatch.setenv("VLLM_PLUGINS", "")
    transport = {"backend": "skyrl_ipc"}
    args = SimpleNamespace(model=worker.cfg.policy.model.path, tokenizer=None,
                           additional_config={"keep": True}, weight_transfer_config=transport,
                           worker_extension_cls="skyrl.WorkerExtension")
    original = deepcopy(worker.raw)

    integration_config.engine_args(cfg, args)

    assert args.hf_overrides == {"architectures": [registration.NATIVE_ARCH]}
    assert args.load_format == "auto" and args.dtype == "bfloat16" and args.enforce_eager
    assert args.model == args.tokenizer == worker.cfg.policy.model.path
    assert args.weight_transfer_config is transport and args.worker_extension_cls == "skyrl.WorkerExtension"
    assert args.additional_config["keep"]
    assert args.additional_config["isoexec"]["model_source"] == worker.source.to_dict()
    assert args.additional_config["isoexec"]["raw_model_config"] == worker.raw == original
    assert args.additional_config["isoexec"]["score_temperature"] == 0.7
    assert cfg.trainer._isoexec_config.cudagraph_mode == "NONE"
    assert not cfg.trainer._isoexec_config.enable_chunked_prefill
    # Native sources select both before BasePPOExp constructs its workers.
    assert installed == ["padding", "policy_worker"]
