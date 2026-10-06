import sys
from dataclasses import make_dataclass
from types import ModuleType, SimpleNamespace

import pytest

from isoexec.integrations.slime.config import IntegrationError, prepare_args, validate_parallelism


def _supported_args():
    return SimpleNamespace(
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        context_parallel_size=1,
        hierarchical_context_parallel_sizes=None,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        allgather_cp=False,
        num_distributed_optimizer_instances=1,
        rollout_num_gpus_per_engine=1,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        sglang_dcp_size=1,
        sglang_attn_cp_size=1,
        sglang_moe_dp_size=1,
        sglang_dwdp_size=1,
        sglang_enable_dp_attention=False,
        sglang_enable_prefill_cp=False,
        sglang_enable_layernorm_sp=False,
        hf_checkpoint="/models/Qwen3.5-0.8B-no-mtp",
        custom_model_provider_path=None,
        custom_megatron_forward_kwargs_path=None,
        custom_megatron_compute_logprobs_path=None,
        rollout_data_postprocess_path=None,
        custom_sglang_server_pre_launch_path=None,
        force_recompute_log_probs=False,
        enable_gloo_process_groups=True,
        train_env_vars={"USER_TRAIN_ENV": "train"},
        rollout_env_vars={"USER_ROLLOUT_ENV": "rollout"},
        sglang_max_running_requests=4,
        sglang_mem_fraction_static=0.2,
        sglang_disable_cuda_graph=False,
        sglang_disable_overlap_schedule=False,
    )


def test_parallelism_accepts_the_qualified_trainer_and_engine_tuple():
    args = _supported_args()

    assert validate_parallelism(args) is args


@pytest.mark.parametrize(
    ("field", "unsupported"),
    [
        ("actor_num_nodes", 2),
        ("actor_num_gpus_per_node", 2),
        ("tensor_model_parallel_size", 2),
        ("pipeline_model_parallel_size", 2),
        ("virtual_pipeline_model_parallel_size", 2),
        ("context_parallel_size", 2),
        ("hierarchical_context_parallel_sizes", [1]),
        ("expert_model_parallel_size", 2),
        ("expert_tensor_parallel_size", 2),
        ("sequence_parallel", True),
        ("allgather_cp", True),
        ("num_distributed_optimizer_instances", 2),
        ("rollout_num_gpus_per_engine", 2),
        ("sglang_pp_size", 2),
        ("sglang_dp_size", 2),
        ("sglang_ep_size", 2),
        ("sglang_dcp_size", 2),
        ("sglang_attn_cp_size", 2),
        ("sglang_moe_dp_size", 2),
        ("sglang_dwdp_size", 2),
        ("sglang_enable_dp_attention", True),
        ("sglang_enable_prefill_cp", True),
        ("sglang_enable_layernorm_sp", True),
    ],
)
def test_parallelism_rejects_every_other_trainer_or_engine_tuple(field, unsupported):
    args = _supported_args()
    setattr(args, field, unsupported)

    with pytest.raises(IntegrationError, match=field):
        validate_parallelism(args)


def test_prepare_args_configures_provider_and_preserves_user_environment(monkeypatch):
    from isoexec import api

    register_calls = []

    def register(host, **kwargs):
        register_calls.append((host, kwargs))
        return kwargs["engine_kwargs"] | {
            "attention_backend": "isoexec_attention",
            "custom_weight_loader": ["isoexec_loader"],
        }

    monkeypatch.setattr(api, "register", register)
    server_args_module = ModuleType("sglang.srt.server_args")
    server_args_module.ServerArgs = make_dataclass(
        "ServerArgs",
        [
            ("max_running_requests", int),
            ("mem_fraction_static", float),
            ("disable_cuda_graph", bool),
            ("disable_overlap_schedule", bool),
        ],
    )
    monkeypatch.setitem(sys.modules, "sglang", ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args_module)
    monkeypatch.setattr(
        "isoexec.runtimes.environment.resolved_environment",
        lambda model_path: {"ISOEXEC_MODEL_PATH": model_path, "ISOEXEC": "1"},
    )
    args = _supported_args()

    assert prepare_args(args) is args
    assert register_calls == [
        (
            "sglang",
            {
                "model": args.hf_checkpoint,
                "engine_kwargs": {
                    "max_running_requests": 4,
                    "mem_fraction_static": 0.2,
                    "disable_cuda_graph": True,
                    "disable_overlap_schedule": True,
                },
            },
        )
    ]
    assert args.custom_model_provider_path == "isoexec.integrations.slime.megatron.model_provider"
    assert args.custom_megatron_forward_kwargs_path == "isoexec.integrations.slime.megatron.remove_loss_mask"
    assert args.custom_megatron_compute_logprobs_path == "isoexec.integrations.slime.megatron.compute_logprobs"
    assert args.rollout_data_postprocess_path == "isoexec.integrations.slime.gate.rollout_data_postprocess"
    assert args.custom_sglang_server_pre_launch_path == "isoexec.runtimes.sglang.attn_backend.install_attention_backend"
    assert args.force_recompute_log_probs is True
    assert args.enable_gloo_process_groups is True
    assert args.train_env_vars == {
        "USER_TRAIN_ENV": "train",
        "ISOEXEC_MODEL_PATH": args.hf_checkpoint,
        "ISOEXEC": "1",
    }
    assert args.rollout_env_vars == {
        "USER_ROLLOUT_ENV": "rollout",
        "ISOEXEC_MODEL_PATH": args.hf_checkpoint,
        "ISOEXEC": "1",
        "SGLANG_EXTERNAL_MODEL_PACKAGE": "isoexec.runtimes.sglang",
    }
    assert args.sglang_attention_backend == "isoexec_attention"
    assert args.sglang_custom_weight_loader == ["isoexec_loader"]
    assert args.sglang_disable_cuda_graph is True
    assert args.sglang_disable_overlap_schedule is True
