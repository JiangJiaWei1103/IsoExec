"""Validate slime settings before Ray actors or model state are created."""

from __future__ import annotations

from argparse import Namespace


class IntegrationError(ValueError):
    pass


_PARALLELISM = {
    # Megatron trainer.
    "actor_num_nodes": 1,
    "actor_num_gpus_per_node": 1,
    "tensor_model_parallel_size": 1,
    "pipeline_model_parallel_size": 1,
    "virtual_pipeline_model_parallel_size": None,
    "context_parallel_size": 1,
    "hierarchical_context_parallel_sizes": None,
    "expert_model_parallel_size": 1,
    "expert_tensor_parallel_size": 1,
    "sequence_parallel": False,
    "allgather_cp": False,
    "num_distributed_optimizer_instances": 1,
    # SGLang engine. TP is rollout_num_gpus_per_engine / sglang_pp_size.
    "rollout_num_gpus_per_engine": 1,
    "sglang_pp_size": 1,
    "sglang_dp_size": 1,
    "sglang_ep_size": 1,
    "sglang_dcp_size": 1,
    "sglang_attn_cp_size": 1,
    "sglang_moe_dp_size": 1,
    "sglang_dwdp_size": 1,
    "sglang_enable_dp_attention": False,
    "sglang_enable_prefill_cp": False,
    "sglang_enable_layernorm_sp": False,
}

_MODEL_PROVIDER_PATH = "isoexec.integrations.slime.megatron.model_provider"
_FORWARD_KWARGS_PATH = "isoexec.integrations.slime.megatron.remove_loss_mask"
_COMPUTE_LOGPROBS_PATH = "isoexec.integrations.slime.megatron.compute_logprobs"
_ROLLOUT_DATA_POSTPROCESS_PATH = "isoexec.integrations.slime.gate.rollout_data_postprocess"
# SGLang uses spawn, so its server child must install IsoExec before importing SGLang
# server path; it does not inherit the parent process's in-memory registrations.
_SGLANG_PRE_LAUNCH_PATH = "isoexec.runtimes.sglang.attn_backend.install_attention_backend"
_SGLANG_EXTERNAL_MODEL_PACKAGE = "isoexec.runtimes.sglang"


def validate_parallelism(args: Namespace) -> Namespace:
    """Validate that input parallelism is supported by the slime integration."""
    for field, expected in _PARALLELISM.items():
        actual = getattr(args, field)
        if actual != expected or type(actual) is not type(expected):
            raise IntegrationError(f"{field}={actual!r}: slime IsoExec requires {expected!r}")
    return args


def _merge_env(env_vars: dict[str, str], required: dict[str, str], env_type: str) -> dict[str, str]:
    for field, value in required.items():
        if field in env_vars and env_vars[field] != value:
            raise IntegrationError(f"{env_type}.{field}={env_vars[field]!r}: slime IsoExec requires {value!r}")
    return env_vars | required


def prepare_args(args: Namespace) -> Namespace:
    """Configure supported slime arguments before Ray actors are created."""
    validate_parallelism(args)
    if args.custom_model_provider_path not in (None, _MODEL_PROVIDER_PATH):
        raise IntegrationError(
            f"custom_model_provider_path={args.custom_model_provider_path!r}: "
            f"slime IsoExec requires {_MODEL_PROVIDER_PATH!r}"
        )
    if args.custom_megatron_forward_kwargs_path not in (None, _FORWARD_KWARGS_PATH):
        raise IntegrationError(
            f"custom_megatron_forward_kwargs_path={args.custom_megatron_forward_kwargs_path!r}: "
            f"slime IsoExec requires {_FORWARD_KWARGS_PATH!r}"
        )
    if args.custom_megatron_compute_logprobs_path not in (None, _COMPUTE_LOGPROBS_PATH):
        raise IntegrationError(
            f"custom_megatron_compute_logprobs_path={args.custom_megatron_compute_logprobs_path!r}: "
            f"slime IsoExec requires {_COMPUTE_LOGPROBS_PATH!r}"
        )
    if args.rollout_data_postprocess_path not in (None, _ROLLOUT_DATA_POSTPROCESS_PATH):
        raise IntegrationError(
            f"rollout_data_postprocess_path={args.rollout_data_postprocess_path!r}: "
            f"slime IsoExec requires {_ROLLOUT_DATA_POSTPROCESS_PATH!r}"
        )
    if args.custom_sglang_server_pre_launch_path not in (None, _SGLANG_PRE_LAUNCH_PATH):
        raise IntegrationError(
            f"custom_sglang_server_pre_launch_path={args.custom_sglang_server_pre_launch_path!r}: "
            f"slime IsoExec requires {_SGLANG_PRE_LAUNCH_PATH!r}"
        )

    import dataclasses

    from sglang.srt.server_args import ServerArgs

    from isoexec import api
    from isoexec.runtimes.environment import resolved_environment

    env = resolved_environment(args.hf_checkpoint)
    train_env_vars = _merge_env(args.train_env_vars, env, "train_env_vars")
    rollout_env_vars = _merge_env(
        args.rollout_env_vars,
        env | {"SGLANG_EXTERNAL_MODEL_PACKAGE": _SGLANG_EXTERNAL_MODEL_PACKAGE},
        "rollout_env_vars",
    )
    sgl_kwargs = {}
    for f in dataclasses.fields(ServerArgs):
        sgl_field_name = f"sglang_{f.name}"
        if hasattr(args, sgl_field_name):
            sgl_kwargs[f.name] = getattr(args, sgl_field_name)
    # Slime parses these disable flags as explicit False, so api.register's setdefault cannot enable them.
    # Force both True because graph replay and overlap scheduling are outside the bitwise-tested path.
    sgl_kwargs["disable_cuda_graph"] = True
    sgl_kwargs["disable_overlap_schedule"] = True
    sglang_args = api.register("sglang", model=args.hf_checkpoint, engine_kwargs=sgl_kwargs)

    args.custom_model_provider_path = _MODEL_PROVIDER_PATH
    args.custom_megatron_forward_kwargs_path = _FORWARD_KWARGS_PATH
    args.custom_megatron_compute_logprobs_path = _COMPUTE_LOGPROBS_PATH
    args.rollout_data_postprocess_path = _ROLLOUT_DATA_POSTPROCESS_PATH
    args.custom_sglang_server_pre_launch_path = _SGLANG_PRE_LAUNCH_PATH
    args.force_recompute_log_probs = True
    args.enable_gloo_process_groups = True
    args.train_env_vars = train_env_vars
    args.rollout_env_vars = rollout_env_vars
    for field, value in sglang_args.items():
        setattr(args, f"sglang_{field}", value)
    return args


__all__ = ["IntegrationError", "prepare_args", "validate_parallelism"]
