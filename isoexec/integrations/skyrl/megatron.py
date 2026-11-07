"""SkyRL Megatron lifecycle around IsoExec's host-owned model and optimizer."""

import math
from typing import Any, List, cast
import torch
import torch.nn as nn
import megatron.core.parallel_state as mpu
from skyrl.train.config import get_config_as_dict

from isoexec.integrations.skyrl import model_folder


def channel_config(mc):
    """Configure the framework's original groups before MCore creates them."""
    import os
    import tempfile
    from isoexec.ops.collectives.nccl_channels import channel_plan, write_channel_yaml
    from isoexec.ops.collectives.nccl_identity import declare_per_communicator

    for name in ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
        os.environ.pop(name, None)
    world = torch.distributed.get_world_size()
    tp, pp, cp = mc.tensor_model_parallel_size, mc.pipeline_model_parallel_size, mc.context_parallel_size
    plan = channel_plan(tp, mc.expert_model_parallel_size, pp, world // (tp * pp * cp))
    declare_per_communicator(plan)
    if not plan:
        return None
    return write_channel_yaml(plan, os.path.join(tempfile.gettempdir(), f"isoexec-nccl-{os.getpid()}.yaml"))


def validate_mesh(worker, mc, lora_config):
    if lora_config is not None:
        raise ValueError("enable_isoexec does not support trainer.policy.model.lora")
    # Qualify CP degree and model rows separately; only the supported two-rank layout is admitted.
    cp = mc.context_parallel_size
    if cp not in (1, 2):
        raise ValueError(f"enable_isoexec admits context_parallel_size 1 or 2, got {cp!r}")
    if cp == 2 and mc.expert_model_parallel_size != 1:
        raise ValueError(
            "enable_isoexec: context_parallel_size=2 with expert_model_parallel_size="
            f"{mc.expert_model_parallel_size} is unqualified (expert dispatch under a CP-cut token set)"
        )
    # Weight synchronization and HF export gather the stages into a complete model stream.
    ep, tp = mc.expert_model_parallel_size, mc.tensor_model_parallel_size
    etp = mc.expert_tensor_parallel_size
    # Global tensor ownership distinguishes dense ETP=1 from the EP=1 expert
    # layout. Check that model-dependent coupling before materialization below.
    allowed = (1, tp) if ep == 1 else (1,)
    if etp is not None and etp not in allowed:
        raise ValueError(f"expert_tensor_parallel_size={etp} must be one of {allowed} "
                         f"for expert_model_parallel_size={ep}")
    if ep > 1:
        # Validate expert-data-parallel replication against the qualified degrees.
        from isoexec.runtimes.parallel import (
            expert_data_parallel_degree,
            expert_data_parallel_refusal,
            topology_qualifying_declared,
        )

        dp = mpu.get_data_parallel_world_size(with_context_parallel=False)
        expert_dp = expert_data_parallel_degree(tp, dp, ep)
        if expert_dp > 1:
            refusal = expert_data_parallel_refusal(
                expert_dp,
                int(mpu.get_expert_data_parallel_world_size()),
            torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_expert_model_parallel_group())),
            torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_tensor_model_parallel_group())),
                qualifying=topology_qualifying_declared(),
            )
            if refusal:
                raise ValueError(refusal)
            print(
                f"[ISOEXEC-TOPOLOGY] QUALIFYING expert data parallelism: tp={tp} dp={dp} ep={ep} expert_dp={expert_dp} "
                f"ep_group={sorted(torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_expert_model_parallel_group())))} "
                f"expert_dp_rank={int(mpu.get_expert_data_parallel_rank())}",
                flush=True,
            )


def validate_model_options(mc):
    from skyrl.train.config.config import DEFAULT_TRANSFORMER_CONFIG_KWARGS

    for name in ("fp8", "fp8_recipe", "fp8_param", "fp8_amax_compute_algo"):
        if getattr(mc, name) is not None:
            raise ValueError(f"enable_isoexec does not support megatron_config.{name}")
    if mc.model_config_kwargs:
        raise ValueError("enable_isoexec does not support megatron_config.model_config_kwargs")
    if mc.mtp_num_layers not in (None, 0):
        raise ValueError("enable_isoexec does not support megatron_config.mtp_num_layers")
    if mc.moe_router_load_balancing_type not in ("none", "aux_loss"):
        raise ValueError("IsoExec Megatron auxiliary loss supports only 'none' or 'aux_loss'")
    coefficient = mc.moe_aux_loss_coeff
    if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
            or not math.isfinite(coefficient) or coefficient < 0):
        raise ValueError("moe_aux_loss_coeff must be a finite nonnegative number")
    if (
        mc.moe_router_dtype != "fp32"
        or mc.moe_router_score_function not in (None, "softmax")
        or mc.moe_router_enable_expert_bias
    ):
        raise ValueError("enable_isoexec requires checkpoint router semantics and moe_router_dtype='fp32'")
    # wrap_ddp_and_optimizer installs dtype-grouped gradient statistics for precision-aware Adam.
    for name, value in mc.transformer_config_kwargs.items():
        if name == "recompute_num_layers":
            if not isinstance(value, int) or value < 1:
                raise ValueError("megatron_config.transformer_config_kwargs.recompute_num_layers must be positive")
        elif name == "sequence_parallel":
            # IsoExec owns SP over the TP group; native stages read this flag.
            if not isinstance(value, bool):
                raise ValueError("megatron_config.transformer_config_kwargs.sequence_parallel must be a bool")
            if value and mc.tensor_model_parallel_size < 2:
                raise ValueError("sequence_parallel=true needs tensor_model_parallel_size >= 2 (SP shards over the TP group)")
        elif name == "deterministic_mode":
            if type(value) is not bool:
                raise ValueError("megatron_config.transformer_config_kwargs.deterministic_mode must be a bool")
        elif name not in DEFAULT_TRANSFORMER_CONFIG_KWARGS or value != DEFAULT_TRANSFORMER_CONFIG_KWARGS[name]:
            raise ValueError(
                f"enable_isoexec does not support megatron_config.transformer_config_kwargs.{name}={value!r}"
            )


def _install_trainer_kernels(model_path: str, *, source: Any, raw_config: dict[str, Any],
                             deterministic_attention_backward: bool) -> dict[str, Any]:
    # ``source``/``raw_config`` are ``model_folder.source_config(...)``: the engine builds its model
    # from the same pair, so both sides derive the same GEMM census and kernel decisions.
    from isoexec.runtimes.trainer_installs import install_trainer_kernels

    installs = install_trainer_kernels(
        model_path,
        source=source,
        raw_config=raw_config,
        deterministic_attention_backward=deterministic_attention_backward,
    )
    from isoexec.ops.collectives.pik_tp_invariant import select_trainer_transport

    installs["pik_transport_intent"] = select_trainer_transport("TRAINER")
    return installs


def build_module(self, *, wrap_with_ddp: bool, ddp_config, lora_config, bf16: bool) -> List[nn.Module]:
    section = getattr(self.cfg, self._isoexec_section_name)
    selected = model_folder.source_config(self.isoexec_model, self.cfg, section.model.path)
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import init_megatron_optim_config

    mc = section.megatron_config
    validate_mesh(self, mc, lora_config)
    validate_model_options(mc)
    if not bf16:
        raise ValueError("Native SkyRL model construction requires trainer.bf16=True")
    recompute = bool(self.cfg.gradient_checkpointing)
    deterministic = mc.transformer_config_kwargs.get("deterministic_mode", False)
    _install_trainer_kernels(section.model.path, source=selected[0], raw_config=selected[1],
                             deterministic_attention_backward=deterministic)
    model = build_model(
        *selected, checkpoint_path=section.model.path, training=wrap_with_ddp,
        max_tokens=self.cfg._isoexec_config.trainer_capture_max_tokens,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        transformer_config_kwargs={
            "tensor_model_parallel_size": mc.tensor_model_parallel_size,
            "pipeline_model_parallel_size": mc.pipeline_model_parallel_size,
            "context_parallel_size": mc.context_parallel_size,
            "expert_model_parallel_size": mc.expert_model_parallel_size,
            "expert_tensor_parallel_size": mc.expert_tensor_parallel_size,
            "sequence_parallel": mc.transformer_config_kwargs.get("sequence_parallel", False),
            "deterministic_mode": deterministic,
            "recompute_granularity": "full" if recompute else None,
            "recompute_method": "uniform" if recompute else None,
            "recompute_num_layers": mc.transformer_config_kwargs.get("recompute_num_layers", 1) if recompute else None,
        },
    )
    self._isoexec_optimizer = None
    if not wrap_with_ddp:
        return [model]
    ddp_options = {"use_distributed_optimizer": True}
    if ddp_config is not None:
        ddp_options.update(get_config_as_dict(ddp_config))
    optim_config = init_megatron_optim_config(section.optimizer_config, mc.optimizer_config_kwargs)
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(**ddp_options), optimizer_config=optim_config,
    )
    self._isoexec_optimizer = optimizer
    return [ddp]


def init_model(worker, model_path, num_training_steps, *, section="policy"):
    from transformers import AutoConfig
    from skyrl.utils.tok import get_tokenizer
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import get_megatron_optimizer_param_scheduler
    from isoexec.integrations.skyrl.aux_loss import build_wrapper
    from skyrl.backends.skyrl_train.utils.profiler import build_profiler_from_policy_cfg

    worker._isoexec_section_name = section
    model_section = worker.cfg.policy if section == "policy" else worker.cfg.ref
    config_path = model_folder.configuration_path(model_path)
    worker.strategy.hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
    worker.tokenizer = get_tokenizer(config_path, trust_remote_code=True)
    worker.megatron_config = model_section.megatron_config
    worker.bridge = None
    worker.provider = None
    worker.is_vlm = False
    worker.enable_router_replay = False
    worker.enable_sample_support_replay = worker.cfg.algorithm.enable_sample_support_replay
    worker._logical_model_path = model_path
    worker._deferred_fp8_param_weight_load = False
    worker._fp8_param_unquantized_state_dict = None
    training = section == "policy" and not model_section.inference_only_init
    worker.actor_module = build_module(
        worker,
        wrap_with_ddp=training,
        ddp_config=model_section.megatron_config.ddp_config if training else None,
        lora_config=None,
        bf16=worker.cfg.bf16,
    )
    worker.optimizer = worker._isoexec_optimizer
    worker.scheduler = None
    if training:
        worker.scheduler = get_megatron_optimizer_param_scheduler(
            optimizer=worker.optimizer,
            config=model_section.optimizer_config,
            num_training_steps=num_training_steps,
        )
    worker.model = build_wrapper(
        megatron_config=model_section.megatron_config,
        training=training,
        config=worker.cfg,
        enable_isoexec=worker.enable_isoexec,
        actor_module=worker.actor_module,
        actor_optimizer=worker.optimizer,
        policy_loss_fn=worker.policy_loss_fn if section == "policy" else None,
        is_vlm=False,
    )
    worker.profiler = build_profiler_from_policy_cfg(worker.cfg)
    worker.empty_cuda_cache = model_section.megatron_config.empty_cuda_cache
    worker._set_expandable_segments(True)
    # Colocated engines reclaim the GPU after each offload; return the driver's local memory too.
    from isoexec.runtimes.megatron.residency import install as install_residency

    install_residency(worker)
    if section == "policy" and training:
        from isoexec.integrations.skyrl.online_prescore import install_worker
        from isoexec.integrations.skyrl.aux_batch import install_worker as install_aux_batches

        install_worker(worker)
        install_aux_batches(worker)


def finish_optimizer_step(worker):
    from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step

    return finish_native_optimizer_step(worker.actor_module)


def optimizer_step(worker):
    """Run the native optimizer step, then finish its parameter gathers."""
    result = worker.strategy.optimizer_step(worker.optimizer, worker.model, worker.scheduler, name="actor")
    finish_optimizer_step(worker)
    return result


@torch.no_grad()
def load_optimizer_state(optimizer, state):
    """Restore MCore master views outside autograd, as a state mutation."""
    optimizer.load_state_dict(state)
