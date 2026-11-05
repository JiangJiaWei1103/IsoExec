"""slime Megatron model, optimizer, and scheduler initialization through IsoExec."""

from __future__ import annotations

import dataclasses
from argparse import Namespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.optimizer.optimizer import MegatronOptimizer
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    from isoexec.runtimes.megatron.host import IsoExecModel


def remove_loss_mask(forward_kwargs: dict[str, object]) -> dict[str, object]:
    """Remove slime's framework-owned loss mask before the model forward."""
    return {field: value for field, value in forward_kwargs.items() if field != "loss_mask"}


def compute_logprobs(
    model: DDP,
    logits_fp32: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    log_prob_keep_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute selected-token scores with the same vocabulary reduction as the engine."""
    if log_prob_keep_mask is not None:
        raise ValueError("slime IsoExec does not support rollout top-p replay")

    from isoexec.runtimes.megatron.host import IsoExecModel

    isoexec_model = model.module
    if not isinstance(isoexec_model, IsoExecModel):
        raise TypeError(f"slime IsoExec scorer received {type(isoexec_model).__name__}, not IsoExecModel")
    # Conservative exactness choice: native slime and the engine reduce the vocabulary in different
    # orders; mathematically equivalent FP32 sums are not guaranteed to have identical bits.
    return isoexec_model.compute_logprobs(logits_fp32, targets, temperature).reshape(-1, 1)


def model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage: int | None = None,
) -> IsoExecModel:
    """Build and load the model from slime's initialized Megatron process groups.

    The same groups define ``Placement`` here and Megatron DDP/optimizer communication later.
    """
    import torch
    from megatron.core import parallel_state as mpu
    from megatron.training.global_vars import get_args

    from isoexec import api
    from isoexec.models.v1.registry import component_model_for
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.host import mpu_process_groups
    from isoexec.runtimes.trainer_installs import install_trainer_kernels, pik_leaves
    from isoexec.schema import Axis, Placement

    def axis(size_fn, rank_fn, group_fn) -> Axis:
        world_size = int(size_fn())
        return Axis(world_size, int(rank_fn()), group_fn() if world_size > 1 else None)

    args = get_args()
    model_path = args.hf_checkpoint
    install_trainer_kernels(model_path)
    tp = axis(
        mpu.get_tensor_model_parallel_world_size,
        mpu.get_tensor_model_parallel_rank,
        mpu.get_tensor_model_parallel_group,
    )
    ep = axis(
        mpu.get_expert_model_parallel_world_size,
        mpu.get_expert_model_parallel_rank,
        mpu.get_expert_model_parallel_group,
    )
    # Placement represents DP and CP separately; folding CP into DP would count CP replicas twice.
    dp = axis(
        lambda: mpu.get_data_parallel_world_size(with_context_parallel=False),
        lambda: mpu.get_data_parallel_rank(with_context_parallel=False),
        lambda: mpu.get_data_parallel_group(with_context_parallel=False),
    )
    pp = axis(
        mpu.get_pipeline_model_parallel_world_size,
        mpu.get_pipeline_model_parallel_rank,
        mpu.get_pipeline_model_parallel_group,
    )
    cp = axis(
        mpu.get_context_parallel_world_size,
        mpu.get_context_parallel_rank,
        mpu.get_context_parallel_group,
    )
    one = Axis(1, 0, None)
    process_groups = mpu_process_groups()
    placement = Placement(
        tp=tp,
        ep=ep,
        etp=tp if ep.size == 1 else one,
        dp=dp,
        pp=pp,
        cp=cp,
        side="trainer",
        leaves=pik_leaves(),
        leaf_dtype="bf16",
        host_groups=process_groups,
        sp=bool(args.sequence_parallel),
    )
    topology = HostTopology.from_placement(
        placement,
        expt_dp_rank=(int(mpu.get_expert_data_parallel_rank()) if ep.size > 1 else dp.rank),
    )
    return api.build(
        model_path,
        host="megatron",
        placement=placement,
        precision="bf16",
        checkpoint=model_path,
        device=torch.cuda.current_device(),
        topo=topology,
        pre_process=pre_process,
        post_process=post_process,
        micro_batch_size=args.micro_batch_size,
        pg_collection=process_groups,
        vp_stage=vp_stage,
        component_model=component_model_for(model_path),
    )


def initialize_model_and_optimizer(
    args: Namespace, role: str = "actor"
) -> tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler, int]:
    """Build slime's model chunks, optimizer, and scheduler without native setup.

    The provider has loaded the HF checkpoint; native setup would build DDP without
    ``wrap_ddp_and_optimizer`` and load the checkpoint again. Checkpoint resume is
    unsupported, so iteration starts at zero.
    """
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig

    from isoexec.runtimes.megatron.host import IsoExecModel, default_ddp_config, wrap_ddp_and_optimizer
    from slime.backends.megatron_utils.model import get_optimizer_param_scheduler
    from slime.backends.megatron_utils.model_provider import get_model_provider_func
    from slime.utils.memory_utils import clear_memory

    provider = get_model_provider_func(args, role)
    model_chunk = provider(pre_process=True, post_process=True, vp_stage=None)
    if not isinstance(model_chunk, IsoExecModel):
        raise TypeError(f"slime IsoExec model provider returned {type(model_chunk).__name__}, not IsoExecModel")
    loaded_tensor_count = model_chunk.load_report["loaded"]
    if loaded_tensor_count <= 0:
        raise RuntimeError(f"IsoExec loaded {loaded_tensor_count} checkpoint tensors")

    # Optimizer
    opt_kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args, f.name):
            opt_kwargs[f.name] = getattr(args, f.name)
    opt_config = OptimizerConfig(**opt_kwargs)
    opt_config.timers = None

    # DDP
    ddp_kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            ddp_kwargs[f.name] = getattr(args, f.name)
    ddp_kwargs.update(
        grad_reduce_in_fp32=args.accumulate_allreduce_grads_in_fp32,
        check_for_nan_in_grad=args.check_for_nan_in_loss_and_grad,
        check_for_large_grads=args.check_for_large_grads,
    )
    ddp_config = default_ddp_config(ep_size=model_chunk.topo.ep_size, **ddp_kwargs)

    ddp_model, optimizer = wrap_ddp_and_optimizer(
        model_chunk,
        ddp_config=ddp_config,
        optimizer_config=opt_config,
        pg_collection=model_chunk.pg_collection,
        # Slime metrics use the Gloo groups already held by parallel_state. ProcessGroupCollection
        # does not carry them, so Megatron's optimizer must not request them from this collection.
        use_gloo_process_groups=False,
    )
    opt_param_scheduler = get_optimizer_param_scheduler(args, optimizer)

    # `model` is slime's list of DDP-wrapped Megatron model chunks.
    model = [ddp_model]
    model[0].role = role
    clear_memory()
    iteration = 0
    return model, optimizer, opt_param_scheduler, iteration


__all__ = ["compute_logprobs", "initialize_model_and_optimizer", "model_provider", "remove_loss_mask"]
