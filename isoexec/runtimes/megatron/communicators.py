"""Initialize MCore's original groups with IsoExec's transport channel defaults."""

import os
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
from isoexec.checks import Refusal
from isoexec.ops.collectives.nccl_channels import channel_plan, write_channel_yaml
from isoexec.ops.collectives.nccl_identity import declare_per_communicator


def prepare_environment():
    """Remove inherited process-wide pins before any framework group is created."""
    for name in ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
        os.environ.pop(name, None)


def initialize_model_parallel(**kwargs):
    from megatron.core import parallel_state as mpu

    if kwargs.get("nccl_communicator_config_path") is not None:
        raise Refusal("nccl_communicator_config_path: IsoExec owns the per-communicator transport policy")
    tp = kwargs.get("tensor_model_parallel_size", 1)
    ep = kwargs.get("expert_model_parallel_size", 1)
    pp = kwargs.get("pipeline_model_parallel_size", 1)
    cp = kwargs.get("context_parallel_size", 1)
    world = dist.get_world_size()
    if world % (tp * pp * cp):
        raise Refusal("topology: world_size must be divisible by tp * pp * cp")
    prepare_environment()
    plan = channel_plan(tp=tp, ep=ep, pp=pp, dp=world // (tp * pp * cp))
    declare_per_communicator(plan)
    path = Path(tempfile.gettempdir()) / f"isoexec-nccl-{os.getpid()}.yaml"
    kwargs["nccl_communicator_config_path"] = write_channel_yaml(plan, path) if plan else None
    try:
        mpu.initialize_model_parallel(**kwargs)
    finally:
        if plan:
            path.unlink(missing_ok=True)
    getters = {
        "tp": mpu.get_tensor_model_parallel_group,
        "ep": mpu.get_expert_model_parallel_group,
        "ep_tp": mpu.get_expert_tensor_parallel_group,
    }
    for name, expected in plan.items():
        group = getters[name]()
        config = group._get_backend(torch.device("cuda")).options.config
        actual = {"min_ctas": int(config.min_ctas), "max_ctas": int(config.max_ctas)}
        if actual != expected:
            raise Refusal(f"nccl.{name}: retained communicator options {actual} differ from requested {expected}")
    return plan
