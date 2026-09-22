"""Applied-byte verification through SkyRL's native vLLM transport."""

from skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap import NewInferenceWorkerWrap
from .receiver import AppliedWeightReceiver


class WorkerExtension(AppliedWeightReceiver, NewInferenceWorkerWrap):
    """Keep the framework transport and replace only its reload lifecycle."""


def init_weight_transfer(init_info):
    """Open the native pinned vLLM sender with its per-communicator channel policy."""
    from isoexec.runtimes.vllm.nccl_channels import install_pynccl_channel_policy
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

    install_pynccl_channel_policy()
    return NCCLWeightTransferEngine.trainer_init(init_info)
