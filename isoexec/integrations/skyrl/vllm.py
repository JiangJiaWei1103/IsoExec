"""Applied-byte verification through SkyRL's native vLLM transport."""

from skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap import NewInferenceWorkerWrap
from .receiver import AppliedWeightReceiver, v2_rpc_reply


class WorkerExtension(AppliedWeightReceiver, NewInferenceWorkerWrap):
    """Keep the framework transport and replace only its reload lifecycle."""

    update_weights_ipc = v2_rpc_reply(NewInferenceWorkerWrap.update_weights_ipc)
    update_weights_nccl = v2_rpc_reply(NewInferenceWorkerWrap.update_weights_nccl)


def init_weight_transfer(init_info):
    """Open the native pinned vLLM sender with its per-communicator channel policy."""
    from isoexec.runtimes.vllm.nccl_channels import install_pynccl_channel_policy
    from vllm.distributed.weight_transfer.nccl_common import trainer_init

    install_pynccl_channel_policy()
    return trainer_init(init_info)
