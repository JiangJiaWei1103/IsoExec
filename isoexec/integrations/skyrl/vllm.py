"""Applied-byte verification through SkyRL's native vLLM transport."""

from skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap import NewInferenceWorkerWrap
from .receiver import AppliedWeightReceiver


class WorkerExtension(AppliedWeightReceiver, NewInferenceWorkerWrap):
    """Keep the framework transport and replace only its reload lifecycle.

    The NCCL broadcast receive is SkyRL's own ``NewInferenceWorkerWrap.update_weights_nccl``: it hands
    every received tensor to the host loader this class provides (``_skyrl_load_kernel_weights``, the
    applied-byte receiver) and already follows the vLLM release it runs on. An override stood here that
    called ``receive_weights(update, load_weights=...)`` -- a callback parameter vLLM dropped in 0.26 --
    so the first non-colocated run that got as far as the payload (I04-a07, vLLM 0.28) died with a
    ``TypeError`` on every engine worker. One transport, owned by the framework that pins the wheel.
    """


def init_weight_transfer(init_info):
    """Open the native pinned vLLM sender with its per-communicator channel policy."""
    from isoexec.runtimes.vllm.nccl_channels import install_pynccl_channel_policy
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

    install_pynccl_channel_policy()
    return NCCLWeightTransferEngine.trainer_init(init_info)
