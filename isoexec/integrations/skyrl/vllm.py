"""Applied-byte verification through SkyRL's native vLLM transport."""

from skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap import NewInferenceWorkerWrap
from .receiver import AppliedWeightReceiver


class WorkerExtension(AppliedWeightReceiver, NewInferenceWorkerWrap):
    """Keep the framework transport and replace only its reload lifecycle."""

    def update_weights_nccl(self, update_info):
        """Use the callback transport API of IsoExec's certified vLLM wheel."""
        import torch
        from isoexec.checks import Refusal
        from vllm.config import set_current_vllm_config

        if not self._skyrl_weight_update_active:
            raise Refusal("weight_sync: update must start before NCCL payload")
        if self.weight_transfer_engine is None:
            raise Refusal("weight_sync: vLLM weight_transfer_config is required")
        update = self.weight_transfer_engine.parse_update_info(update_info)
        with torch.no_grad(), set_current_vllm_config(self.vllm_config), torch.device(self.device):
            self.weight_transfer_engine.receive_weights(update, load_weights=self._skyrl_load_kernel_weights)
        torch.accelerator.synchronize()


def init_weight_transfer(init_info):
    """Open the native pinned vLLM sender with its per-communicator channel policy."""
    from isoexec.runtimes.vllm.nccl_channels import install_pynccl_channel_policy
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

    install_pynccl_channel_policy()
    return NCCLWeightTransferEngine.trainer_init(init_info)
