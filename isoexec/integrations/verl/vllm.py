"""The standard verl IPC transport, with full-layout applied-weight verification."""
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from .config import IntegrationError
from .weights import AppliedReceiver


class VerifiedWeightWorker(vLLMColocateWorkerExtension):
    def monkey_patch_model(self, vocab_size: int, banned_token_ids: list[int] | None = None):
        # Canonical verified loading replaces the native HF/MoE loader patch.
        # Illegal-token restrictions retain native sampling behavior, while A25
        # returns raw policy scores before those restrictions, as for top-k.
        from isoexec.runtimes.host_protocol import logical_model
        from isoexec.runtimes.vllm.sampling_mask import install_native_token_mask
        model = self.model_runner.model
        install_native_token_mask(model, self.model_runner.sampler,
                                  model_vocab=logical_model(model).cfg.vocab, vocab_size=vocab_size,
                                  banned_token_ids=banned_token_ids, device=self.device)

    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver
        if peft_config is not None:
            raise IntegrationError("peft_config: IsoExec does not support LoRA weight updates")
        self._isoexec_verified_update = None
        applied = AppliedReceiver(self.model_runner.model)
        receiver = BucketedWeightReceiver(zmq_handle=self._get_zmq_handle(), device=self.device, use_shm=use_shm)
        receiver.receive_weights(on_bucket_received=lambda weights, is_last: applied.apply(weights, is_last=is_last))
        self._isoexec_verified_update = applied.update
        return self.model_runner.model._isoexec_applied_weights

    def isoexec_verify_after_wake(self):
        if not hasattr(self, "_isoexec_verified_update") or self._isoexec_verified_update is None:
            raise IntegrationError("weight_sync: generation requires an applied update before wake")
        return self._isoexec_verified_update.verify_after_wake()
