"""Register the auxiliary batch scope before Ray captures policy actor methods."""

from typing import Any

from .aux_batch import worker_microbatches


def policy_worker_class(native_base: type[Any]) -> type[Any]:
    """Preserve the native training body, including its batching and reductions."""
    class IsoExecPolicyWorker(native_base):
        def forward_backward(self, *args: Any, **kwargs: Any) -> Any:
            with worker_microbatches(self):
                return super().forward_backward(*args, **kwargs)

    return IsoExecPolicyWorker


def install_policy_worker() -> None:
    """Select the actor before BasePPOExp imports PolicyWorker for construction."""
    import ray
    from skyrl.backends.skyrl_train.workers.megatron import megatron_worker

    if getattr(megatron_worker.PolicyWorker, "_isoexec_aux_batch_actor", False):
        return
    actor = ray.remote(num_gpus=1)(policy_worker_class(megatron_worker.MegatronPolicyWorkerBase))
    setattr(actor, "_isoexec_aux_batch_actor", True)
    megatron_worker.PolicyWorker = actor
