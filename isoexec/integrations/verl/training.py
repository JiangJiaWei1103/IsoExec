"""The mandatory on-policy check runs before PPO changes the policy weights."""
import torch
from .config import IntegrationError


def worker_environment(config):
    from isoexec.runtimes.environment import resolved_environment

    env = resolved_environment(config.actor_rollout_ref.model.path)
    if config.actor_rollout_ref.actor.strategy == "megatron":
        # PIK's symmetric-memory rendezvous needs a shared CUDA device namespace.
        # Verl's Worker selects each process's Ray-assigned physical device when
        # this flag is set; Ray still reserves and schedules the GPU resources.
        env["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
    return env


def prepare(config):
    if config.actor_rollout_ref.rollout.name not in ("vllm", "sglang"):
        raise IntegrationError("rollout.name: IsoExec supports vllm and sglang")
    correction = config.algorithm.get("rollout_correction")
    if correction is not None and correction.get("bypass_mode", False):
        raise IntegrationError("algorithm.rollout_correction.bypass_mode: IsoExec must recompute and verify rollout scores")
    from omegaconf import open_dict
    with open_dict(config.actor_rollout_ref.model):
        config.actor_rollout_ref.model.isoexec_score_temperature = float(config.actor_rollout_ref.rollout.temperature)
    config.actor_rollout_ref.rollout.calculate_log_probs = True


def check_scores(batch):
    tensors = batch.batch
    for key in ("rollout_log_probs", "old_log_probs", "response_mask"):
        if key not in tensors:
            raise IntegrationError(f"{key}: required for the IsoExec pre-update equality check")
    rollout, trainer, mask = (tensors[key] for key in ("rollout_log_probs", "old_log_probs", "response_mask"))
    if rollout.shape != trainer.shape or mask.shape != trainer.shape:
        raise IntegrationError("rollout_log_probs/old_log_probs/response_mask: shape mismatch")
    mask = mask.bool()
    if not mask.any():
        raise IntegrationError("response_mask: no valid tokens to verify")
    a, b = rollout[mask], trainer[mask]
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise IntegrationError("rollout_log_probs/old_log_probs: non-finite score")
    if not torch.equal(a, b):
        raise IntegrationError(f"rollout_log_probs/old_log_probs: IsoExec mismatch, max_abs={(a-b).abs().max().item()}")
    return {"isoexec/logprob_max_abs": 0.0, "isoexec/verified_tokens": int(mask.sum().item())}
