"""SM90 Gated DeltaNet core: one deterministic token-recurrence identity for decode, prefill and trainer."""

from .ops import Plan, choose_plan, decode, prefill

__all__ = ["Plan", "choose_plan", "decode", "prefill"]
