"""SM90 Gated DeltaNet core: one deterministic token-recurrence identity for decode, prefill and trainer."""

from .ops import Plan, choose_plan, decode, prefill

__all__ = [
    "Plan", "choose_plan", "decode", "prefill", "gdn_core",
    "build_state_pool", "refuse_incompatible_flags",
]


def gdn_core(*args, **kwargs):
    """Apply this backend's trainer core through the family interface."""
    from .integration import gdn_sm90_core

    return gdn_sm90_core(*args, **kwargs)


def build_state_pool(**kwargs):
    """Construct this backend's recurrent engine state."""
    from .gdn_sm90_state import build_sm90_gdn

    return build_sm90_gdn(**kwargs)


def refuse_incompatible_flags():
    """Check engine flags against this backend's recurrent-state contract."""
    from .gdn_sm90_state import refuse_incompatible_flags as check_flags

    return check_flags()
