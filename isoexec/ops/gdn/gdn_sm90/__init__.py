"""SM90 Gated DeltaNet core: one deterministic token-recurrence identity for decode, prefill and trainer."""

from isoexec.ops.gdn.gdn_sm90.ops import Plan, choose_plan, decode, prefill

__all__ = [
    "Plan", "choose_plan", "decode", "prefill", "gdn_core",
    "build_state_pool", "refuse_incompatible_flags",
]


def gdn_core(*args, cu_seqlens_cpu=None, **kwargs):
    """Apply this backend's trainer core through the family interface."""
    from isoexec.ops.gdn.gdn_sm90.integration import gdn_sm90_core

    # Host lengths are optional shared metadata; this token-recurrence core does not need them.
    del cu_seqlens_cpu

    return gdn_sm90_core(*args, **kwargs)


def build_state_pool(**kwargs):
    """Construct this backend's recurrent engine state."""
    from isoexec.ops.gdn.gdn_sm90.gdn_sm90_state import build_sm90_gdn

    return build_sm90_gdn(**kwargs)


def refuse_incompatible_flags():
    """Check engine flags against this backend's recurrent-state contract."""
    from isoexec.ops.gdn.gdn_sm90.gdn_sm90_state import refuse_incompatible_flags as check_flags

    return check_flags()
