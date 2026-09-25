"""The plain-torch REFERENCE of the ``norms.*`` op ids, one statement per gamma CONVENTION.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/norms/eager.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

A ``norms.*`` op id is stated once per gamma CONVENTION (:data:`NORM_CONVENTIONS`), because a
convention is two functions of one checkpoint rather than a flag on one function: ``rms`` and
``rms_zero_centered`` read the SAME gamma bytes as ``gamma`` and as ``gamma - 1``. Which of them a
site runs is a property of the weights that site holds, so choosing one is a lookup and never a
fallback -- reading ``rms`` weights with an ``rms_zero_centered`` implementation is the +-1
checkpoint-mapping bug class, and it produces plausible numbers rather than an error.

Two doors reach these entries and neither owns them. ``isoexec.nn.resolve`` SELECTS out of
:data:`NORM_CONVENTIONS`, per component, with the convention the component was constructed with; a
caller that takes a flat ``OpTable`` names the same choice in ``ops/reference.py::reference_table``'s
``conventions`` argument. A convention one tier can run is therefore one the other can run too, and
an op id that states only one convention refuses the others from both.

``ops/norms/resolve.py`` states the accelerator half of this same domain, and the two are meant to
be read together: what the SM90 recipe admits there is what this module states here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def ref_rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms(x) * (1 + w)``: HF Qwen3.5 RMSNorm form (weights stored as gamma - 1)."""
    return (_rms(x, eps) * (1.0 + w.to(torch.float32))).to(x.dtype)


def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (_rms(x, eps) * w.to(torch.float32)).to(x.dtype)


def ref_qk_norm_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return ref_rms_zero_centered(x, w, eps)


def ref_gated_out_zero_centered(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms(x) * (1 + w) * silu(z)`` per value head -> [T, hv*dv] in x's dtype."""
    y = _rms(x, eps) * (1.0 + w.to(torch.float32))
    y = y * F.silu(z.to(torch.float32))
    return y.to(x.dtype).reshape(x.shape[0], -1)


def ref_gated_out(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    y = _rms(x, eps) * w.to(torch.float32)
    y = y * F.silu(z.to(torch.float32))
    return y.to(x.dtype).reshape(x.shape[0], -1)


#: The plain-gamma RMS binding, bound under every op id that runs it. ONE implementation per
#: convention and no second copy of the arithmetic: ``ref_rms`` is the function the MLA latent norm
#: has always been bound to and the function the three decoder norm ids run when the model's gammas
#: are held as gamma, and ``ref.rms`` is its impl id at all four sites.
_RMS = ReferenceBinding(ref_rms, "ref.rms", declares={"convention": "rms"})


#: Every norm op id this module states, as ``op id -> convention -> binding``.
#:
#: A convention is not a flag on one function. ``rms`` and ``rms_zero_centered`` read the SAME gamma
#: bytes as ``gamma`` and as ``gamma - 1``, so they are two functions of one checkpoint, and which
#: of them a site runs is a property of the weights the site holds. Two bindings of two functions is
#: what that is; the arithmetic is written once above and bound here as many times as it runs.
#:
#: Two doors reach these entries and neither owns them. ``isoexec.nn.resolve`` SELECTS out of this
#: mapping, per component, with the convention the component was constructed with; a caller that
#: takes a flat ``OpTable`` instead (``common/Stack``, the runtime hosts) names the same choice in
#: ``reference_table``'s ``conventions`` argument. A convention one tier can run is therefore one
#: the other can run too, and an op id that states only one convention refuses the others from both.
NORM_CONVENTIONS: Mapping[str, Mapping[str, ReferenceBinding]] = {
    "norms.rms.pre_attn": {
        "rms_zero_centered": ReferenceBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", declares={"convention": "rms_zero_centered"}
        ),
        "rms": _RMS,
    },
    "norms.rms.pre_mlp": {
        "rms_zero_centered": ReferenceBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", declares={"convention": "rms_zero_centered"}
        ),
        "rms": _RMS,
    },
    "norms.rms.final": {
        "rms_zero_centered": ReferenceBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", declares={"convention": "rms_zero_centered"}
        ),
        "rms": _RMS,
    },
    # One convention only, and that is a statement rather than a gap: no shipped kind holds a
    # plain-gamma q/k norm (``nn/attention.py::QK_NORMS``) and ``ops/norms/norms_sm90/spec.py``
    # declares no plain-gamma impl for this op, so there is nothing here for a second binding to
    # state. Asking for ``rms`` here refuses by name, which is what it should do until a kind holds
    # one -- and when one does, it is an entry beside this one and nothing else changes.
    "norms.qk": {
        "rms_zero_centered": ReferenceBinding(
            ref_qk_norm_zero_centered, "ref.qk_zero_centered", declares={"convention": "rms_zero_centered"}
        )
    },
    "norms.mla": {"rms": _RMS},
    "norms.gated_out": {
        "gated_rms_zero_centered": ReferenceBinding(
            ref_gated_out_zero_centered, "ref.gated_rms_zero_centered", declares={"convention": "gated_rms_zero_centered"}
        ),
        "gated_rms": ReferenceBinding(ref_gated_out, "ref.gated_rms", declares={"convention": "gated_rms"}),
    },
}


#: What :func:`reference_table` binds each norm op id under when its caller names no other: the
#: zero-centred HF Qwen3.5 form wherever this module states one, which is the form every shipped
#: reference forward already ran. Written out rather than read off the order of the entries above,
#: because a default is a choice and a reordering must not silently become a different forward.
DEFAULT_NORM_CONVENTIONS: Mapping[str, str] = {
    "norms.rms.pre_attn": "rms_zero_centered",
    "norms.rms.pre_mlp": "rms_zero_centered",
    "norms.rms.final": "rms_zero_centered",
    "norms.qk": "rms_zero_centered",
    "norms.mla": "rms",
    "norms.gated_out": "gated_rms_zero_centered",
}


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``, one op id per entry.

    ``plan.conventions`` names the convention each ``norms.*`` op id is bound in, overriding
    :data:`DEFAULT_NORM_CONVENTIONS` per op out of :data:`NORM_CONVENTIONS`. An op id this module
    states no convention for, or a convention it does not state for that op, refuses BY NAME rather
    than falling back to the binding that is there: reading ``rms`` weights with an
    ``rms_zero_centered`` implementation produces plausible numbers, which is exactly why it cannot
    be allowed to produce any.
    """
    chosen = dict(DEFAULT_NORM_CONVENTIONS)
    for op, convention in (plan.conventions or {}).items():
        variants = NORM_CONVENTIONS.get(op)
        if variants is None:
            raise ValueError(
                f"reference_table: {op!r} is not a norm op id this module states a convention for "
                f"(stated: {tuple(sorted(NORM_CONVENTIONS))})"
            )
        if convention not in variants:
            raise ValueError(
                f"reference_table: no reference binding for op id {op!r} in norm convention "
                f"{convention!r} (on offer: {tuple(variants)})"
            )
        chosen[op] = convention
    return {op: NORM_CONVENTIONS[op][convention] for op, convention in chosen.items()}


__all__ = [
    "DEFAULT_NORM_CONVENTIONS",
    "NORM_CONVENTIONS",
    "bindings",
    "ref_gated_out",
    "ref_gated_out_zero_centered",
    "ref_qk_norm_zero_centered",
    "ref_rms",
    "ref_rms_zero_centered",
]
