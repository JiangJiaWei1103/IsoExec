"""Which attention kernel serves an ``attention.*`` or ``rope.*`` op id on the live arch.

Rope is attention (``spec.py``): ``rope.apply`` is consumed by the GQA and MLA rows and by nothing
else, so it is declared and resolved here rather than in a family of its own.

THE CORE TAKES NO FACTS. ``num_splits=1``, the FA3 activation and the KV cache dtype are the module
constants in ``spec.py`` -- the kernels read them, and they are implied by ``(op, impl, version)``.
A resolver that took them as arguments would be making a second copy of a value, which is the drift
``4198611`` records and the reason ``ResolvedOp.inputs`` carries caller arguments only.

THE GATE IS TWO FUNCTIONS. ``compiled_sigmoid_gate_fp32`` folds in fp32 with one round on the
product and ``eager_swish`` runs the bf16 activation-dtype chain, so each is a class of one and
neither may be substituted for the other. ``gate`` therefore selects, and a kind nothing implements
refuses by name.

THE ROTATION MAY NOT BE THIS FAMILY'S TO SERVE. ``rope_sm90`` ships one kernel that normalizes q and
k and rotates them; where a row has a q/k norm, that kernel owns the whole stage and the standalone
``rope.apply`` has no binding at all -- ``integration.bind`` removes the table entry, and this
module refuses the op with the same sentence. The component resolves ``norms.qk`` instead and finds
``rope.apply`` among the ops it owns. Where a row has NO q/k norm (MiMo, GLM's MLA rows) the fused
kernel has nothing to fuse and the standalone table recipe is what serves.

Nothing here imports a kernel at module scope: every import is function-local, so importing this
family selects no architecture and touches no device.
"""

from __future__ import annotations

from typing import Any

from .._resolve import provider_of, refuse, resolution

#: ``ops/attention/attention_gate.py``'s two functions, and the impl id ``spec.py`` declares for
#: each. The mapping is the family's domain: an ``out_gate`` outside it has no kernel, and the
#: constructor's own validation is a different check at a different moment.
GATES: dict[str, tuple[str, str]] = {
    "sigmoid": ("compiled_sigmoid_gate_fp32", "attention_gate_sigmoid"),
    "swish": ("eager_swish", "attention_gate_swish"),
}

#: The impl id and callable of the trainer's varlen core and absorbed MLA core. Both are this
#: family's own (no arch table selects between kernel packages for them): what a host installs
#: process-wide is the FA3 activation, which the callables perform themselves.
CORE_GQA_IMPL = "varlen_custom"
CORE_MLA_IMPL = "fa3_absorbed_ns1"

#: The rope seam's legacy arm: the eager rotation ``ops/attention/rope.py`` states, under the impl
#: id ``rope_sm90/spec.py`` declares for it. Reached when the live arch selects no rope package.
ROPE_EAGER_IMPL = "eager"


def _rope(site: str, *, style, rotary_dim, theta, mrope_section, mrope_interleaved, qk_norm):
    """``rope.apply``: the arch's table kernel, or the eager rotation on an arch with no rope seam."""
    from .._dispatch import selected

    package = selected("rope")
    if package is None:
        from .rope import rope_apply_eager

        return resolution("rope.apply", ROPE_EAGER_IMPL, rope_apply_eager, provider="ops.attention", site=site)

    from .._resolve import integration

    integ = integration(package)
    if qk_norm is not None and getattr(integ, "qk_norm_rope", None) is not None:
        raise refuse(
            "rope.apply",
            site=site,
            asked={"qk_norm": qk_norm},
            on_offer="norms.qk",
            why=(
                f"ops/{package} ships ONE kernel for the q/k norm and the rotation and declares it on "
                f"both op ids, so a row with a q/k norm has no standalone rotation to bind -- resolve "
                f"'norms.qk' and read 'rope.apply' off the resolution's owns. This is the same shape "
                f"the host table takes: integration.bind installs the fused entry and pops 'rope.apply'."
            ),
        )
    if style != "neox":
        raise refuse(
            "rope.apply", site=site, asked={"style": style}, on_offer=("neox",),
            why=f"ops/{package} binds rotate-half rows only.",
        )
    constants = (float(theta), int(rotary_dim), mrope_section, bool(mrope_interleaved))
    return resolution(
        "rope.apply", integ.ROPE_IMPL, integ.rope_apply_for(constants),
        provider=provider_of(package), site=site,
    )


def resolve(
    op: str,
    *,
    site: str,
    gate: str | None = None,
    style: str | None = None,
    rotary_dim: int | None = None,
    theta: float | None = None,
    mrope_section: tuple[int, ...] | None = None,
    mrope_interleaved: bool = False,
    qk_norm: str | None = None,
    **unused: Any,
):
    """The attention kernel serving ``op`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("gate", "style", "rotary_dim", "theta",
                                                            "mrope_section", "mrope_interleaved", "qk_norm"))
    if op == "attention.core.gqa":
        from .varlen_core import attention_core_varlen

        return resolution(op, CORE_GQA_IMPL, attention_core_varlen, provider="ops.attention", site=site)

    if op == "attention.core.mla":
        from .mla_trainer import mla_core_absorbed

        return resolution(op, CORE_MLA_IMPL, mla_core_absorbed, provider="ops.attention", site=site)

    if op == "attention.gate":
        if gate not in GATES:
            raise refuse(op, site=site, asked={"gate": gate}, on_offer=tuple(GATES),
                         why="the two gate impls are different functions, so neither substitutes for the other.")
        impl, symbol = GATES[gate]
        from . import attention_gate

        return resolution(op, impl, getattr(attention_gate, symbol), provider="ops.attention", site=site)

    if op == "rope.apply":
        # The seam row is `rope`, and `_dispatch.selected` -- which `_rope` calls -- refuses a
        # package whose own declarations do not list this arch before it names one.
        return _rope(site, style=style, rotary_dim=rotary_dim, theta=theta, mrope_section=mrope_section,
                     mrope_interleaved=mrope_interleaved, qk_norm=qk_norm)

    raise refuse(op, site=site, asked={},
                 on_offer=("attention.core.gqa", "attention.core.mla", "attention.gate", "rope.apply"),
                 why="the attention family states these op ids and no others.")


__all__ = ["CORE_GQA_IMPL", "CORE_MLA_IMPL", "GATES", "ROPE_EAGER_IMPL", "resolve"]
