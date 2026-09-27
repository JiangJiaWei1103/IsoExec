"""Resolve attention and RoPE implementations without loading kernels at module import.
GQA uses fixed FA3/single-split/cache-dtype constants, while MLA's seg_tokens selects and identifies its recipe.
Rows with q/k normalization resolve the fused norms.qk owner instead of a standalone rotation."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import provider_of, refuse, resolution

#: Output-gate kinds and their registered implementations.
GATES: dict[str, tuple[str, str]] = {
    "sigmoid": ("compiled_sigmoid_gate_fp32", "attention_gate_sigmoid"),
    "swish": ("eager_swish", "attention_gate_swish"),
}

#: The trainer core activates FA3 before calling varlen attention.
CORE_GQA_IMPL = "varlen_custom"

#: MLA recipes differ in bits; both hosts must use the same selection.
CORE_MLA_FA3_IMPL = "fa3_absorbed_ns1"
CORE_MLA_SEGTREE_IMPL = "sm90_absorbed_segtree"


def core_mla_impl(seg_tokens: int | None) -> str:
    """Select the shared trainer/engine MLA recipe from the model's seg_tokens.
    None selects FA3; a segment span selects the tree recipe and changes its rounding schedule."""
    return CORE_MLA_FA3_IMPL if seg_tokens is None else CORE_MLA_SEGTREE_IMPL

#: The rope seam's legacy arm: the eager rotation ``ops/attention/rope.py`` states, under the impl
#: id ``rope_sm90/spec.py`` declares for it. Reached when the live arch selects no rope package.
ROPE_EAGER_IMPL = "eager"


def _rope(site: str, *, style, rotary_dim, theta, mrope_section, mrope_interleaved, qk_norm):
    """``rope.apply``: the arch's table kernel, or the eager rotation on an arch with no rope seam."""
    from isoexec.ops._dispatch import selected

    package = selected("rope")
    if package is None:
        from isoexec.ops.attention.rope import rope_apply_eager

        return resolution("rope.apply", ROPE_EAGER_IMPL, rope_apply_eager, provider="ops.attention", site=site)

    from isoexec.ops._resolve import integration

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
                f"'norms.qk' and read 'rope.apply' off the binding's explicit owns metadata."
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
    seg_tokens: int | None = None,
    **unused: Any,
):
    """The attention kernel serving ``op`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("gate", "style", "rotary_dim", "theta",
                                                            "mrope_section", "mrope_interleaved", "qk_norm",
                                                            "seg_tokens"))
    if op == "attention.core.gqa":
        from isoexec.ops.attention.varlen_core import attention_core_varlen

        return resolution(op, CORE_GQA_IMPL, attention_core_varlen, provider="ops.attention", site=site)

    if op == "attention.core.mla":
        impl = core_mla_impl(seg_tokens)
        if impl == CORE_MLA_FA3_IMPL:
            from isoexec.ops.attention.mla_trainer import mla_core_absorbed

            return resolution(op, impl, mla_core_absorbed, provider="ops.attention", site=site)
        if type(seg_tokens) is not int or seg_tokens <= 0 or seg_tokens % 128:
        # Reject invalid spans before recording them in the execution digest.
            raise refuse(op, site=site, asked={"seg_tokens": seg_tokens},
                         on_offer="a positive multiple of 128",
                         why="seg_tokens is the span the SEG-tree merges over, not a capacity knob.")
        from isoexec.ops.attention.mla_trainer import mla_core_segtree

        return resolution(op, impl, mla_core_segtree(seg_tokens), provider="ops.attention", site=site,
                          inputs={"seg_tokens": int(seg_tokens)})

    if op == "attention.gate":
        if gate not in GATES:
            raise refuse(op, site=site, asked={"gate": gate}, on_offer=tuple(GATES),
                         why="the two gate impls are different functions, so neither substitutes for the other.")
        impl, symbol = GATES[gate]
        from isoexec.ops.attention import attention_gate

        return resolution(op, impl, getattr(attention_gate, symbol), provider="ops.attention", site=site)

    if op == "rope.apply":
        # The seam row is `rope`, and `_dispatch.selected` -- which `_rope` calls -- refuses a
        # package whose own declarations do not list this arch before it names one.
        return _rope(site, style=style, rotary_dim=rotary_dim, theta=theta, mrope_section=mrope_section,
                     mrope_interleaved=mrope_interleaved, qk_norm=qk_norm)

    raise refuse(op, site=site, asked={},
                 on_offer=("attention.core.gqa", "attention.core.mla", "attention.gate", "rope.apply"),
                 why="the attention family states these op ids and no others.")


__all__ = ["CORE_GQA_IMPL", "CORE_MLA_FA3_IMPL", "CORE_MLA_SEGTREE_IMPL", "GATES",
           "ROPE_EAGER_IMPL", "core_mla_impl", "resolve"]
