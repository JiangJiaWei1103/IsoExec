"""Which attention kernel serves an ``attention.*`` or ``rope.*`` op id on the live arch.

Rope is attention (``spec.py``): ``rope.apply`` is consumed by the GQA and MLA rows and by nothing
else, so it is declared and resolved here rather than in a family of its own.

THE GQA CORE TAKES NO FACTS. ``num_splits=1``, the FA3 activation and the KV cache dtype are the
module constants in ``spec.py`` -- the kernels read them, and they are implied by
``(op, impl, version)``. A resolver that took them as arguments would be making a second copy of a
value, which is the drift ``4198611`` records and the reason ``ResolvedOp.inputs`` carries caller
arguments only.

THE MLA CORE TAKES EXACTLY ONE, and it is the exception that proves that rule rather than a breach
of it. ``attention.core.mla`` has TWO recipes that are not twins (``spec.py``), so something has to
choose, and ``seg_tokens`` is that something: it is the SEG-tree's segment span, a value that is
genuinely the model's and that genuinely changes the bits. It is a fact because it selects, an
input because it is digested, and both because a trainer and an engine that disagreed about it
would compute different rows. What it is NOT is a second copy of a kernel constant: ``page_size``
and ``kv_dtype`` stay beside their kernels precisely because no caller chooses them.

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

#: The impl id and callable of the trainer's varlen core. This family's own (no arch table selects
#: between kernel packages for it): what a host installs process-wide is the FA3 activation, which
#: the callable performs itself.
CORE_GQA_IMPL = "varlen_custom"

#: ``attention.core.mla``'s two recipes. They are NOT twins -- ``spec.py`` says why -- so which one
#: serves a row is a decision about bits, and the two hosts must make it the same way or zero-KL is
#: broken while both sides still look right.
CORE_MLA_FA3_IMPL = "fa3_absorbed_ns1"
CORE_MLA_SEGTREE_IMPL = "sm90_absorbed_segtree"



def core_mla_impl(seg_tokens: int | None) -> str:
    """Which absorbed-MLA recipe serves a row, from the ONE fact that chooses between them.

    ``seg_tokens`` is the SEG-tree segment size. It is not a capacity knob: it is the span the
    balanced merge tree is built over, so it is part of the kernel's rounding schedule, and a row
    computed at one SEG is not the same row computed at another. ``None`` means the model states no
    segment size, and a model that states none gets the incumbent.

    THIS FUNCTION IS THE WHOLE SELECTION, and it is a pure function of a model fact, on purpose.
    Both sides of the trainer/engine contract reach it -- the tree path through :func:`resolve`
    below, the table path through ``runtimes/eager/host.trainer_op_table``, whose entry the engines'
    ``engine_op_table`` copies rather than rebuilds -- so neither can name a kernel the other did
    not. A per-host default or an environment variable read independently on each side could not
    make that statement: it would be two decisions that happen to agree, which is the failure this
    op cannot survive, because the two recipes do not produce the same bits.
    """
    return CORE_MLA_FA3_IMPL if seg_tokens is None else CORE_MLA_SEGTREE_IMPL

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
    seg_tokens: int | None = None,
    **unused: Any,
):
    """The attention kernel serving ``op`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("gate", "style", "rotary_dim", "theta",
                                                            "mrope_section", "mrope_interleaved", "qk_norm",
                                                            "seg_tokens"))
    if op == "attention.core.gqa":
        from .varlen_core import attention_core_varlen

        return resolution(op, CORE_GQA_IMPL, attention_core_varlen, provider="ops.attention", site=site)

    if op == "attention.core.mla":
        impl = core_mla_impl(seg_tokens)
        if impl == CORE_MLA_FA3_IMPL:
            from .mla_trainer import mla_core_absorbed

            return resolution(op, impl, mla_core_absorbed, provider="ops.attention", site=site)
        if type(seg_tokens) is not int or seg_tokens <= 0 or seg_tokens % 128:
            # The same domain `mla_sm90/ops.py` enforces, refused HERE too, because a resolution is
            # a statement about which bits will be produced and a SEG the kernel would reject is a
            # statement about no bits at all. Refusing at resolve time also means the digest never
            # records a segment size the kernel could not have run.
            raise refuse(op, site=site, asked={"seg_tokens": seg_tokens},
                         on_offer="a positive multiple of 128",
                         why="seg_tokens is the span the SEG-tree merges over, not a capacity knob.")
        from .mla_trainer import mla_core_segtree

        return resolution(op, impl, mla_core_segtree(seg_tokens), provider="ops.attention", site=site,
                          inputs={"seg_tokens": int(seg_tokens)})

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


__all__ = ["CORE_GQA_IMPL", "CORE_MLA_FA3_IMPL", "CORE_MLA_SEGTREE_IMPL", "GATES",
           "ROPE_EAGER_IMPL", "core_mla_impl", "resolve"]
