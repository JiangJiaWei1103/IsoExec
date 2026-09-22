"""Region ids, the per-row site fold, and the census."""

from __future__ import annotations

from dataclasses import dataclass

from .model import GDN, Attn, Mlp, ModelConfig, Row, layer_ns

# Declare stable operator IDs for numerical stages.
REGION_IDS: frozenset[str] = frozenset(
    {
        "mm",
        "attention.core.gqa",
        "attention.core.mla",
        "norms.mla",
        "attention.gate",
        # kv_dtype is a PINNED CONSTANT on attention.core.* entries (A36).
        "rope.apply",
        "gdn.core",
        "gdn.gating",
        "gdn.l2norm",
        "conv.short",
        "norms.rms.pre_attn",
        "norms.rms.pre_mlp",
        "norms.rms.final",
        "norms.qk",
        "norms.gated_out",
        "residual.add.attn",
        "residual.add.mlp",
        "mlp.act",  # dense MLP only; inside moe.expert_mlp the activation is a PINNED CONSTANT (A37)
        "moe.route_score",
        "moe.route_mechanics",
        "moe.expert_mlp",
        "moe.combine",
        "moe.shared_expert",
        "logprobs.head",  # the head GEMM -- own region, frozen fp32 out (A36)
        "logprobs.log_softmax",
        "logprobs.lm_head_slice",
        "collectives.tree_all_reduce",
        "collectives.row_parallel",
        "collectives.nccl_pin",
        # Register placement movements without adding them to the model's numerical site census.
        "collectives.tp_copy",
        "collectives.all_gather",
        # The TRAINER's context-parallel wire (``ops/collectives/cp_gather.py``), bound at cp > 1 only:
        # placement movement like the two above -- no census site emits it.
        "collectives.cp_gather",
        "embed.lookup",
    }
)

Stage = tuple[str, str]
Stages = tuple[Stage, ...]


@dataclass(frozen=True)
class RegionDecl:
    """One op family and every site that calls it, in fold order. Composition itself stays
    layer-free: the site list is what a host reports and a census test pins."""

    op_family: str
    sites: tuple[str, ...]


class KindError(ValueError):
    """A row whose spec type has no site fold, or a fold emitting an id outside REGION_IDS."""


def mixer_sites(mixer: Attn | GDN) -> Stages:
    """The ``(stage, op id)`` tuple of a row's mixer. Total over the mixer types."""
    from .model import MLA
    if isinstance(mixer, MLA):
        return (("projections", "mm"), ("latent_norm", "norms.mla"),
                ("positional", "rope.apply"), ("core", "attention.core.mla"), ("o_proj", "mm"))
    if isinstance(mixer, Attn):
        return (
            ("qkv_proj", "mm"),
            *((("qk_norm", "norms.qk"),) if mixer.qk_norm is not None else ()),
            ("positional", "rope.apply"),
            ("core", "attention.core.gqa"),
            *((("out_gate", "attention.gate"),) if mixer.out_gate is not None else ()),
            ("o_proj", "mm"),
        )
    if isinstance(mixer, GDN):
        return (
            ("in_proj", "mm"),
            ("conv", "conv.short"),
            ("l2norm", "gdn.l2norm"),
            ("core", "gdn.core"),
            ("gating", "gdn.gating"),
            ("out_norm", "norms.gated_out"),
            ("o_proj", "mm"),
        )
    raise KindError(f"unknown mixer type {type(mixer).__name__}")


def mlp_sites(mlp: Mlp) -> Stages:
    """The ``(stage, op id)`` tuple of a row's MLP -- dense or a top-k mixture."""
    if not isinstance(mlp, Mlp):
        raise KindError(f"unknown mlp type {type(mlp).__name__}")
    if not mlp.is_moe:
        return (("fc1", "mm"), ("act", "mlp.act"), ("fc2", "mm"))
    return (
        ("score", "moe.route_score"),
        ("mechanics", "moe.route_mechanics"),
        ("experts", "moe.expert_mlp"),
        *((("shared", "moe.shared_expert"),) if mlp.shared_intermediate > 0 else ()),
        ("combine", "moe.combine"),
    )


STACK_SITES: Stages = (
    ("embed", "embed.lookup"),
    ("final_norm", "norms.rms.final"),
    ("head", "logprobs.head"),
    ("log_softmax", "logprobs.log_softmax"),
    ("lm_head_slice", "logprobs.lm_head_slice"),
)


def row_sites(ns: str, row: Row) -> tuple[tuple[str, str], ...]:
    """Every ``(site FQN, op id)`` one row executes, in execution order: the attention seam, the
    mixer, the MLP seam, the MLP. Site FQNs are ``<ns>.seam_attn.<stage>``, ``<ns>.mixer.<stage>``,
    ``<ns>.seam_mlp.<stage>``, ``<ns>.mlp.<stage>``."""
    mixer, mlp = row
    out: list[tuple[str, str]] = []
    for stage, op in (("pre_norm", "norms.rms.pre_attn"), ("residual", "residual.add.attn")):
        out.append((f"{ns}.seam_attn.{stage}", op))
    out += [(f"{ns}.mixer.{stage}", op) for stage, op in mixer_sites(mixer)]
    for stage, op in (("pre_norm", "norms.rms.pre_mlp"), ("residual", "residual.add.mlp")):
        out.append((f"{ns}.seam_mlp.{stage}", op))
    out += [(f"{ns}.mlp.{stage}", op) for stage, op in mlp_sites(mlp)]
    for _, op in out:
        if op not in REGION_IDS:
            raise KindError(f"{ns} emits op id {op!r} outside REGION_IDS")
    return tuple(out)


def record_sites(cfg: ModelConfig, i: int) -> tuple[tuple[str, str], ...]:
    """``row_sites`` for row ``i`` of ``cfg``, under the namespace ``layer_ns`` gives it."""
    return row_sites(layer_ns(cfg, i), cfg.layers[i])


def sites(cfg: ModelConfig) -> tuple[tuple[str, str], ...]:
    """Every ``(site FQN, op id)`` the model executes, in deterministic order: every row's fold in
    table order, then the stack (``lm.<stage>``)."""
    out: list[tuple[str, str]] = []
    for i in range(len(cfg.layers)):
        out.extend(record_sites(cfg, i))
    for stage, op in STACK_SITES:
        if op not in REGION_IDS:
            raise KindError(f"stack site {stage!r} emits op id {op!r} outside REGION_IDS")
        out.append((f"lm.{stage}", op))
    return tuple(out)


def census(cfg: ModelConfig) -> tuple[RegionDecl, ...]:
    """The generated region census: one ``RegionDecl`` per op family present, sites in fold order,
    families in sorted-id order."""
    by_op: dict[str, list[str]] = {}
    for site, op in sites(cfg):
        by_op.setdefault(op, []).append(site)
    return tuple(RegionDecl(op_family=op, sites=tuple(by_op[op])) for op in sorted(by_op))


def region_ids_used(cfg: ModelConfig) -> frozenset[str]:
    """The op ids the census reaches (the domain over which precision wildcards expand)."""
    return frozenset(op for _, op in sites(cfg))


def regions(cfg: ModelConfig, prof: object | None = None) -> tuple[RegionDecl, ...]:
    """The census as a function of the PLAN (A47): answerable before a model exists. ``prof`` is
    accepted and unused -- region structure is semantic, never a function of precision."""
    del prof
    return census(cfg)


def spans(cfg: ModelConfig, prof: object | None = None) -> tuple[()]:
    """Return compiled-span candidates from the operator census; no spans are currently admitted."""
    del cfg, prof
    return ()


__all__ = [
    "REGION_IDS",
    "STACK_SITES",
    "RegionDecl",
    "KindError",
    "mixer_sites",
    "mlp_sites",
    "row_sites",
    "record_sites",
    "sites",
    "census",
    "region_ids_used",
    "regions",
    "spans",
]
