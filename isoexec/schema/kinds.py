"""The per-row site fold: the op ids a config reaches are what it emits."""

from __future__ import annotations

from isoexec.schema.model import GDN, Attn, Mlp, ModelConfig, Row, layer_ns

Stage = tuple[str, str]
Stages = tuple[Stage, ...]


class KindError(ValueError):
    """A row whose spec type has no site fold."""


def mixer_sites(mixer: Attn | GDN) -> Stages:
    """The ``(stage, op id)`` tuple of a row's mixer. Total over the mixer types."""
    from isoexec.schema.model import MLA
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
        out.append((f"lm.{stage}", op))
    return tuple(out)


def region_ids_used(cfg: ModelConfig) -> frozenset[str]:
    """The op ids the site fold reaches."""
    return frozenset(op for _, op in sites(cfg))


__all__ = [
    "STACK_SITES",
    "KindError",
    "mixer_sites",
    "mlp_sites",
    "row_sites",
    "record_sites",
    "sites",
    "region_ids_used",
]
