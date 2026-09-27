"""The tiny Qwen-shaped attention row the nn tier's CPU proofs are written against.

Both sides of every parity test are built from ONE description, so a case cannot drift into
comparing two different rows: :func:`spec` is the schema row the incumbent composition takes, and
:func:`component` is the constructor the nn tier exposes, and they read the same keywords.
"""

from __future__ import annotations

import torch

from isoexec.nn import Attention
from isoexec.schema import Attn, Axis, Mlp, ModelConfig, Placement
from isoexec.tests.incumbent.attention import Attention as CommonAttention
from isoexec.tests.incumbent.bindings import reference_table

#: A handle sentinel. These tests never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: The tiny Qwen3.5 text shape (``models/qwen3_5_35b_a3b/config.py::_TINY_TEXT_COMMON``), which is
#: 4 query heads over 2 kv heads at head_dim 64 with a quarter-rotary and a sigmoid output gate.
HIDDEN = 256
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
ROPE_THETA = 1e7
ROTARY_FRACTION = 0.25
EPS = 1e-6
NS = "lm.layers.0"
SITE = f"{NS}.mixer"


def spec(
    *,
    heads: int = HEADS,
    kv_heads: int = KV_HEADS,
    qk_norm: str | None = "rms_zero_centered",
    out_gate: str | None = "sigmoid",
    qkv_bias: bool = False,
    mrope: bool = False,
) -> Attn:
    return Attn(
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=HEAD_DIM,
        rope_theta=ROPE_THETA,
        partial_rotary=ROTARY_FRACTION,
        qk_norm=qk_norm,
        qkv_bias=qkv_bias,
        out_gate=out_gate,
        mrope_section=(3, 3, 2) if mrope else None,
        mrope_interleaved=mrope,
    )


def config(row: Attn) -> ModelConfig:
    """A one-row model around ``row`` -- what ``isoexec/tests/incumbent/`` needs to construct the incumbent mixer."""
    return ModelConfig(
        model_id="tiny_attn",
        hidden=HIDDEN,
        vocab=2048,
        padded_vocab=2048,
        rms_eps=EPS,
        layers=((row, Mlp(intermediate_size=512)),),
    )


def incumbent(row: Attn, *, device: str = "meta") -> CommonAttention:
    """``common.Attention`` over the plain-torch reference table -- the parity oracle."""
    return CommonAttention(
        config(row),
        row,
        NS,
        reference_table(selectors={"attention.gate": {"gate": row.out_gate or "sigmoid"}}),
        device,
    )


def component(row: Attn, *, device: str = "meta") -> Attention:
    """``nn.Attention`` with the same configuration, spelled as the constructor spells it."""
    return Attention(
        hidden=HIDDEN,
        heads=row.num_q_heads,
        kv_heads=row.num_kv_heads,
        head_dim=row.head_dim,
        rope_theta=row.rope_theta,
        rotary_fraction=row.partial_rotary,
        rope_style=row.rope_style,
        mrope_section=row.mrope_section,
        mrope_interleaved=row.mrope_interleaved,
        qkv_bias=row.qkv_bias,
        qk_norm=row.qk_norm,
        eps=EPS,
        out_gate=row.out_gate,
        device=device,
    )


def placement(tp: int = 1, rank: int = 0, *, side: str = "trainer") -> Placement:
    """A ``Placement`` at the TP degree under test; every other axis is 1."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, rank, GROUP if tp > 1 else None)
    return Placement(tp=tp_axis, ep=one, dp=one, pp=one, etp=tp_axis if tp > 1 else one, cp=one, side=side, leaves=8)


def mirror_weights(
    left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None, default: float = 1.0
) -> None:
    """Fill both modules with the SAME bf16 values, checking the names line up as it goes.

    ``scales`` and ``default`` exist so a case can place the arithmetic in a chosen exponent range --
    the underflow case needs the out projection's fp32 partials to land below bf16's subnormals.
    """
    gen = torch.Generator().manual_seed(seed)
    scales = scales or {}
    for (a, p), (b, q) in zip(left.named_parameters(), right.named_parameters(), strict=True):
        assert a == b, f"parameter order differs: {a!r} vs {b!r}"
        assert tuple(p.shape) == tuple(q.shape), f"{a}: {tuple(p.shape)} vs {tuple(q.shape)}"
        w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scales.get(a, default)
        with torch.no_grad():
            p.copy_(w.to(p.dtype))
            q.copy_(p)


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern.

    Comparison has to happen HERE and not through ``allclose``: ``+0.0 == -0.0`` is true in float
    and false in bits, ``nan != nan`` is true in float and false in bits, and both are differences a
    rounding-schedule change produces. An equality that cannot see them cannot police them.
    """
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.contiguous().view(view)
