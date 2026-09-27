"""The tiny mixture row, embedding and head the ``nn`` MoE/embed/head proofs are written against.

Both sides of every parity case are built from ONE description, so a case cannot drift into
comparing two different rows: :func:`spec` is the schema row ``isoexec/tests/incumbent/`` takes and
:func:`component` is the constructor the ``nn`` tier exposes, and they read the same keywords.

Kept separate from ``_fixtures.py`` (the attention row) rather than folded into it: the two files
describe different kinds, and a shared module that grows a keyword per kind is how a fixture starts
deciding what the test means.
"""

from __future__ import annotations

import torch

from isoexec.nn.embed import Embedding
from isoexec.nn.head import LMHead
from isoexec.nn.moe import MoE
from isoexec.schema import Attn, Axis, Mlp, ModelConfig, Placement
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.moe.layer import MoE as CommonMoE

#: A handle sentinel. These tests never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: A Qwen3.5-shaped mixture, shrunk: 8 experts, top 2, a shared expert a quarter of the routed width.
HIDDEN = 64
NUM_EXPERTS = 8
TOP_K = 2
INTERMEDIATE = 32
SHARED_INTERMEDIATE = 16
VOCAB = 96
PADDED_VOCAB = 128
EPS = 1e-6
NS = "lm.layers.0"
SITE = f"{NS}.mlp"

#: The attention row the one-row config needs; nothing in these proofs runs it.
MIXER = Attn(num_q_heads=4, num_kv_heads=2, head_dim=16, rope_theta=1e4)


def spec(
    *,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    intermediate: int = INTERMEDIATE,
    routing: str = "softmax_renorm",
    shared_intermediate: int = SHARED_INTERMEDIATE,
    shared_expert_gate: bool = True,
    routed_scale: float = 1.0,
) -> Mlp:
    return Mlp(
        intermediate_size=intermediate,
        num_experts=num_experts,
        top_k=top_k,
        shared_intermediate=shared_intermediate,
        routing=routing,
        routed_scale=routed_scale,
        shared_expert_gate=shared_expert_gate,
    )


def config(mlp: Mlp, *, tied_head: bool = False) -> ModelConfig:
    """A one-row model around ``mlp`` -- what ``isoexec/tests/incumbent/`` needs to construct the incumbent layer."""
    return ModelConfig(
        model_id="tiny_moe",
        hidden=HIDDEN,
        vocab=VOCAB,
        padded_vocab=PADDED_VOCAB,
        rms_eps=EPS,
        tied_head=tied_head,
        layers=((MIXER, mlp),),
    )


def incumbent(mlp: Mlp, *, device: str = "meta") -> CommonMoE:
    """``common.MoE`` over the plain-torch reference table -- the parity oracle."""
    return CommonMoE(config(mlp), mlp, NS, reference_table(), device)


def component(mlp: Mlp, *, device: str = "meta") -> MoE:
    """``nn.MoE`` with the same configuration, spelled as the constructor spells it."""
    return MoE(
        hidden=HIDDEN,
        num_experts=mlp.num_experts,
        top_k=mlp.top_k,
        intermediate=mlp.intermediate_size,
        routing=mlp.routing,
        shared_intermediate=mlp.shared_intermediate,
        shared_expert_gate=mlp.shared_expert_gate,
        routed_scale=mlp.routed_scale,
        device=device,
    )


def embedding(*, device: str = "meta") -> Embedding:
    return Embedding(vocab=PADDED_VOCAB, hidden=HIDDEN, device=device)


def head(*, tied_to=None, device: str = "meta") -> LMHead:
    return LMHead(vocab=VOCAB, hidden=HIDDEN, padded_vocab=PADDED_VOCAB, tied_to=tied_to, device=device)


def placement(
    tp: int = 1,
    rank: int = 0,
    *,
    ep: int = 1,
    ep_rank: int = 0,
    side: str = "trainer",
    sp: bool = False,
    leaves: int = 8,
) -> Placement:
    """A ``Placement`` at the expert grid under test.

    ``etp`` is not a free axis: ``Placement`` fixes it to the TP degree at EP=1 (every rank
    tensor-shards every expert) and to 1 at EP>1 (the two expert grids together are a 2-D grid no
    ``Placement`` carries a handle for), so a case names ``tp`` and ``ep`` and the rest follows.
    """
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, rank, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis,
        ep=Axis(ep, ep_rank, GROUP if ep > 1 else None),
        dp=one,
        pp=one,
        etp=(tp_axis if tp > 1 else one) if ep == 1 else one,
        cp=one,
        side=side,
        leaves=leaves,
        sp=sp,
    )


#: The one name the two tiers hold differently: a zero-grad PARAMETER on the incumbent, a synced
#: BUFFER on the component. See ``test_moe_inventory_cpu`` for why, and why the row is unchanged.
EXPERT_BIAS = "router.expert_bias"


def mirror_weights(left, right, *, seed: int, scales=None, default: float = 1.0) -> None:
    """Fill both modules with the SAME values, checking the names line up as it goes.

    Matched by NAME rather than by position, because the two tiers do not register the correction
    bias the same way, and a positional zip would then silently pair ``experts.0.gate`` on one side
    with the bias on the other. ``scales`` and ``default`` exist so a case can place the arithmetic
    in a chosen exponent range -- the underflow case needs the experts' fc2 output below bf16's
    smallest subnormal.
    """
    gen = torch.Generator().manual_seed(seed)
    scales = scales or {}
    lhs = dict(left.named_parameters()) | {n: b for n, b in left.named_buffers() if b is not None}
    rhs = dict(right.named_parameters()) | {n: b for n, b in right.named_buffers() if b is not None}
    assert set(lhs) == set(rhs), f"tensor names differ: {sorted(set(lhs) ^ set(rhs))}"
    # ONE fixed name order, taken from the incumbent's own walk and extended with whatever it holds
    # as a buffer, so the generator draws the same sequence for both sides whatever a tier registers.
    order = [n for n, _ in left.named_parameters()]
    order += [n for n in lhs if n not in set(order)]
    for name in order:
        p, q = lhs[name], rhs[name]
        assert tuple(p.shape) == tuple(q.shape), f"{name}: {tuple(p.shape)} vs {tuple(q.shape)}"
        scale = next((s for key, s in scales.items() if name.endswith(key)), default)
        w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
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
