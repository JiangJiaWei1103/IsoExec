"""The half of a ported folder's ``_fixtures.py`` that says nothing about which model it is.

Each ``models/*_experimental/tests/_fixtures.py`` states its own checkpoint -- the two HF dicts,
the two importers, the oracle ``Stack`` and the placed ``Model`` -- and re-exports the helpers
below for everything that is the same question asked of every model: what a ``Placement`` at a TP
degree is, what a packed batch is, how both sides get the same weights, and what "are these bits
equal" means.

Those per-model halves stay per-model on purpose. ``incumbent()`` in particular: MiMo's and GLM's
pass ``conventions=`` to ``reference_table`` and the Qwen families' do not, and that difference IS
each folder's gamma-convention proof, not boilerplate a shared default could absorb.
"""

from __future__ import annotations

import itertools

import torch

from isoexec.schema import Axis, Placement, make_sequence_context

#: A handle sentinel. These proofs never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)


def placement(tp: int = 1, rank: int = 0, *, side: str = "trainer", leaves: int = 8) -> Placement:
    """A ``Placement`` at the TP degree under test; every other axis is 1.

    ``leaves=8`` is ``ops/reference.py``'s own leaf plan, so the fixed reduction tree the
    row-parallel seams run is the same one the oracle table was built for.
    """
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, rank, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis, ep=one, dp=one, pp=one, etp=tp_axis if tp > 1 else one, cp=one, side=side, leaves=leaves
    )


def sequence():
    """A fresh packed-batch context over 1-D positions.

    Fresh per call: the rope angle table is written into it once per forward, and the two sides
    must each build their own.
    """
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    return make_sequence_context(pos, cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


def mrope_sequence():
    """The same packed batch with a ``[3, T]`` position table, for the families that run MRoPE.

    The three MRoPE rows coincide for text; the SELECTION still runs, so the case exercises it.
    """
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    return make_sequence_context(pos.repeat(3, 1), cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


def _fill(lhs: dict, rhs: dict, order, *, seed: int, scales) -> None:
    """Draw one stream of values and write it into both sides, in ``order``."""
    assert set(lhs) == set(rhs), f"tensor names differ: {sorted(set(lhs) ^ set(rhs))[:8]}"
    scales = scales or {}
    gen = torch.Generator().manual_seed(seed)
    for name in order:  # ONE fixed order, so the generator draws the same stream
        p, q = lhs[name], rhs[name]
        assert tuple(p.shape) == tuple(q.shape), f"{name}: {tuple(p.shape)} vs {tuple(q.shape)}"
        scale = next((s for key, s in scales.items() if name.endswith(key)), 1.0)
        w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
        with torch.no_grad():
            p.copy_(w.to(p.dtype))
            q.copy_(p)


def mirror_weights(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """Fill both models with the SAME values, matched by NAME, checking the sets line up first.

    ``scales`` maps a name SUFFIX to a multiplier, so a case can place the arithmetic in a chosen
    exponent range or pin one tensor to an exact value.
    """
    lhs, rhs = dict(left.named_parameters()), dict(right.named_parameters())
    _fill(lhs, rhs, [name for name, _ in left.named_parameters()], seed=seed, scales=scales)


def mirror_weights_and_buffers(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """:func:`mirror_weights`, extended to synced buffers, for a model with a row that is a
    parameter on one tier and a buffer on the other.

    GLM's router correction bias is exactly that (``weights.py`` sharp edge 2). It steers the top-k
    SELECTION, so a case that left it at its zeroed initial value on one side and filled it on the
    other would route different experts and fail for a reason that has nothing to do with the port;
    one that left it zero on BOTH would pass while never exercising the bias at all.

    The fixed order is a NAME SORT rather than ``named_parameters()``: once buffers are in the set,
    parameter order does not cover it, and the two tiers hold the same tensor in different halves.
    """
    lhs = {**dict(left.named_parameters()), **dict(left.named_buffers())}
    rhs = {**dict(right.named_parameters()), **dict(right.named_buffers())}
    _fill(lhs, rhs, sorted(lhs), seed=seed, scales=scales)


def set_both(left: torch.nn.Module, right: torch.nn.Module, name: str, value: float) -> None:
    """Pin one named parameter to an exact value on both sides."""
    with torch.no_grad():
        dict(left.named_parameters())[name].fill_(value)
        dict(right.named_parameters())[name].fill_(value)


def token_ids(vocab: int, *, seed: int) -> torch.Tensor:
    return torch.randint(0, vocab, (CU_SEQLENS[-1],), generator=torch.Generator().manual_seed(seed))


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern.

    Comparison has to happen HERE and not through ``allclose``: ``+0.0 == -0.0`` is true in float
    and false in bits, ``nan != nan`` is true in float and false in bits, and both are differences a
    rounding-schedule change produces. An equality that cannot see them cannot police them.
    """
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.contiguous().view(view)
