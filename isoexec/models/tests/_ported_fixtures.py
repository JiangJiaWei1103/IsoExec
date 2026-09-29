"""Shared placement, sequence and bitwise-comparison helpers for model parity tests. Each family
supplies its own checkpoint data, importer and norm conventions.
"""

from __future__ import annotations

import itertools

import torch

from isoexec.schema import Axis, Placement, make_sequence_context

#: A handle sentinel. These proofs never run a collective; a placement only has to carry a group.
GROUP = object()

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing is the engine's prefill.
CU_SEQLENS = (0, 4, 9)


def placement(tp: int = 1, rank: int = 0, *, side: str = "trainer", leaves: int = 8) -> Placement:
    """Build a placement with the reference table's eight-leaf reduction plan and all non-TP axes
    at one.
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

    The three MRoPE rows coincide for text; the selection still runs, so the case exercises it.
    """
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    return make_sequence_context(pos.repeat(3, 1), cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


def _fill(lhs: dict, rhs: dict, order, *, seed: int, scales) -> None:
    """Draw one stream of values and write it into both sides, in ``order``."""
    assert set(lhs) == set(rhs), f"tensor names differ: {sorted(set(lhs) ^ set(rhs))[:8]}"
    scales = scales or {}
    gen = torch.Generator().manual_seed(seed)
    for name in order:  # one fixed order, so the generator draws the same stream
        p, q = lhs[name], rhs[name]
        assert tuple(p.shape) == tuple(q.shape), f"{name}: {tuple(p.shape)} vs {tuple(q.shape)}"
        scale = next((s for key, s in scales.items() if name.endswith(key)), 1.0)
        w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
        with torch.no_grad():
            p.copy_(w.to(p.dtype))
            q.copy_(p)


def mirror_weights(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """Fill matching parameter names with the same random stream. ``scales`` maps name suffixes to
    multipliers.
    """
    lhs, rhs = dict(left.named_parameters()), dict(right.named_parameters())
    _fill(lhs, rhs, [name for name, _ in left.named_parameters()], seed=seed, scales=scales)


def mirror_weights_and_buffers(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """Mirror parameters and synced buffers in sorted-name order. This includes GLM's correction
    bias, which is a parameter in the incumbent and a buffer in the composed model.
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
    """View tensor bit patterns as integers, preserving signed-zero and NaN payload differences."""
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.contiguous().view(view)
