"""What every proof in this folder is written against: the two configs, one placement walk, and
one spelling of "are these bits equal".

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
released ``Qwen/Qwen3.6-27B`` ``config.json`` this folder commits, and a tiny synthetic that is the
oracle track's dense hybrid WITH THIS CHECKPOINT'S GATE. Each is read twice -- once by the family
importer into a ``Qwen35Config``, once by the incumbent's into a ``ModelConfig`` -- and a case that
drifted into comparing two different models would have to make both importers drift the same way.

WHY THE TINY CASE IS THE ORACLE TRACK'S, PLUS ONE KEY
=====================================================

``qwen3_5_35b_a3b.config.TINY_DENSE_HF`` is the shrunken DENSE member of this family the incumbent
already ships, and :data:`TINY_27B_HF` is that dict with ``output_gate_type: "swish"`` added and
nothing else. Adding the one key rather than writing a second tiny dict is deliberate: the 27B's
whole delta from the 9B is that key, so a tiny that differed in any OTHER way would be testing a
checkpoint that does not exist and would quietly stop being a controlled comparison against
``models/qwen3_5_9b_experimental/tests``, which runs the same geometry with the sigmoid gate.

The head geometry is not widened to the 27B's 24q/4kv either, for the same reason the 9B's tiny is
not widened to 16q/4kv: what the shipped head counts prove is what they DECLARE, and that is proved
at the real geometry on meta in PROOF 1. What a tiny proves is arithmetic.
"""

from __future__ import annotations

import copy
import itertools

import torch

from isoexec.schema import make_sequence_context
from isoexec.ops.reference import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_6_27b_experimental import Model, import_hf
from isoexec.models.qwen3_6_27b_experimental.config import HF_27B
from isoexec.nn import place
from isoexec.schema import Axis, Placement

#: A handle sentinel. These proofs never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)

#: The oracle track's tiny dense hybrid, declaring THIS checkpoint's output gate and nothing else.
#: Built by copy so that importing this module cannot change what the shared dict means for the
#: 9B's proofs, which read the same object.
TINY_27B_HF: dict = copy.deepcopy(TINY_DENSE_HF)
TINY_27B_HF["text_config"]["output_gate_type"] = "swish"


def tiny_hf() -> dict:
    """The tiny dense hybrid at the 27B's gate: 4 rows (3 GDN, 1 attention), dense ffn 512, 1 MTP row."""
    return TINY_27B_HF


def real_hf() -> dict:
    """The released Qwen3.6-27B ``config.json`` this folder commits."""
    return HF_27B


def configs(hf: dict):
    """``(this family's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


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


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """``common.Stack`` over the plain-torch reference table -- the parity oracle.

    No ``conventions`` argument: this family holds every gamma zero-centred, which is the default
    ``reference_table`` binds. The gate is NOT selectable the same way and that is a gap rather
    than a design; ``test_resolved_ops_cpu.py`` proves it by name.
    """
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """The family ``Model`` at this checkpoint's config, placed. Nothing is installed afterwards."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model


def sequence():
    """A fresh packed-batch context. Fresh per call: the rope angle table is written into it once
    per forward, and the two sides must each build their own."""
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    # The three MRoPE rows coincide for text; the SELECTION still runs, so the case exercises it.
    return make_sequence_context(pos.repeat(3, 1), cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


def mirror_weights(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """Fill both models with the SAME values, matched by NAME, checking the sets line up first.

    ``scales`` maps a name SUFFIX to a multiplier, so a case can place the arithmetic in a chosen
    exponent range or pin one tensor to an exact value.
    """
    scales = scales or {}
    lhs, rhs = dict(left.named_parameters()), dict(right.named_parameters())
    assert set(lhs) == set(rhs), f"parameter names differ: {sorted(set(lhs) ^ set(rhs))[:8]}"
    gen = torch.Generator().manual_seed(seed)
    for name, _ in left.named_parameters():  # ONE fixed order, so the generator draws the same stream
        p, q = lhs[name], rhs[name]
        assert tuple(p.shape) == tuple(q.shape), f"{name}: {tuple(p.shape)} vs {tuple(q.shape)}"
        scale = next((s for key, s in scales.items() if name.endswith(key)), 1.0)
        w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
        with torch.no_grad():
            p.copy_(w.to(p.dtype))
            q.copy_(p)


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
