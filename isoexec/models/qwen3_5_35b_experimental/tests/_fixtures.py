"""What every proof in this folder is written against: the two configs, one placement walk, and
one spelling of "are these bits equal".

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
tiny synthetic checkpoint the Qwen oracle track ships and the real Qwen3.5-35B-A3B ``config.json``.
Each is read twice -- once by this folder's importer into its family config, once by the incumbent's
into a ``ModelConfig`` -- and a case that drifted into comparing two different models would have to
make both importers drift the same way.
"""

from __future__ import annotations

import itertools
import json
import os

import torch

from isoexec.schema import make_sequence_context
from isoexec.ops.reference import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.nn import place
from isoexec.schema import Axis, Placement

#: A handle sentinel. These proofs never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: The real 35B-A3B ``config.json``, read from the oracle track's fixtures so that the decisive
#: inventory comparison runs against the SHIPPED geometry and not a shrunken stand-in.
REAL_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "qwen3_5_35b_a3b",
    "tests",
    "fixtures",
    "qwen3_5_35b_a3b_config.json",
)

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)


def tiny_hf() -> dict:
    """The tiny synthetic MoE checkpoint: 4 rows (3 GDN, 1 attention), 8 experts, 1 MTP row."""
    return TINY_MOE_HF


def real_hf() -> dict:
    """The shipped Qwen3.5-35B-A3B ``config.json``."""
    with open(REAL_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def configs(hf: dict):
    """``(this folder's config, the incumbent's ModelConfig)`` from one HF dict."""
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
    """``common.Stack`` over the plain-torch reference table -- the parity oracle."""
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1) -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point.

    A trainer's row selection and log-softmax are resolved by ``LMHead._place`` itself (they are a
    function of the side and of ``Placement.tp.group``, and of nothing a host holds), so this
    fixture has no bare callables left to assign. It used to install two, which ``OpSlots`` recorded
    as ``provider="test"`` -- in a proof whose subject is the record a peer reads, a fixture that
    has to inject production stages is a fixture standing in for a missing resolution.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp))  # isoexec.nn.place: the tier's own walk, not a fixture's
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
