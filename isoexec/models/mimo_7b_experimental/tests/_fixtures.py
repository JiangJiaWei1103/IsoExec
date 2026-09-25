"""What every proof in this folder is written against: the two configs, one placement walk, one
spelling of "are these bits equal", and one statement of the gamma convention MiMo holds.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: a tiny
synthetic MiMo checkpoint and the real MiMo-7B-RL ``config.json`` the incumbent folder's own tests
ship. Each is read twice -- once by this folder's importer into its family config, once by the
incumbent's into a ``ModelConfig`` -- and a case that drifted into comparing two different models
would have to make both importers drift the same way.

THE PLAIN-``rms`` CONVENTION
============================

MiMo's decoder norms hold gamma itself (``config.py::NORM == "rms"``), and NOTHING in this folder
states what that means arithmetically. ``ops/reference.py`` states one implementation per gamma
convention under each ``norms.*`` op id (``NORM_CONVENTIONS``), and each tier reaches it through the
door that tier already had: the component tier through the convention it constructs its
``isoexec.nn.RMSNorm`` with, which ``isoexec.nn.resolve`` SELECTS on; the incumbent through
``reference_table(conventions=...)``, because a caller handed a flat ``OpTable`` has no selector.
:data:`MIMO_NORM_CONVENTIONS` is the one place this folder says which convention MiMo holds, and it
is a name, not arithmetic.

There is no binding table built here, and no redirection of ``isoexec.nn``'s internals around a
placement walk: every callable a component ends up holding was put there by ``isoexec.nn.resolve``
and is recorded with provider ``ops.reference`` and a real impl id, which is what
``test_resolved_ops_cpu.py::test_a_trainer_records_no_test_provider_anywhere_in_the_composition``
checks.
"""

from __future__ import annotations

import itertools
import json
import os

import torch

from isoexec.schema import make_sequence_context
from isoexec.ops.reference import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.mimo_7b.config import import_hf as incumbent_import
from isoexec.models.mimo_7b_experimental import Model, import_hf
from isoexec.nn import place
from isoexec.schema import Axis, Placement

#: A handle sentinel. These proofs never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: The real MiMo-7B-RL ``config.json``, read from the incumbent folder's fixtures so that the
#: decisive inventory comparison runs against the SHIPPED geometry and not a shrunken stand-in.
REAL_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "mimo_7b",
    "tests",
    "config.json",
)

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)

#: The three decoder norm sites, and the convention MiMo holds their gammas in. This is what the
#: incumbent's table is BUILT with -- ``ops/reference.py``'s own selection argument, reaching the
#: same entries ``isoexec.nn.resolve`` selects out of when the component tier places the model.
PLAIN_RMS_OPS: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
MIMO_NORM_CONVENTIONS: dict[str, str] = {op: "rms" for op in PLAIN_RMS_OPS}

#: A tiny synthetic MiMo checkpoint: 2 rows, 4 q heads over 2 kv heads of width 8, dense ffn 64.
#: ``num_nextn_predict_layers`` is 1 here too, so the MTP-declared-and-excluded path is exercised on
#: both cases rather than only on the real one. The geometry is chosen so that every row-parallel
#: contraction (o_proj K=32, fc2 K=64) divides the reference leaf plan's 8 leaves.
TINY_MIMO_HF: dict = {
    "architectures": ["MiMoForCausalLM"],
    "model_type": "mimo",
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "rms_norm_eps": 1e-5,
    "rope_theta": 640000,
    "vocab_size": 128,
    "attention_bias": True,
    "tie_word_embeddings": False,
    "num_nextn_predict_layers": 1,
    "torch_dtype": "bfloat16",
}


def tiny_hf() -> dict:
    """The tiny synthetic MiMo checkpoint."""
    return dict(TINY_MIMO_HF)


def real_hf() -> dict:
    """The shipped MiMo-7B-RL ``config.json``."""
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
    return Stack(incumbent_import(hf), reference_table(conventions=MIMO_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model


def sequence():
    """A fresh packed-batch context. Fresh per call: the rope angle table is written into it once
    per forward, and the two sides must each build their own."""
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    return make_sequence_context(pos, cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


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
