"""What every proof in this folder is written against: the two configs, one placement walk, one
spelling of "are these bits equal", and one statement of the gamma convention GLM holds.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
tiny synthetic checkpoint the incumbent's own GLM suite ships, and the released
``zai-org/GLM-4.7-Flash`` ``config.json``. Each is read twice -- once by this folder's importer into
a :class:`~isoexec.models.glm4_7_flash_experimental.config.GLMConfig`, once by the incumbent's into
a ``ModelConfig`` -- and a case that drifted into comparing two different models would have to make
both importers drift the same way.

THE TINY DICT IS IMPORTED, NOT COPIED
=====================================

``isoexec/models/tests/test_glm4_7_flash.py::HF`` is where this repo already states what a small
GLM checkpoint is, and two other suites already import it
(``runtimes/sglang/tests/test_mla_cpu.py`` writes it out as a ``config.json``). Restating it here
would be a second statement that can disagree with the first about a routing flag or a head width,
and the one thing a parity fixture must not do is describe a model the oracle is not running.

THE REAL CONFIG IS COMMITTED
============================

``fixtures/glm4_7_flash_config.json`` is the released checkpoint's own ``config.json``, byte for
byte. Unlike MiMo and Qwen3.5, GLM had no committed real config anywhere in the tree -- its suites
ran on the tiny synthetic only, and the real file lived outside the workspace. The decisive
inventory and mapping proofs are about the SHIPPED geometry (47 rows, 2048 wide, 64 experts,
154880 vocabulary), so the file is here; it is 1 KB and it runs on meta.

THE PLAIN-``rms`` CONVENTION
============================

GLM's decoder norms and its two MLA latent norms hold gamma itself
(``config.py::NORM == "rms"``), and NOTHING in this folder states what that means arithmetically.
``ops/reference.py`` states one implementation per gamma convention under each ``norms.*`` op id,
and each tier reaches it through the door that tier already had: the component tier through the
convention it constructs its ``isoexec.nn.RMSNorm`` and its MLA mixer with, which
``isoexec.nn.resolve`` SELECTS on; the incumbent through ``reference_table(conventions=...)``,
because a caller handed a flat ``OpTable`` has no selector. :data:`GLM_NORM_CONVENTIONS` is the one
place this folder says which convention GLM holds, and it is a name, not arithmetic.
"""

from __future__ import annotations

import itertools
import json
import os

import torch

from isoexec.schema import make_sequence_context
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.glm4_7_flash.config import config_from_hf as incumbent_import
from isoexec.models.glm4_7_flash_experimental import Model, import_hf
from isoexec.models.tests.test_glm4_7_flash import HF as TINY_GLM_HF
from isoexec.nn import place
from isoexec.ops.reference import reference_table
from isoexec.schema import Axis, Placement

#: A handle sentinel. These proofs never run a collective; a placement only has to CARRY a group.
GROUP = object()

#: The released GLM-4.7-Flash ``config.json``, committed beside these tests. See the module docstring.
REAL_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "glm4_7_flash_config.json")

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)

#: The three decoder norm sites, and the convention GLM holds their gammas in. This is what the
#: incumbent's table is BUILT with -- ``ops/reference.py``'s own selection argument, reaching the
#: same entries ``isoexec.nn.resolve`` selects out of when the component tier places the model.
#: ``norms.mla``, which the latent norms run, states ``rms`` as its only convention, so it needs no
#: entry here and the MLA mixer asks for the same word through the same door.
PLAIN_RMS_OPS: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
GLM_NORM_CONVENTIONS: dict[str, str] = {op: "rms" for op in PLAIN_RMS_OPS}


def tiny_hf() -> dict:
    """The incumbent suite's tiny GLM: 2 rows (1 dense, 1 MoE), 4 experts top-2, one shared."""
    return dict(TINY_GLM_HF)


def real_hf() -> dict:
    """The released GLM-4.7-Flash ``config.json``."""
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
    return Stack(incumbent_import(hf), reference_table(conventions=GLM_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model


def sequence():
    """A fresh packed-batch context. Fresh per call: the rope angle table is written into it once
    per forward, and the two sides must each build their own.

    1-D positions: GLM's rope is text-only and has no MRoPE section, so there are no three rows to
    select between -- unlike the Qwen3.5 families, whose fixtures hand a ``[3, T]`` table.
    """
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    return make_sequence_context(pos, cu, max_q=max(b - a for a, b in itertools.pairwise(CU_SEQLENS)))


def mirror_weights(left: torch.nn.Module, right: torch.nn.Module, *, seed: int, scales=None) -> None:
    """Fill both models with the SAME values, matched by NAME, checking the sets line up first.

    Parameters AND synced buffers, because GLM has a row that is one on each side: the router's
    correction bias is a zero-grad parameter on the incumbent and a synced buffer on the component
    (``weights.py`` sharp edge 2). It steers the top-k SELECTION, so a case that left it at its
    zeroed initial value on one side and filled it on the other would route different experts and
    fail for a reason that has nothing to do with the port; one that left it zero on BOTH would
    pass while never exercising the bias at all.
    """
    scales = scales or {}
    lhs = {**dict(left.named_parameters()), **dict(left.named_buffers())}
    rhs = {**dict(right.named_parameters()), **dict(right.named_buffers())}
    assert set(lhs) == set(rhs), f"tensor names differ: {sorted(set(lhs) ^ set(rhs))[:8]}"
    gen = torch.Generator().manual_seed(seed)
    for name in sorted(lhs):  # ONE fixed order, so the generator draws the same stream on both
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
