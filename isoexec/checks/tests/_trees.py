"""The placed component trees the tree-facing check tests read, and nothing else.

``_fixtures.py`` beside this file is deliberately SYNTHETIC -- four made-up ops, so that a test of
the digest's rules is not also a test of the registry's authoring. This module is the opposite on
purpose: the two ported folders are the only things that can answer "does a real model produce a
complete handshake", and a stand-in tree would answer it about the stand-in.

Everything here is on ``device="meta"``. A composition is a statement about which impl serves which
op at which site; no byte is needed to make it, and ``nn.place`` needs no storage to resolve a slot.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable as ReferenceOpTable

import json
import os

from isoexec.nn import place
from isoexec.nn.component import Component
from isoexec.schema import Axis, Placement

#: A process-group sentinel. These tests never run a collective; a placement only has to CARRY one.
GROUP = object()

#: ``ops/reference.py``'s own leaf plan, so the fixed reduction tree the row-parallel seams build
#: is the one the plain-torch composition was written for.
LEAVES = 8

_MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")

#: The shipped Qwen3.5-35B-A3B ``config.json``, read from the oracle track's fixtures. The TP sweep
#: needs it: the tiny synthetic checkpoint has four GDN key heads and a GDN row has no gather seam,
#: so TP=8 is refused on geometry there and the sweep would stop short of the degree it is about.
REAL_QWEN = os.path.join(_MODELS, "qwen3_5_35b_a3b", "tests", "fixtures", "qwen3_5_35b_a3b_config.json")

#: The MiMo-7B ``config.json`` the incumbent's own tests read.
REAL_MIMO = os.path.join(_MODELS, "mimo_7b", "tests", "config.json")


def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def placement(
    *, tp: int = 1, pp: int = 1, ep: int = 1, cp: int = 1, side: str = "trainer", sp: bool = False
) -> Placement:
    """A ``Placement`` at the degrees under test; every other axis is 1.

    ``etp`` is not a parameter because ``Placement`` does not leave it free: the expert-tensor axis
    IS the tensor axis while EP=1, and collapses to 1 once the experts are spread over EP ranks.
    """
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, 0, GROUP) if tp > 1 else one
    return Placement(
        tp=tp_axis,
        ep=Axis(ep, 0, GROUP) if ep > 1 else one,
        dp=one,
        pp=Axis(pp, 0, GROUP) if pp > 1 else one,
        etp=tp_axis if ep == 1 else one,
        cp=Axis(cp, 0, GROUP) if cp > 1 else one,
        side=side,
        leaves=LEAVES,
        sp=sp,
    )


def resolutions(model) -> list:
    """Every resolved record in a placed tree, flattened out of ``{site: {slot: record}}``.

    Four files walked that nesting by hand to ask four different questions of the same records;
    the walk is here so the QUESTIONS stay in the files and the traversal has one definition.
    """
    from isoexec.nn import resolved_ops

    return [record for slots in resolved_ops(model).values() for record in slots.values()]


def pin_arch(monkeypatch, arch: str) -> str:
    """Pin ``ops/_dispatch.ARCH`` -- the ONE attribute ``ops/table.live_arch`` and
    ``_dispatch.selected`` both read, so nothing can be half pinned.

    No device is touched: a resolution imports a module and builds a closure. Pinning states which
    arm of a test this is rather than hiding the accelerator.
    """
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", arch)
    return arch


def qwen_hf(*, real: bool = False) -> dict:
    """The Qwen3.5 HF dict: the tiny synthetic MoE checkpoint, or the shipped 35B-A3B geometry."""
    if real:
        return _read(REAL_QWEN)
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

    return TINY_MOE_HF


def mimo_hf() -> dict:
    return _read(REAL_MIMO)


def qwen_model(*, real: bool = False):
    """The Qwen3.5 experimental ``Model`` on meta, unplaced."""
    from isoexec.models.qwen3_5_35b_a3b import Model
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf

    return Model(import_hf(qwen_hf(real=real)), device="meta")


def mimo_model():
    """The MiMo-7B experimental ``Model`` on meta, unplaced."""
    from isoexec.models.mimo_7b import Model
    from isoexec.models.mimo_7b.component_config import import_hf

    return Model(import_hf(mimo_hf()), device="meta")


def precision_of(hf: dict, folder: str, variant: str = "bf16_triton") -> dict:
    """``{op_id: ForwardPrecision}`` for this model, from the INCUMBENT folder's published variants.

    The ported folders publish no precision variants of their own yet -- precision is a mapping
    beside the config and its move is a later step of the cutover -- so the host still supplies one,
    and the incumbent folder for the same architecture is where it comes from. The handshake does
    not care which: ``precision`` is a parameter of ``state_for``, and the execution digest hashes
    the mapping it was handed.
    """
    from isoexec.models import precision_for

    importer = {
        "qwen3_5_35b_a3b": "isoexec.models.qwen3_5_35b_a3b.config",
        "mimo_7b": "isoexec.models.mimo_7b",
    }[folder]
    module = __import__(importer, fromlist=["*"])
    return precision_for(module.import_hf(hf), variant)


def complete_engine(engine, trainer) -> object:
    """Fill ``engine``'s adapter-owned slots from ``trainer``'s resolutions, and return it.

    What a real engine adapter does, on a CPU host: an engine model leaves its cache-bearing cores
    and its head's row selection :class:`~isoexec.nn._slots.Unbound` at placement, because those
    carry engine-owned handles a component never creates. The adapter attaches them. Here the
    attached resolutions are the TRAINER's own -- the same plain-torch kernels, arriving with their
    real provenance rather than as bare callables, which is the difference between an adapter and a
    substitution (a bare callable would be recorded ``provider="test"`` and refused).

    A slot whose verb begins ``"nothing does:"`` is left alone: that is the configuration saying the
    slot stays empty for good, and filling it would be inventing an op the model does not run.
    """
    from isoexec.nn import resolved_ops

    source = resolved_ops(trainer)
    for module in engine.modules():
        if not isinstance(module, Component) or module.site is None:
            continue
        for slot, unbound in list(module.slots.unfilled().items()):
            if not unbound.required:
                continue
            resolved = source[module.site][slot]
            if slot == "core" and hasattr(module, "attach_core"):
                module.attach_core(resolved)
            else:
                setattr(module.slots, slot, resolved)
    return engine


def placed_pair(model_factory, *, op_table=None, **kwargs):
    """``(trainer, engine)`` for one model: both placed, the engine's adapter slots attached."""
    op_table = ReferenceOpTable(mode="reference") if op_table is None else op_table
    trainer = model_factory(**kwargs)
    place(trainer, placement(side="trainer"), op_table=op_table)
    engine = model_factory(**kwargs)
    place(engine, placement(side="engine"), op_table=op_table)
    return trainer, complete_engine(engine, trainer)


__all__ = [
    "GROUP",
    "LEAVES",
    "REAL_MIMO",
    "REAL_QWEN",
    "complete_engine",
    "mimo_hf",
    "mimo_model",
    "pin_arch",
    "placed_pair",
    "placement",
    "resolutions",
    "precision_of",
    "qwen_hf",
    "qwen_model",
]
