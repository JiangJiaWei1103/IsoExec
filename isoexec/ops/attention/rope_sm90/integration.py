"""OpTable bindings for rope_sm90, selected on both hosts by ``ops/_dispatch`` (arch ``sm90``).

The recipe (rope_sm90 v1) is a different function from ``rope.apply:eager/fused`` and
``norms.qk:eager_zero_centered``, so the trainer and the engine must switch together: both hosts'
table builders call ``bind_arch_impls``, which reaches :func:`bind` here.

What :func:`bind` installs:

* a model with q/k norm (Qwen3.5/3.6): ``norms.qk`` -> ``sm90_qk_norm_rope_v1``, which OWNS
  ``rope.apply`` (the kernel computes both ops, and is declared on both). REMOVING the standalone
  ``rope.apply`` entry is how this package claims the whole q/k-norm + rope stage:
  ``common/rope.qk_rope_stage`` builds the mixer's one stage callable out of whichever rope ops the
  table still binds, so an absent ``rope.apply`` resolves to this fused signature
  ``fn(q, k, wq, wk, eps, seq=, rotary=, spec=)`` and a present one to norm-then-rope. The claim is
  the table's shape, not a flag the mixer reads off ``owns`` (that field stays digest metadata and
  digest material).
* otherwise (MiMo, GLM MLA): ``rope.apply`` -> ``sm90_table_v1``. The callable reads
  ``seq.positions`` and ignores ``freqs`` (``positions_only``), and accepts ``input_pairs="interleaved"``
  so ``common/mla.py`` can hand it the raw MLA views instead of gathering them (the output is always in
  rotate-half order, the order the MLA core and its cache already use).

The cos/sin table is model state, not per-forward state: one table per (device, theta, rotary_dim,
MRoPE sections), built on first use and sized by ``ISOEXEC_ROPE_SM90_MAX_POSITIONS`` (default 262144; a
position outside it is a device assert). The capacity never changes bits.
"""

from __future__ import annotations

import os
from typing import Any

import torch


MAX_POSITIONS_FLAG = "ISOEXEC_ROPE_SM90_MAX_POSITIONS"
ROPE_IMPL = "sm90_table_v1"
QK_IMPL = "sm90_qk_norm_rope_v1"


def max_positions() -> int:
    return int(os.environ.get(MAX_POSITIONS_FLAG, "262144"))


class _TableSet:
    """Tables keyed by constants and device; filled on first use (construction-scoped, not per forward)."""

    def __init__(self) -> None:
        self._tables: dict[tuple, Any] = {}

    def resident_tensors(self):
        return {repr(key): value.table for key, value in self._tables.items()}

    def get(self, device, theta: float, rotary_dim: int, sections=None, interleaved: bool = False):
        key = (device, float(theta), int(rotary_dim), tuple(sections) if sections else None, bool(interleaved))
        tab = self._tables.get(key)
        if tab is None:
            from .ops import build_table

            tab = build_table(float(theta), int(rotary_dim), max_positions(), device, mrope_section=sections,
                              mrope_interleaved=bool(interleaved))
            self._tables[key] = tab
        return tab


def _rope_constants(cfg):
    """(theta, rotary_dim, mrope_section, mrope_interleaved) shared by the model's rope rows."""
    from ....schema import MLA, Attn

    keys = set()
    for mixer, _ in cfg.layers:
        if isinstance(mixer, Attn):
            keys.add((float(mixer.rope_theta), int(mixer.rotary_dim), mixer.mrope_section, bool(mixer.mrope_interleaved)))
        elif isinstance(mixer, MLA):
            keys.add((float(mixer.rope_theta), int(mixer.rotary_dim), None, False))
    if len(keys) > 1:
        raise ValueError(f"rope_sm90: rows disagree on rope constants {sorted(keys, key=repr)}")
    return keys.pop() if keys else None


def rope_apply(cfg):
    """``rope.apply`` callable for ``cfg`` (signature of ``core/bindings.py`` plus ``input_pairs``)."""
    return rope_apply_for(_rope_constants(cfg))


def rope_apply_for(constants):
    """The same callable, built from the rope CONSTANTS rather than from a whole ``ModelConfig``.

    ``bind`` holds a config and folds it to ``(theta, rotary_dim, mrope_section, mrope_interleaved)``
    with :func:`_rope_constants`; ``ops/attention/resolve.py`` holds one component's own four values
    and has no config to fold. Both reach the same closure, so the table path and the tree path
    cannot build two different kernels for one op id.
    """
    from .ops import rope

    tables = _TableSet()

    def apply(q, k, freqs=None, *, style: str, rotary_dim: int, seq=None, input_pairs: str | None = None):
        if style != "neox":
            raise ValueError(f"rope_sm90 rope.apply binds rotate-half rows only, got style={style!r}")
        if constants is None or rotary_dim != constants[1]:
            raise ValueError(f"rope_sm90: rotary_dim {rotary_dim} does not match the model constants {constants}")
        theta, rot, sections, inter = constants
        tab = tables.get(q.device, theta, rot, sections, inter)
        pairs = input_pairs or "neox"
        if pairs == "neox" and not torch.is_grad_enabled() and not q.requires_grad and not k.requires_grad:
            # Engine / scoring forward: q and k are this layer's own projection views and nothing else
            # reads them un-rotated, so rotate in place (same bits; no allocation, no pass-through copy).
            try:
                return rope(q, k, seq.positions, tab, style="neox", inplace=True)
            except ValueError:  # operands on odd element offsets: out of place
                pass
        return rope(q, k, seq.positions, tab, style=pairs, out_style="neox")

    apply.resident_tensors = tables.resident_tensors
    apply.positions_only = True
    apply.accepts_interleaved_pairs = True
    return apply


def qk_norm_rope(cfg=None):
    """``norms.qk`` fused callable: ``fn(q, k, wq, wk, eps, *, seq, rotary, spec) -> (q, k)``.

    ``cfg`` is accepted and unread. The kernel's constants arrive per call, on ``rotary`` and
    ``spec``, so there is nothing for a config to fix at bind time -- which is why
    ``ops/norms/resolve.py`` can build the identical closure with no config in hand.
    """
    del cfg
    from .ops import qk_norm_rope as op

    tables = _TableSet()
    zero_centered = True  # bind() refuses rows whose q/k norm is not zero-centred

    def fused(q, k, wq, wk, eps, *, seq, rotary, spec):
        if rotary.style != "neox":
            raise ValueError(f"rope_sm90 q/k norm + rope binds rotate-half rows only, got {rotary.style!r}")
        tab = tables.get(q.device, rotary.theta, rotary.rotary_dim, spec.mrope_section, spec.mrope_interleaved)
        return op(q, k, wq, wk, seq.positions, tab, eps, zero_centered=zero_centered)

    fused.resident_tensors = tables.resident_tensors
    fused.fused_qk_norm_rope = True
    return fused


def bind(entries: dict, cfg) -> None:
    """Rebind the rope / q-k-norm entries of a host table IN PLACE (call through ``ops/_dispatch``).

    THE TREE PATH IS ``ops/attention/resolve.py`` for ``rope.apply`` and ``ops/norms/resolve.py`` for the fused
    ``norms.qk``, each answering for the op id its own family owns. This retagger and that resolver make ONE statement about the same
    selected package, which is why both read the impl id from the module constant above rather than
    spelling it twice: they cannot name different kernels for one op without that constant changing
    under both. ``bind`` stays for as long as a host assembles an ``OpTable`` (``runtimes/*/``) and
    goes with the host tables in migration step 8 (``docs/nn-component-api.md`` section 9); a placed
    ``isoexec.nn`` tree never reaches it.
    """
    from ....core.bindings import OpBinding
    from ....schema import Attn

    qk_rows = [m for m, _ in cfg.layers if isinstance(m, Attn) and m.qk_norm is not None]
    if qk_rows and "norms.qk" in entries:
        if any(m.qk_norm != "rms_zero_centered" for m in qk_rows):
            raise ValueError("rope_sm90: only zero-centred q/k norm rows are bound")
        entries["norms.qk"] = OpBinding(
            qk_norm_rope(cfg),
            QK_IMPL,
            owns={"rope.apply": QK_IMPL},
            pins={"convention": "rms_zero_centered"},
        )
        entries.pop("rope.apply", None)
        return
    if "rope.apply" in entries:
        entries["rope.apply"] = OpBinding(rope_apply(cfg), ROPE_IMPL)


__all__ = [
    "MAX_POSITIONS_FLAG",
    "QK_IMPL",
    "ROPE_IMPL",
    "bind",
    "max_positions",
    "qk_norm_rope",
    "rope_apply",
    "rope_apply_for",
]
