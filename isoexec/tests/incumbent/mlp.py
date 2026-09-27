"""``Mlp``: the dense gated MLP as one module with a written-out forward (design 00 section 2.2).

For ``x [T, H]`` it computes ``row_parallel(act(mm(x, gate_w), mm(x, up_w)), down_w)`` -- two fc1
GEMMs (gate, up: distinct census shapes from the shared expert's packed fc1), the activation, and
the row-parallel fc2. Ops: ``mm``, ``mlp.act``, ``collectives.row_parallel`` (``mm`` when unbound).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from isoexec.schema import Mlp as MlpSpec
from isoexec.schema import ModelConfig, SequenceContext
from isoexec.tests.incumbent.bindings import TP_COPY, OpTable, identity, require
from .linear import row_parallel_fn
from isoexec.schema import dense_vocabulary, torch_dtype


class Mlp(nn.Module):
    """Parameters ``gate, up, down`` under ``<ns>.mlp.``, allocated on ``device`` at full logical shape."""

    def __init__(self, cfg: ModelConfig, spec: MlpSpec, ns: str, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.spec, self.ns = spec, ns
        for t in dense_vocabulary(ns, spec, cfg.hidden):
            role = t.name[len(ns) + len(".mlp.") :]
            self.register_parameter(role, nn.Parameter(torch.empty(t.shape, dtype=torch_dtype(t.dtype), device=device)))
        self.bind(table)

    def bind(self, table: OpTable) -> None:
        """Resolve every op this module calls from ``table``."""
        site = f"{self.ns}.mlp"
        self.ops = table
        self.mm = require(table, "mm", f"{site}.fc1")
        self.act = require(table, "mlp.act", f"{site}.act")
        self.row_parallel = row_parallel_fn(table)
        # gate and up are COLUMN-parallel: one tp_copy for both, so autograd accumulates the two
        # partial dx before the single backward tree. ``identity`` at TP=1 and on engines.
        self.tp_copy = table[TP_COPY].fn if TP_COPY in table else identity

    def forward(
        self, x: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """``seq`` and ``aux`` are the Block's uniform sublayer arguments: a dense MLP is
        position-independent and writes no aux entry, so it reads neither."""
        xc = self.tp_copy(x)
        g = self.mm(xc, self.gate)
        u = self.mm(xc, self.up)
        return self.row_parallel(self.act(g, u), self.down)

    def describe(self) -> dict[str, str]:
        """``{op id: impl id}`` of the ops this module resolved (report material)."""
        out = {"mm": self.ops["mm"].impl_id, "mlp.act": self.ops["mlp.act"].impl_id}
        if "collectives.row_parallel" in self.ops:
            out["collectives.row_parallel"] = self.ops["collectives.row_parallel"].impl_id
        if TP_COPY in self.ops:
            out[TP_COPY] = self.ops[TP_COPY].impl_id
        return out


__all__ = ["Mlp"]
