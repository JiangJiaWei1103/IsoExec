"""``Block``: one decoder row -- the two residual seams around its mixer and its MLP (design 00
section 2.2, R7/R8).

For ``h [T, H]`` it computes::

    h = residual_add(h, mixer(rms_norm(h, pre_attn_norm, eps), seq))
    h = residual_add(h, mlp(rms_norm(h, pre_mlp_norm, eps), seq, aux))

Ops: ``norms.rms.pre_attn``, ``residual.add.attn``, ``norms.rms.pre_mlp``, ``residual.add.mlp``. Each
seam is the SAME aten graph as ``h + f(norm(h))`` cast back to the residual dtype -- one bf16 round at
the add, the MoE's fp32 combine rounded by ``residual.add.mlp`` (``tests/test_seam_r8_cpu.py``).

``trace`` is a debug hook a harness may set (``trace(name, tensor)`` for ``attn.pre_norm``,
``attn.sublayer``, ``mlp.pre_norm``, ``mlp.sublayer``, ``out``); ``None`` in production, and the forward
is unchanged by it: the hook only OBSERVES the tensors the ops produce.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from isoexec.schema import GDN as GdnSpec
from isoexec.schema import Attn, MLA, ModelConfig, Row, SequenceContext
from isoexec.schema import Mlp as MlpSpec
from .attention import Attention
from isoexec.tests.incumbent.bindings import OpTable, require
from .gdn import GDN
from .mlp import Mlp
from .moe.layer import MoE
from .norms import check_convention
from isoexec.schema import torch_dtype


class _NormParam(nn.Module):
    def __init__(self, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden, dtype=torch_dtype("bf16"), device=device))


def build_mixer(
    cfg: ModelConfig, mixer: Attn | GdnSpec, ns: str, table: OpTable, device: torch.device | str
) -> nn.Module:
    """The module that executes one row's mixer."""
    if isinstance(mixer, Attn):
        return Attention(cfg, mixer, ns, table, device)
    if isinstance(mixer, GdnSpec):
        return GDN(cfg, mixer, ns, table, device)
    if isinstance(mixer, MLA):
        from .mla import LatentAttention
        return LatentAttention(cfg, mixer, ns, table, device)
    raise NotImplementedError(f"{ns}: mixer {type(mixer).__name__} is not in v1")


def build_mlp(cfg: ModelConfig, mlp: MlpSpec, ns: str, table: OpTable, device: torch.device | str) -> nn.Module:
    """The module that executes one row's MLP: a mixture when it has experts, dense otherwise."""
    if not isinstance(mlp, MlpSpec):
        raise NotImplementedError(f"{ns}: mlp {type(mlp).__name__} is not in v1")
    return MoE(cfg, mlp, ns, table, device) if mlp.is_moe else Mlp(cfg, mlp, ns, table, device)


class Block(nn.Module):
    """Parameters: ``<ns>.pre_attn_norm.weight``, ``<ns>.mixer.*``, ``<ns>.pre_mlp_norm.weight``,
    ``<ns>.mlp.*`` -- the module attribute names ARE the logical FQN segments. ``index`` is the row's
    global position in the layer table; ``ns`` its FQN namespace."""

    def __init__(
        self, cfg: ModelConfig, layer: Row, index: int, ns: str, table: OpTable, device: torch.device | str
    ) -> None:
        super().__init__()
        mixer, mlp = layer
        self.ns, self.index = ns, index
        self.eps, self.norm_kind = cfg.rms_eps, cfg.norm
        hidden = cfg.hidden
        self.mixer = build_mixer(cfg, mixer, ns, table, device)
        self.mlp = build_mlp(cfg, mlp, ns, table, device)
        self.pre_attn_norm = _NormParam(hidden, device)
        self.pre_mlp_norm = _NormParam(hidden, device)
        self.trace = None
        self._bind_seams(table)

    def _bind_seams(self, table: OpTable) -> None:
        self.ops = table
        check_convention(table, "norms.rms.pre_attn", self.norm_kind)
        self.pre_attn_norm_fn = require(table, "norms.rms.pre_attn", f"{self.ns}.seam_attn.pre_norm")
        self.residual_add_attn = require(table, "residual.add.attn", f"{self.ns}.seam_attn.residual")
        check_convention(table, "norms.rms.pre_mlp", self.norm_kind)
        self.pre_mlp_norm_fn = require(table, "norms.rms.pre_mlp", f"{self.ns}.seam_mlp.pre_norm")
        self.residual_add_mlp = require(table, "residual.add.mlp", f"{self.ns}.seam_mlp.residual")

    def bind(self, table: OpTable) -> None:
        """Resolve the seam ops and re-bind the mixer and the MLP against ``table``."""
        self._bind_seams(table)
        self.mixer.bind(table)
        self.mlp.bind(table)

    def forward(
        self, h: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        trace = self.trace
        n = self.pre_attn_norm_fn(h, self.pre_attn_norm.weight, self.eps)
        if trace is not None:
            trace("attn.pre_norm", n)
        y = self.mixer(n, seq)
        if trace is not None:
            trace("attn.sublayer", y)
        h = self.residual_add_attn(h, y)
        n = self.pre_mlp_norm_fn(h, self.pre_mlp_norm.weight, self.eps)
        if trace is not None:
            trace("mlp.pre_norm", n)
        y = self.mlp(n, seq, aux)
        if trace is not None:
            trace("mlp.sublayer", y)
        h = self.residual_add_mlp(h, y)
        if trace is not None:
            trace("out", h)
        return h

    def describe(self) -> dict:
        """The seams' and sublayers' ``{op id: impl id}`` (report material)."""
        return {
            "mixer": self.mixer.describe(),
            "seam_attn": {
                "norms.rms.pre_attn": self.ops["norms.rms.pre_attn"].impl_id,
                "residual.add.attn": self.ops["residual.add.attn"].impl_id,
            },
            "mlp": self.mlp.describe(),
            "seam_mlp": {
                "norms.rms.pre_mlp": self.ops["norms.rms.pre_mlp"].impl_id,
                "residual.add.mlp": self.ops["residual.add.mlp"].impl_id,
            },
        }


__all__ = ["Block", "build_mixer", "build_mlp"]
