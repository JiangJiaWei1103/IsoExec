"""``Stack``: embed -> blocks -> final_norm, with ``compute_logits`` SEPARATE (design 00 section 2.2,
A25). ``build_unified_model(cfg, table)`` constructs it on ``torch.device("meta")`` at full logical
shapes; ``named_parameters()`` are exactly the logical FQNs of ``vocabulary.py`` (checked at
construction).

Ops the stack itself calls: ``embed.lookup``, ``norms.rms.final``, ``logprobs.head``,
``logprobs.log_softmax``, ``logprobs.lm_head_slice``; every block resolves its own. ``bind(table)``
re-resolves the whole tree -- ``shard()`` calls it once the placement's collectives are in the table.
``forward(h, seq, aux)`` threads the trainer's aux dict (or ``None`` on an engine) through the blocks.

MTP rows (v1): their parameters are built (so weights load and sync) but ``forward`` does not run
them -- the oracle drops MTP; ``mtp_hidden`` is None.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..schema import (
    ModelConfig,
    Row,
    SequenceContext,
    decoder_rows,
    layer_ns,
    mtp_depths,
    mtp_rows,
    n_decoder,
    validate_config,
)
from .bindings import TP_COPY, OpTable, identity, require
from .block import Block, _NormParam
from .context import register_pytrees
from .norms import check_convention
from .rope import ensure_rope_freqs, stack_rope_tables
from .vocabulary import sub_tensor_table, torch_dtype

STACK_OPS = ("embed.lookup", "norms.rms.final", "logprobs.head", "logprobs.log_softmax", "logprobs.lm_head_slice")


@dataclass(eq=False)
class ForwardOutput:
    """What ``Stack.forward`` returns. ``aux`` is the trainer's side-output dict (router scores),
    written only when the caller threaded one in; ``telemetry`` is no-grad and uncontracted."""

    hidden: "torch.Tensor"
    aux: "dict[str, torch.Tensor]"
    telemetry: "dict[str, torch.Tensor]"
    mtp_hidden: "torch.Tensor | None" = None


class _Embed(nn.Module):
    def __init__(self, vocab: int, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=torch_dtype("bf16"), device=device))


class _Head(nn.Module):
    def __init__(self, vocab: int, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=torch_dtype("bf16"), device=device))


class _Proj(nn.Module):
    def __init__(self, out: int, inp: int, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out, inp, dtype=torch_dtype("bf16"), device=device))


class _MtpRow(nn.Module):
    """``mtp.{d}.{enorm,hnorm,proj,final_norm}`` + ``mtp.{d}.layers.*`` (one row)."""

    def __init__(
        self, cfg: ModelConfig, layer: Row, index: int, d: int, table: OpTable, device: torch.device | str
    ) -> None:
        super().__init__()
        h = cfg.hidden
        self.enorm = _NormParam(h, device)
        self.hnorm = _NormParam(h, device)
        self.proj = _Proj(h, 2 * h, device)
        self.layers = Block(cfg, layer, index, f"mtp.{d}.layers", table, device)
        self.final_norm = _NormParam(h, device)


class _LM(nn.Module):
    def __init__(self, cfg: ModelConfig, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.embed = _Embed(cfg.padded_vocab, cfg.hidden, device)
        self.layers = nn.ModuleList(
            Block(cfg, layer, i, layer_ns(cfg, i), table, device) for i, layer in enumerate(decoder_rows(cfg))
        )
        self.final_norm = _NormParam(cfg.hidden, device)
        self.head = None if cfg.tied_head else _Head(cfg.padded_vocab, cfg.hidden, device)


class Stack(nn.Module):
    """The RUNTIME-FACING surface over a ``ModelConfig``: embed / forward / compute_logits /
    compute_logprobs / positions_fn. What a host needs in order to PLAN is not here --
    ``schema.kinds.regions(cfg, prof)``, ``spans(cfg, prof)`` and ``common.state.state_specs(cfg)``
    answer before a model exists (A47)."""

    def __init__(self, cfg: ModelConfig, table: OpTable, *, device: torch.device | str) -> None:
        super().__init__()
        validate_config(cfg)
        if not isinstance(table, OpTable):
            raise TypeError(f"the unified model takes an OpTable, got {type(table).__name__}")
        self.cfg, self.eps = cfg, cfg.rms_eps
        # The ONE rope angle table this model's softmax rows share (None for a model with no softmax
        # row). Resolved here, at build, so a config whose rows disagreed REFUSES rather than
        # silently recomputing per row -- see common/rope.py::stack_rope_tables.
        self.rope_tables = stack_rope_tables(cfg)
        self.lm = _LM(cfg, table, device)
        self.mtp = nn.ModuleList()
        n = n_decoder(cfg)
        for d in mtp_depths(cfg):  # higher depths ALIAS mtp.0.* when weights are shared (A29)
            self.mtp.append(_MtpRow(cfg, mtp_rows(cfg)[d], n + d, d, table, device))
        self._bind_stack(table)
        expected = sub_tensor_table(cfg)
        got = {n: tuple(p.shape) for n, p in self.named_parameters()}
        if set(got) != set(expected):
            missing, extra = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))
            raise RuntimeError(
                f"logical parameter names drifted from the vocabulary: missing={missing[:5]} extra={extra[:5]}"
            )

    def _bind_stack(self, table: OpTable) -> None:
        self.ops = table
        # The head GEMM is COLUMN-parallel over the (padded) vocab, so this rank's dx w.r.t. the
        # final hidden state is one term of a sum over the vocab blocks. ``identity`` at TP=1 and on
        # engines; a placement installs the fixed-tree SUM backward.
        self.tp_copy = table[TP_COPY].fn if TP_COPY in table else identity
        self.embed_fn = require(table, "embed.lookup", "lm.embed")
        check_convention(table, "norms.rms.final", self.cfg.norm)
        self.final_norm_fn = require(table, "norms.rms.final", "lm.final_norm")
        self.head_fn = require(table, "logprobs.head", "lm.head")
        self.log_softmax_fn = require(table, "logprobs.log_softmax", "lm.log_softmax")
        self.lm_head_slice_fn = require(table, "logprobs.lm_head_slice", "lm.lm_head_slice")

    def blocks(self) -> list[Block]:
        """Every decoder block then every MTP row's block -- the deterministic fold order."""
        return [*self.lm.layers, *(row.layers for row in self.mtp)]

    def bind(self, table: OpTable) -> None:
        """Re-resolve every op of the whole tree from ``table``. ``shard()`` calls this when the
        placement's collectives (``collectives.row_parallel``, the vocab-parallel embed, the EP / ETP
        expert wires) are installed; an engine host binds its paged twins AFTER it."""
        self._bind_stack(table)
        for block in self.blocks():
            block.bind(table)

    # -- the host-facing surface ------------------------------------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_fn(input_ids, self.lm.embed.weight)

    def embed_multimodal(self, pixel_values, grid_thw):
        raise NotImplementedError("text-only v1: multimodal=None")

    def forward(
        self, inputs_embeds: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> ForwardOutput:
        h = inputs_embeds
        # The forward's rope angle table, computed ONCE here and carried on ``seq`` (mutating the
        # field once per forward is the documented contract -- schema/sequence.py). A host that
        # drives the layer loop itself instead of calling this method gets the same table from the
        # first ``Attention.forward``; both go through ``ensure_rope_freqs``.
        if self.rope_tables is not None:
            ensure_rope_freqs(seq, self.rope_tables)
        for layer in self.lm.layers:
            h = layer(h, seq, aux)
        h = self.final_norm_fn(h, self.lm.final_norm.weight, self.eps)
        return ForwardOutput(hidden=h, aux=aux if aux is not None else {}, telemetry={}, mtp_hidden=None)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[rows, vocab]`` fp32 logits over the rows the CALLER hands in: the head GEMM in the
        binding's declared out dtype (the trainer's bf16 head under SCORING_LOGITS_BF16 / fp32
        elsewhere), upcast to fp32 (frozen region out, A36), with the padding columns dropped.

        Row selection is the caller's, not this method's (design section 3.1): vLLM slices the sampled
        rows with its own ``logits_indices`` before it calls, SGLang's ``LogitsProcessor`` prunes
        before it calls, and a trainer hands in every row. ``logprobs.lm_head_slice`` is the
        registered NAME of that site-asymmetry -- ``identity`` on the trainer, ``sampled_rows`` on an
        engine -- and both impls are pure functions of ``hidden``; neither has ever read a
        ``SequenceContext``, which is why the argument is gone."""
        h = self.lm_head_slice_fn(hidden)
        return self.trim_to_vocab(self.head_output(h).to(torch.float32))

    def trim_to_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        """Drop the head's padding columns: ``compute_logits`` returns ``vocab`` columns, never
        ``padded_vocab``.

        The head is built at ``padded_vocab`` rows so its GEMM has a friendly width and so a TP group
        divides it evenly; the rows beyond ``vocab`` are not tokens. Leaving them in would put them in
        the softmax normalizer of every logprob, which is why the two engine hosts used to rewrite the
        CONFIG (``COMPARE_AT_UNPADDED_VOCAB``) to build an unpadded head instead. Truncating here says
        the same thing once, at the boundary that owns it, and does it identically on every host.

        No shipped config is padded (248320 and 2048 are both multiples of 128), so this is the
        identity today and moves no bits."""
        v = self.cfg.vocab
        return logits if logits.shape[-1] == v else logits[..., :v]

    def head_output(self, hidden: torch.Tensor, *, replicated_tokens: bool = False) -> torch.Tensor:
        """Raw head GEMM; an SP engine's sampler already hands it globally selected token rows."""
        w = self.lm.head.weight if self.lm.head is not None else self.lm.embed.weight
        return self.head_fn(hidden if replicated_tokens else self.tp_copy(hidden), w)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        """The stack's ``final_norm`` stage alone (a pipeline-stage host that iterates ``lm.layers``
        itself applies it only on the last stage; ``forward`` composes it identically)."""
        return self.final_norm_fn(h, self.lm.final_norm.weight, self.eps)

    def compute_logprobs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """``logprobs.log_softmax`` on ``logits / T`` BEFORE any truncation (A25).

        The divide itself is ``temperature_divide`` -- see there for why the Python-scalar form is a
        different number from the one both engines' samplers produce."""
        return self.log_softmax_fn(logits_fp32, targets, temperature)

    def positions_fn(self, token_ids, grid_thw=None) -> torch.Tensor:
        """Text positions for one sequence, a rectangular batch or packed tensor segments."""
        return positions_fn(token_ids, grid_thw)

    def describe(self) -> dict:
        """``{"stack": {op id: impl id}, "layers": {ns: Block.describe()}}`` (report material)."""
        return {
            "stack": {op: self.ops[op].impl_id for op in STACK_OPS},
            "layers": {layer.ns: layer.describe() for layer in self.lm.layers},
        }


def temperature_divide(logits_fp32: torch.Tensor, temperature: float) -> torch.Tensor:
    """``logits / T`` the way BOTH engines' samplers do it: by a float32 TENSOR, never a Python float.

    torch lowers ``tensor / <python float>`` to a multiply by the reciprocal and ``tensor / <tensor>`` to
    a true divide, and the two are NOT bitwise equal -- ~1 in 10 fp32 logits differs by one ULP. The
    engines both divide by a ``[B, 1]`` float32 tensor (SGLang ``sampler.py:220``
    ``logits.div_(sampling_info.temperatures)``, built at ``sampling_batch_info.py:94`` with
    ``dtype=torch.float``; vLLM ``Sampler.apply_temperature`` -> ``logits.div_(temp)``), so a trainer that
    divides by the Python float disagrees with the rollout at every temperature except 1.0 -- which is
    exactly the temperature every gate ran at, so nothing saw it until ``gate_sglang_engine``'s temperature
    case (M7-S3). A 0-dim CUDA float32 tensor is bitwise-equal to the engines' ``[B, 1]`` broadcast:
    elementwise division does not depend on the divisor's shape, only on its being a tensor.

    T == 1.0 short-circuits: both forms are the identity there, and returning the input keeps its storage.
    """
    if temperature == 1.0:
        return logits_fp32
    return logits_fp32 / torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)


def _positions_for_lengths(lengths, device) -> torch.Tensor:
    # Packed positions retain the original CPU construction and one transfer to the input device.
    pieces = [torch.arange(n, dtype=torch.int64, device="cpu") for n in lengths]
    if not pieces:
        return torch.empty((0,), dtype=torch.int64, device=device)
    positions = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return positions.to(device=device)


def positions_fn(token_ids, grid_thw=None) -> torch.Tensor:
    """Pure text positions, flattened in sequence order; input token values are unchanged.

    A one-dimensional tensor is one sequence; a two-dimensional tensor is a rectangular batch.
    A tuple/list of one-dimensional tensors represents an explicitly packed ragged batch.
    """
    if grid_thw is not None:
        raise ValueError("grid_thw: visual token markers are not declared; pass explicit [3,T] SequenceContext.positions")
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim not in (1, 2):
            raise ValueError(f"token_ids: expected one or two dimensions, got {token_ids.ndim}")
        lengths = (token_ids.numel(),) if token_ids.ndim == 1 else (token_ids.shape[1],) * token_ids.shape[0]
        return _positions_for_lengths(lengths, token_ids.device)
    if not isinstance(token_ids, (tuple, list)) or not token_ids:
        raise ValueError("token_ids: expected a tensor or a non-empty sequence of packed tensor segments")
    if any(not isinstance(ids, torch.Tensor) or ids.ndim != 1 for ids in token_ids):
        raise ValueError("token_ids: packed segments must be one-dimensional tensors")
    device = token_ids[0].device
    if any(ids.device != device for ids in token_ids):
        raise ValueError("token_ids: packed segments must share a device")
    return _positions_for_lengths((ids.numel() for ids in token_ids), device)


def positions_for_packed(position_fn, token_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Use the public pure function with explicit segments from this batch's sequence context."""
    cu = cu_seqlens.to(device="cpu").tolist()
    if not cu or cu[0] != 0 or cu[-1] != token_ids.numel() or any(b < a for a, b in zip(cu, cu[1:])):
        raise ValueError("cu_seqlens: expected nondecreasing offsets from zero through token_ids.numel()")
    lengths = [b - a for a, b in zip(cu, cu[1:])]
    return position_fn(token_ids.split(lengths))


def positions_from_cu_seqlens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Packed host adapter when sequence boundaries are available before token tensors."""
    cu = cu_seqlens.to(device="cpu").tolist()
    return _positions_for_lengths((b - a for a, b in zip(cu, cu[1:])), cu_seqlens.device)


def build_unified_model(cfg: ModelConfig, table: OpTable) -> Stack:
    """Construct on the meta device: full logical shapes, zero bytes, no rank/placement."""
    register_pytrees()
    return Stack(cfg, table, device=torch.device("meta"))


__all__ = [
    "ForwardOutput",
    "Stack",
    "build_unified_model",
    "positions_from_cu_seqlens",
    "positions_for_packed",
    "positions_fn",
    "temperature_divide",
]
