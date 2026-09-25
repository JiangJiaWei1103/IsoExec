"""Megatron stage-module adapter for the unified model."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
from megatron.core.enums import ModelType
from megatron.core.optimizer import OptimizerConfig
from megatron.core.tensor_parallel import random
from megatron.core.tensor_parallel.random import is_checkpointing
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from megatron.core.utils import make_viewless_tensor
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from ...checks.handshake import attach, state_for
from ...common import OpTable, Stack, build_unified_model
from ...common.stack import positions_from_cu_seqlens
from ...common.vocabulary import LogicalTensor, sub_tensor_table, ties_for
from ...models import precision_for
from ...models.precision import DEFAULT_VARIANT
from ...schema import GDN as GdnSpec
from ...schema import Attn, MLA, ModelConfig, SequenceContext, TieDecl, decoder_rows
from .checkpoint import (
    HostTopology,
    build_sharded_state_dict,
    stamp_param_attributes,
    tie_roles,
)
from .compat import PINNED_CONFIG_FIELDS

logger = logging.getLogger(__name__)

QK_LAYERNORM_COLLISIONS = ("q_layernorm", "k_layernorm")


class HostInstallError(RuntimeError):
    """A refusal at install (never a silent fallback)."""


# Resolved Megatron configuration.


def _attention_row(cfg: ModelConfig) -> Attn | None:
    for mixer, _ in decoder_rows(cfg):
        if isinstance(mixer, Attn):
            return mixer
    return None


def _mlp_dims(cfg: ModelConfig) -> tuple[int, int | None, int | None]:
    """Carrier geometry for dense-prefix/MoE stacks as well as uniform stacks."""
    dense = None
    for _, mlp in decoder_rows(cfg):
        if mlp.is_moe:
            shared = mlp.shared_intermediate or mlp.intermediate_size
            return dense or shared, mlp.num_experts, mlp.intermediate_size
        if dense is None:
            dense = mlp.intermediate_size
    return dense or 4 * cfg.hidden, None, None


def make_transformer_config(
    cfg: ModelConfig, topo: HostTopology, *, carrier_dtype: torch.dtype = torch.bfloat16
) -> TransformerConfig:
    """A REAL, mutable ``TransformerConfig`` carrying the pin table (``compat.PINNED_CONFIG_FIELDS``)
    and the record-table facts the slicing free functions and PP shapes compute from. The loop writes
    its callbacks into it; nothing of mcore's layer code ever reads it."""
    if carrier_dtype not in (torch.bfloat16, torch.float32):
        raise HostInstallError(f"carrier dtype {carrier_dtype} is not bf16/fp32")
    attn = _attention_row(cfg)
    if attn is not None:
        heads, groups, kv_channels = attn.num_q_heads, attn.num_kv_heads, attn.head_dim
    elif any(isinstance(m, MLA) for m, _ in decoder_rows(cfg)):
        mla = next(m for m, _ in decoder_rows(cfg) if isinstance(m, MLA))
        heads, groups, kv_channels = mla.num_q_heads, mla.num_q_heads, mla.head_dim
    else:
        gdn = next(m for m, _ in decoder_rows(cfg) if isinstance(m, GdnSpec))
        heads, groups, kv_channels = gdn.num_value_heads, gdn.num_key_heads, gdn.value_head_dim
    ffn, n_experts, moe_ffn = _mlp_dims(cfg)
    tcfg = TransformerConfig(
        # layer-table facts
        num_layers=len(decoder_rows(cfg)),
        hidden_size=cfg.hidden,
        num_attention_heads=heads,
        num_query_groups=groups,
        kv_channels=kv_channels,
        ffn_hidden_size=ffn,
        num_moe_experts=n_experts,
        moe_ffn_hidden_size=moe_ffn,
        moe_token_dispatcher_type="alltoall",
        layernorm_epsilon=cfg.rms_eps,
        normalization="RMSNorm",
        add_bias_linear=False,
        gated_linear_unit=True,
        bias_activation_fusion=False,
        # topology (PP host-owned; A43 no VPP)
        tensor_model_parallel_size=topo.tp_size,
        pipeline_model_parallel_size=topo.pp_size,
        expert_model_parallel_size=topo.ep_size,
        expert_tensor_parallel_size=topo.etp_size,
        # The live CP degree (1, or 2 on an attention-only model): mcore's own layers never run, but its
        # schedule and DDP read the carrier config beside the ``cp`` / ``dp_cp`` groups.
        context_parallel_size=topo.cp_size,
        virtual_pipeline_model_parallel_size=None,
        # Reject custom pipeline layouts that bypass the explicit stage topology.
        pipeline_model_parallel_layout=None,
        # the pin table
        qk_layernorm=False,
        defer_embedding_wgrad_compute=False,
        distribute_saved_activations=False,
        sequence_parallel=False,
        variable_seq_lengths=True,
        moe_router_enable_expert_bias=False,
        gradient_accumulation_fusion=False,
        bf16=carrier_dtype == torch.bfloat16,
        params_dtype=carrier_dtype,
        pipeline_dtype=carrier_dtype,
        deallocate_pipeline_outputs=True,
        recompute_granularity=None,
        calculate_per_token_loss=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        # Write pinned settings explicitly so upstream default changes cannot alter execution.
        fp8=None,
        fp4=None,
        mtp_num_layers=None,
        overlap_moe_expert_parallel_comm=False,
        # init policy is ours
        perform_initialization=False,
        use_cpu_initialization=False,
    )
    check_pins(tcfg, carrier_dtype=carrier_dtype)
    return tcfg


def check_pins(tcfg: TransformerConfig, *, carrier_dtype: torch.dtype = torch.bfloat16) -> dict[str, object]:
    """Assert every pinned field holds its pinned value on ``tcfg`` (quiet-if-missed -> loud)."""
    dtype_pins = {
        "params_dtype": carrier_dtype,
        "pipeline_dtype": carrier_dtype,
        "bf16": carrier_dtype == torch.bfloat16,
    }
    seen: dict[str, object] = {}
    for name, (value, _why) in PINNED_CONFIG_FIELDS.items():
        if not hasattr(tcfg, name):
            raise HostInstallError(f"pinned config field {name!r} does not exist on this TransformerConfig")
        got = getattr(tcfg, name)
        seen[name] = got
        if name in dtype_pins:
            want = dtype_pins[name]
        elif isinstance(value, str) and value.startswith("<"):
            continue  # record-table derived; checked by construction
        else:
            want = value
        if got != want:
            raise HostInstallError(f"pin violated: config.{name} = {got!r}, pinned {want!r}")
    return seen


def lint_parameter_names(names: Iterable[str]) -> None:
    """The name-collision lint (config-field contract): with ``qk_layernorm`` on, mcore TP-all-reduces
    the grads of any parameter whose name contains ``q_layernorm`` / ``k_layernorm`` -- silent wrong
    grads for an unlucky logical name. The pin is off AND no name may collide."""
    bad = [n for n in names if any(c in n for c in QK_LAYERNORM_COLLISIONS)]
    if bad:
        raise HostInstallError(f"parameter names collide with mcore's qk_layernorm grad routing: {bad[:4]}")


def stage_rows(tcfg: TransformerConfig, topo: HostTopology) -> tuple[int, int]:
    """(offset, count) of the decoder rows this PP stage builds -- mcore's own free functions."""
    n = get_num_layers_to_build(tcfg, vp_stage=None, pp_rank=topo.pp_rank)
    off = get_transformer_layer_offset(tcfg, vp_stage=None, pp_rank=topo.pp_rank)
    return int(off), int(n)


# Native process-group collection.


#: Build only the process-group fields used by the installed Megatron consumers.
PG_COLLECTION_FIELDS: dict[str, str] = {
    # -- the schedule (audit A2) --------------------------------------------------------------
    "tp": "schedules.py:685-686 (loss reduction), param_and_grad_buffer.py:986, optimizer/__init__.py:691",
    "pp": "schedules.py (first/last stage tests), distributed_data_parallel.py:578 (pp_rank -> bucketing)",
    "cp": "schedules.py:1017-1021 (the CP-aware loss denominator)",
    "embd": "finalize_model_grads.py:189-201 (the word-embedding grad all-reduce across PP stages)",
    "pos_embd": "finalize_model_grads.py:262-275 (position-embedding grads; we have none, so None)",
    "dp_cp": "param_and_grad_buffer.py:985 (the grad reduce-scatter), schedules.py:2190-2194",
    # -- DDP + the distributed optimizer (process_groups_config.py:339-449, :505-580) ----------
    "dp": "setup_process_groups_for_{ddp,optimizer} -- required, raises when absent",
    "mp": "optimizer/__init__.py:871 (the clip-grad norm's model-parallel group for dense params)",
    "ep": "setup_process_groups_for_ddp:565-578 (the expert grad buffers)",
    "expt_dp": "setup_process_groups_for_optimizer:361-367 -- required; also the dist-ckpt expert replica axis",
    "tp_ep_pp": "optimizer/__init__.py:871 (the clip-grad norm's model-parallel group for EXPERT params)",
    "intra_dist_opt": "setup_process_groups_for_optimizer:398-404 -- required under use_distributed_optimizer",
}


def mpu_process_groups(*, required: Iterable[str] | None = None):
    """Build this rank's process-group collection from Megatron's live mesh."""
    from megatron.core.process_groups_config import ProcessGroupCollection

    names = list(PG_COLLECTION_FIELDS if required is None else required)
    pgc = ProcessGroupCollection.use_mpu_process_groups(required_pgs=names)
    missing = [n for n in names if not hasattr(pgc, n)]
    if missing:
        raise HostInstallError(
            f"mpu_process_groups: {missing} were requested but the installed megatron-core left them "
            "unset -- mcore raises on a MISSING field and admits an explicitly-None one, so this "
            "would surface as an AttributeError frames deep inside DDP"
        )
    return pgc


def pg_collection_report(pgc) -> dict[str, int | None]:
    """``{field: group size}`` (``None`` where the field is present but empty) -- what a gate or a
    worker log should print to say which communicator each reduction is riding."""
    out: dict[str, int | None] = {}
    for name in PG_COLLECTION_FIELDS:
        if not hasattr(pgc, name):
            raise HostInstallError(f"pg_collection_report: {name!r} is not set on {type(pgc).__name__}")
        g = getattr(pgc, name)
        out[name] = None if g is None else int(g.size())
    return out


# Pipeline stage module.


_SP_NOTES: dict[int, int] = {}


def _note_context_parallel(stage, *, layout, lengths) -> None:
    """The first three forwards of a context-parallel rank, in the log: which tokens it holds."""
    noted = getattr(stage, "_cp_forwards_noted", 0)
    if noted >= 3:
        return
    object.__setattr__(stage, "_cp_forwards_noted", noted + 1)
    import os

    chunks = [int(n) // (2 * layout.cp) for n in lengths]
    print(
        f"[ISOEXEC-CP] pid={os.getpid()} cp_rank={layout.rank} cp={layout.cp} sequences={len(lengths)} "
        f"global_tokens={layout.total} local_tokens={layout.local} chunk_sizes={chunks[:8]} "
        f"first_positions={layout.positions[:8].tolist()} pre_process={stage.pre_process} "
        f"post_process={stage.post_process} layout=gather_full_keep_owned forward={noted + 1}",
        flush=True,
    )


def _note_sequence_parallel(stage, *, T: int, T_stream: int, tp: int, rank: int) -> None:
    """``[ISOEXEC-SP]`` evidence: the first three sequence-parallel forwards of each stage module say
    which chunk of how many packed tokens this rank's residual stream is. The campaign requires one
    such line per TP rank; it is also the first thing to read when an SP run disagrees."""
    n = _SP_NOTES.get(id(stage), 0)
    if n >= 3:
        return
    _SP_NOTES[id(stage)] = n + 1
    import os

    print(
        f"[ISOEXEC-SP] pid={os.getpid()} tp_rank={rank} tp={tp} packed_tokens={T} stream_tokens={T_stream} "
        f"chunk=[{rank * T_stream},{(rank + 1) * T_stream}) pre_process={stage.pre_process} "
        f"post_process={stage.post_process} seams=tp_copy:seq_all_gather,row_parallel:tree_reduce_scatter,"
        f"first_stage_input:seq_scatter forward={n + 1}",
        flush=True,
    )


@dataclass(frozen=True)
class StageSurface:
    """What this stage module needs of the logical model, stated once per model tier.

    ``common.Stack`` and an ``isoexec.nn`` model are the same model expressed in two tiers, and the
    stage module below touches them at exactly seven places: four calls on the forward path and
    three facts about the tensors. The two tiers agree on the four calls' MEANING and disagree about
    three of their names, and they answer the three facts through different doors -- a
    ``ModelConfig`` fold on one side, the modules that registered the parameters on the other. This
    states both, per tier, in one object, so the stage module reads one surface and no line of it
    asks which tier it is on.

    Written as a record of bound callables rather than as an ABC the two tiers implement, because
    ``Stack`` is not ours to change and an ``isoexec.nn`` model is a model folder's own ``nn.Module``
    -- neither can be made to inherit anything, and a base class nobody inherits is an adapter with
    ceremony. :func:`stack_surface` and :func:`component_surface` are the two adapters, and they are
    four lines each.
    """

    #: The carrier ``ModelConfig``: mcore geometry, the state-dict fold, the precision variant.
    #: Both tiers take it from the caller's ``models.config_for(path)``; an ``isoexec.nn`` model's
    #: own ``cfg`` is its family config and is NOT this.
    cfg: ModelConfig
    #: ``{logical FQN: LogicalTensor}`` at GLOBAL shape, over the WHOLE model (not this stage).
    table: Mapping[str, LogicalTensor]
    #: The checkpoint ties -- one Parameter under two names -- as the checkpoint writer needs them.
    ties: tuple[TieDecl, ...]
    #: ``[T] int64 token ids -> [T, H]``, vocabulary-parallel at TP>1.
    embed_input_ids: Callable[[torch.Tensor], torch.Tensor]
    #: The final-norm STAGE alone, applied on the head stage only.
    final_norm: Callable[[torch.Tensor], torch.Tensor]
    #: The RAW head GEMM in the binding's declared out dtype -- never the trimmed fp32 logits.
    head_output: Callable[[torch.Tensor], torch.Tensor]
    #: ``logprobs.log_softmax`` over ``logits / T``, before any restriction a sampler applies.
    log_probs: Callable[..., torch.Tensor]


def stack_surface(unified: Stack) -> StageSurface:
    """The stage surface of a ``common.Stack`` -- the incumbent, whose names this surface took."""
    return StageSurface(
        cfg=unified.cfg,
        table=sub_tensor_table(unified.cfg),
        ties=tuple(ties_for(unified.cfg)),
        embed_input_ids=unified.embed_input_ids,
        final_norm=unified.final_norm,
        head_output=unified.head_output,
        log_probs=unified.compute_logprobs,
    )


def component_surface(model: nn.Module, *, cfg: ModelConfig, inventory) -> StageSurface:
    """The stage surface of an ``isoexec.nn`` model.

    ``inventory`` is the one this model's tensors were read off BEFORE ``nn.place`` and before the
    pipeline cut, which is the only moment it describes the whole model: placement prunes the
    experts other EP ranks own and the cut drops other stages' rows, and the checkpoint writer needs
    the global picture to say where a local shard sits inside it.

    The head is reached as ``lm.head.head_output`` and not as the model's ``compute_logits``. They
    are not the same call: ``compute_logits`` additionally runs ``lm_head_slice``, casts to fp32 and
    trims the padding columns, which is what a scoring caller wants and what this stage does
    itself, one line further on, under the host's ``fp32_output`` policy.
    """
    return StageSurface(
        cfg=cfg,
        table=dict(inventory.tensors),
        ties=tuple(inventory.ties),
        embed_input_ids=model.embed_input_ids,
        final_norm=model.final_norm,
        head_output=model.lm.head.head_output if model.lm.head is not None else _no_head(model),
        log_probs=model.log_probs,
    )


def _no_head(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """The head call of a stage that holds no head: a refusal naming the stage, never ``None``."""

    def refuse(_hidden: torch.Tensor) -> torch.Tensor:
        raise HostInstallError(
            f"{type(model).__name__}: this pipeline stage holds no output head (post_process is False), "
            f"so head_output is not a call it can serve"
        )

    return refuse


class IsoExecModel(MegatronModule):
    """One pipeline stage of the unified model, speaking the mcore stage-module ABI."""

    @property
    def logical_model(self):
        return self.unified

    def __init__(
        self,
        config: TransformerConfig,
        unified: Stack,
        *,
        topo: HostTopology,
        pre_process: bool,
        post_process: bool,
        recompute: bool = False,
        recompute_span: int = 1,
        vp_stage: int | None = None,
        pg_collection: Any = None,
        surface: StageSurface | None = None,
    ) -> None:
        super().__init__(config=config)
        if vp_stage is not None:
            raise HostInstallError("A43: virtual pipeline stages are unsupported in v1")
        if config.pipeline_model_parallel_layout is not None:
            # audit B2. Refused on the CONFIG rather than only pinned in `make_transformer_config`,
            # because the stage module accepts a TransformerConfig from any caller.
            raise HostInstallError(
                "pipeline_model_parallel_layout is set: a custom PP layout makes the stage slice a "
                "function of the parallel_state globals (pipeline_parallel_layer_layout.py:159-160) "
                "instead of HostTopology, which is what `stage_rows` exists to avoid"
            )
        self.model_type = ModelType.encoder_or_decoder
        self.pre_process = bool(pre_process)
        self.post_process = bool(post_process)
        self.vp_stage = None
        self.pg_collection = pg_collection
        self.topo = topo
        self.surface = stack_surface(unified) if surface is None else surface
        self.model_cfg: ModelConfig = self.surface.cfg
        self.input_tensor: torch.Tensor | None = None
        self.last_aux: dict = {}
        self.recompute = bool(recompute)
        self.recompute_span = int(recompute_span)
        self._unified_ref = (unified,)  # tuple: NOT registered as a submodule
        # M7-M-8: set by `install_mtp_embedding_replica` before this constructor runs, so
        # `shared_embedding_or_output_weight()` and `sharded_state_dict` are correct from birth.
        self.mtp_embed_replica = getattr(unified, "mtp_embed_replica", None)
        self.lm = unified.lm
        self.mtp = unified.mtp
        self.hidden_size = int(self.surface.cfg.hidden)
        self.table = self.surface.table
        # A40 -- tied embedding / head from the TieDecls
        roles = tie_roles(self.surface.ties)
        self.share_embeddings_and_output_weights = "lm.embed.weight" in roles and "lm.head.weight" in roles
        if self.share_embeddings_and_output_weights and (self.pre_process != self.post_process):
            raise HostInstallError(
                "A40: a tied embedding/head across PP stages needs a replica allocation on the head stage "
                "(the mcore MTP+tied+PP>1 duplicate-allocation class) -- refused in v1"
            )
        lint_parameter_names(n for n, _ in self.named_parameters())

    # -- ABI ------------------------------------------------------------------------------------------

    @property
    def unified(self) -> Stack:
        return self._unified_ref[0]

    def set_input_tensor(self, input_tensor) -> None:
        """Every schedule (PP=1 included) calls this raising before each forward."""
        if not isinstance(input_tensor, (list, tuple)):
            input_tensor = [input_tensor]
        if len(input_tensor) != 1:
            raise ValueError(f"input_tensor should only be length 1 for a decoder stage, got {len(input_tensor)}")
        self.input_tensor = input_tensor[0]

    def compute_logprobs(
        self, logits_fp32: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0
    ) -> torch.Tensor:
        """Expose the unified model's logprob computation through the stage module."""
        if not self.post_process:
            raise RuntimeError("compute_logprobs is a last-stage operation (no head on this stage)")
        return self.surface.log_probs(logits_fp32, targets, temperature)

    def compute_full_logprobs_for_check(
        self, logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Surface the TP=1 trainer's side-effect-free full-distribution check observation."""
        if not self.post_process:
            raise RuntimeError("compute_full_logprobs_for_check is a last-stage operation (no head on this stage)")
        from ..eager.host import compute_full_logprobs_for_check

        return compute_full_logprobs_for_check(logits_fp32, temperature)

    def compute_full_logprobs_for_check_shard(
        self, logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        """Return this TP rank's full-logprob columns, temperature, and vocabulary bounds."""
        if not self.post_process:
            raise RuntimeError("compute_full_logprobs_for_check_shard is a last-stage operation (no head on this stage)")
        placement = getattr(self.unified, "placement", None)
        tp_size = int(placement.tp.size) if placement is not None else 1
        shard_vocab = int(logits_fp32.shape[1])
        if tp_size == 1:
            rows, temperature_fp32 = self.compute_full_logprobs_for_check(logits_fp32, temperature)
            return rows, temperature_fp32, (0, shard_vocab)
        tp_rank = int(placement.tp.rank)
        start, end = tp_rank * shard_vocab, (tp_rank + 1) * shard_vocab
        from ..eager.host import compute_full_logprobs_for_check_shard

        rows, temperature_fp32 = compute_full_logprobs_for_check_shard(
            logits_fp32, temperature, vocab_start_index=start, vocab_end_index=end, group=placement.tp.group
        )
        return rows, temperature_fp32, (start, end)

    def shared_embedding_or_output_weight(self) -> torch.Tensor | None:
        """Return the weight synchronized by the pipeline embedding group."""
        if self.mtp_embed_replica is not None:
            return self.lm.embed.weight  # the zero-init MTP replica on the head stage (M7-M-8)
        if not self.share_embeddings_and_output_weights:
            return None
        if self.pre_process:
            return self.lm.embed.weight
        return self.lm.head.weight  # the (refused-in-v1) replica on a head-only stage

    def sharded_state_dict(self, prefix: str = "", sharded_offsets=(), metadata=None) -> dict:
        """Build declaration-based checkpoint entries referencing each live local parameter."""
        del metadata  # dp_cp group is derived from the topology, not fetched from parallel_state
        plan = getattr(self.unified, "shard_plan", None)
        return build_sharded_state_dict(
            dict(self.named_parameters()),
            self.table,
            self.topo,
            ties=self.surface.ties,
            # the MTP embedding replica is a replica by POSITION, not by declaration: replica_id
            # (1, 0, dp), which `is_main_replica` rejects, so it is read on load and never written.
            extra_replicas=() if self.mtp_embed_replica is None else (MTP_EMBED_REPLICA,),
            prefix=prefix,
            sharded_offsets=tuple(sharded_offsets),
            shard_plan=plan,
        )

    # -- forward ------------------------------------------------------------------------------------------

    def _sp_scatter_fn(self, placement):
        """``seq_scatter`` for this stage's placement, built once (it closes over the TP group)."""
        fn = getattr(self, "_sp_scatter_cached", None)
        if fn is None:
            from ...ops.collectives.tp_bytes import make_seq_scatter

            fn = make_seq_scatter(placement)
            object.__setattr__(self, "_sp_scatter_cached", fn)
        return fn

    def _sequence_context(self, input_ids: torch.Tensor, packed_seq_params) -> tuple[SequenceContext, int]:
        # Validate packed token IDs only on the first pipeline stage.
        if self.pre_process and (input_ids.dim() != 2 or input_ids.shape[0] != 1):
            raise ValueError(f"the first stage takes [1, T] packed token ids, got {tuple(input_ids.shape)}")
        fmt = getattr(packed_seq_params, "qkv_format", None)
        if fmt != "thd":
            raise ValueError(f"packed_seq_params.qkv_format must be 'thd', got {fmt!r}")
        cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
        if cu is None:
            cu = getattr(packed_seq_params, "cu_seqlens_q", None)
        if cu is None:
            raise ValueError("packed_seq_params carries no cu_seqlens_q(_padded)")
        cu = cu.to(device=input_ids.device, dtype=torch.int32)
        # Compute maximum sequence length once per microbatch, avoiding per-layer device synchronization.
        lengths = (cu[1:] - cu[:-1]).tolist()
        placement = getattr(self.unified, "placement", None)
        cp = int(placement.cp.size) if placement is not None else 1
        if cp > 1:
            return self._context_parallel_sequence_context(input_ids, cu, lengths, placement)
        if self.pre_process:
            T = int(input_ids.shape[1])
            if sum(lengths) != T:
                raise ValueError(f"cu_seqlens end {sum(lengths)} != packed length {T}")
            ids = input_ids[0]
        else:
            # For later stages, derive packed length from sequence boundaries, not the unused token-ID batch.
            T = int(sum(lengths))
            ids = None
        seq = SequenceContext(
            positions=positions_from_cu_seqlens(cu),
            cu_seqlens=cu,
            max_q=max(lengths),
            input_ids=ids,
        )
        return seq, T

    def _context_parallel_sequence_context(self, input_ids, cu, lengths, placement) -> tuple[SequenceContext, int]:
        """Keep global sequence boundaries while selecting this context-parallel rank's tokens and positions."""
        from ...ops.collectives.cp_gather import build_layout, register_layout

        cp, rank = int(placement.cp.size), int(placement.cp.rank)
        total = int(sum(lengths))
        boundaries = [0]
        for n in lengths:  # rebuilt from the lengths already on the host: no second device sync
            boundaries.append(boundaries[-1] + int(n))
        layout = build_layout(boundaries, cp, rank, cu.device)
        if self.pre_process:
            T = int(input_ids.shape[1])
            if T != layout.local:
                raise ValueError(
                    f"cu_seqlens end {total} over cp={cp} is {layout.local} local tokens != packed length {T}"
                )
            ids = input_ids[0]
        else:
            T, ids = layout.local, None  # unpacked ids behind the first stage: never read (see above)
        register_layout(cu, layout)
        _note_context_parallel(self, layout=layout, lengths=lengths)
        seq = SequenceContext(positions=layout.positions, cu_seqlens=cu, max_q=max(lengths), input_ids=ids)
        return seq, T

    def _span_fn(
        self, layers: Sequence[nn.Module], seq: SequenceContext, aux: dict[str, torch.Tensor]
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """The span closure mcore's checkpoint runs twice: the forward (call 1, no grad) writes the
        router aux into ``aux``; the backward's re-forward gets a fresh dict, so it launches the
        identical kernels (``want`` stays True) and nothing is added twice."""
        calls = 0

        def run(h: torch.Tensor) -> torch.Tensor:
            nonlocal calls, aux
            calls += 1
            if not is_checkpointing():
                raise RuntimeError("layer span entered outside tensor_parallel.checkpoint while recompute is on")
            span_aux = aux if calls == 1 else {}
            # CheckpointFunction keeps this closure after backward when a caller
            # retains its outputs. Only the first call needs the shared aux dict.
            aux = None
            for layer in layers:
                h = layer(h, seq, span_aux)
            return h

        return run

    def run_layers(self, h: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        layers = list(self.lm.layers)
        if not (self.recompute and torch.is_grad_enabled()):
            for layer in layers:
                h = layer(h, seq, aux)
            return h
        # recompute: our own layer-span closures under mcore's checkpoint (distribute_saved_activations pinned off)
        span = max(1, self.recompute_span)
        for i in range(0, len(layers), span):
            h = random.checkpoint(self._span_fn(layers[i : i + span], seq, aux), False, h)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context=None,
        packed_seq_params=None,
        extra_block_kwargs: dict | None = None,
        runtime_gather_output: bool | None = None,
        *,
        inference_params=None,
        loss_mask: torch.Tensor | None = None,
        fp32_output: bool | None = None,
    ) -> torch.Tensor:
        """Run the pipeline stage on packed tokens or the previous stage's residual stream."""
        if labels is not None or loss_mask is not None:
            raise NotImplementedError(
                "A39: the loss is composed by the trainer loop from logits / aux, never inside the stage module"
            )
        if inference_context is not None or inference_params is not None:
            raise NotImplementedError("the Megatron host is a trainer host; engines have their own adapters")
        if extra_block_kwargs:
            raise NotImplementedError("no closed kwarg set is smuggled through the stage module (A38)")
        if attention_mask is not None:
            raise ValueError("thd packing carries the mask in cu_seqlens; pass attention_mask=None")
        if packed_seq_params is None:
            raise ValueError(
                "the host takes packed thd inputs (PackedSeqParams); padded [b, s] batches are not accepted"
            )
        del position_ids, runtime_gather_output  # positions are per-sequence from cu_seqlens (the thd rope path)
        seq, T = self._sequence_context(input_ids, packed_seq_params)
        aux: dict[str, torch.Tensor] = {}  # per forward; the router's scores_full land here
        H = self.hidden_size
        # Keep global sequence metadata while the residual stream holds only this SP rank's rows.
        placement = getattr(self.unified, "placement", None)
        sp = bool(getattr(placement, "sp", False))
        T_stream = T
        if sp:
            tp = int(placement.tp.size)
            if T % tp != 0:
                raise ValueError(
                    f"sequence parallelism needs the packed token count to divide tp={tp}, got T={T}; the worker "
                    "pads every packed segment to a multiple of TP (packing_utils.get_packed_seq_align_size)"
                )
            T_stream = T // tp
            _note_sequence_parallel(self, T=T, T_stream=T_stream, tp=tp, rank=int(placement.tp.rank))
        if self.pre_process:
            if decoder_input is not None:
                h = decoder_input.reshape(T, H)  # FULL length by definition, also under SP
            else:
                h = self.surface.embed_input_ids(seq.input_ids)
            if sp:
                # Scatter the first-stage residual stream exactly once, regardless of its input source.
                h = self._sp_scatter_fn(placement)(h)
        else:
            if self.input_tensor is None:
                raise RuntimeError("set_input_tensor was not called before forward on a non-first stage")
            if self.input_tensor.numel() != T_stream * H:
                raise ValueError(
                    f"the previous stage sent {tuple(self.input_tensor.shape)} but this microbatch's cu_seqlens "
                    f"describe a [{T_stream}, {H}] stream (packed T={T}, sp={sp}): the stages disagree about the "
                    "microbatch they are on"
                )
            h = self.input_tensor.view(T_stream, H)  # [s, b=1, h] -> [T_stream, h]: a free view at b=1
        h = self.run_layers(h, seq, aux)
        # Collect auxiliary terms within the stage; checkpointed collection occurs without gradients.
        self.last_aux = aux
        # Execution identity is checked after binding; engagement is checked after a real forward.
        if not self.post_process:
            out = h.view(T_stream, 1, H)
            return make_viewless_tensor(out, requires_grad=True, keep_graph=True)
        h = self.surface.final_norm(h)
        raw = self.surface.head_output(h)  # [T, V] in the head binding's declared out dtype
        logits = raw if fp32_output is False else raw.to(torch.float32)
        return make_viewless_tensor(logits.unsqueeze(0), requires_grad=True, keep_graph=True)


# Trainer operator table.


def megatron_trainer_op_table(cfg: ModelConfig) -> OpTable:
    """Return the eager host's trainer operator table with native autograd support."""
    from ..eager import host as eager_host

    if not eager_host._INSTALLED:
        raise HostInstallError("call runtimes.eager.host.install_trainer_kernels(model_path) first, or pass an OpTable")
    return eager_host.trainer_op_table(cfg)


def require_trainer_kernel_installs() -> None:
    """Refuse a COMPONENT-tier build whose forward would reach kernels this process never installed.

    The incumbent tier gets this refusal for free, from the line above: it cannot be built without
    an ``OpTable``, and the only table this host builds is the one that refuses when
    ``install_trainer_kernels`` has not run. The component tier consults no table -- ``nn.place`` is
    its one resolution walk -- so that refusal simply stopped happening, and what took its place was
    ``conv.short`` refusing MID-FORWARD, after the checkpoint is resident and the optimizer is
    built. Same requirement, same process-wide install, stated where the incumbent states it.

    IT REFUSES AND DOES NOT INSTALL, deliberately, for two reasons:

    * ``install_trainer_kernels`` is the ONE per-process install point (``ops/_dispatch``,
      ``runtimes/eager/__init__``), and half of what it does is ``setdefault`` the production flag
      set that import-time readers -- the fla shim, the GDN kernels -- have ALREADY read by the time
      a caller has constructed the ``isoexec.nn`` model it hands to this host. Installing here would
      apply that env too late to some of its readers and silently compose a different model than the
      launcher asked for, which is the one class of defect this system exists to make impossible.
    * A build function that acquires process-wide side effects makes the install point two.

    Scoped to a real accelerator by :func:`~isoexec.core.arch.is_accelerator_arch`, read off the
    attribute ``nn.place`` itself resolves against (``ops/_dispatch.ARCH``, see ``nn/_resolve``).
    On the non-accelerator arch nothing is selected, nothing is rebound, and
    ``install_trainer_kernels`` itself refuses -- so a reference-composition build pinned to that
    arch owes nothing, exactly as the incumbent tier's ``table=reference_table()`` owes nothing.
    """
    from ...core.arch import is_accelerator_arch
    from ...ops import _dispatch
    from ..eager import host as eager_host

    if eager_host._INSTALLED or not is_accelerator_arch(_dispatch.ARCH):
        return
    raise HostInstallError(
        f"component_model= on arch {_dispatch.ARCH!r}: this process has not run "
        "runtimes.eager.host.install_trainer_kernels(model_path), so the kernels the placed tree "
        "resolves are bound under impl ids nothing installed and the forward would refuse mid-run "
        "(conv.short first). Call it -- or api.register('megatron', model=<checkpoint dir>) -- "
        "before building. The incumbent tier is refused the same way, by megatron_trainer_op_table."
    )


def _nccl_channel_caps(placement) -> dict[str, int]:
    """Return communicator channel limits for the resolved mesh."""
    if placement is None:
        return {}
    from ...ops.collectives.nccl_channels import channel_plan

    plan = channel_plan(placement.tp.size, placement.ep.size, placement.pp.size, placement.dp.size)
    return {group: int(row["max_ctas"]) for group, row in plan.items()}


# Build, shard, load, and annotate the stage.


def _slice_stage(unified: Stack, offset: int, count: int, pre_process: bool, post_process: bool) -> None:
    """This host's spelling of the host-neutral cut (``runtimes/parallel.slice_stage``): the same
    function slices an engine pipeline stage, so the two sides cannot disagree about what a stage holds."""
    from ..parallel import ShardError, StageRows, slice_stage

    try:
        slice_stage(unified, StageRows(range(offset, offset + count), bool(pre_process), bool(post_process)))
    except ShardError as exc:
        raise HostInstallError(str(exc)) from exc


#: Create the head-stage MTP embedding replica for both tied and untied models.
MTP_EMBED_REPLICA = "lm.embed.weight"


def needs_mtp_embedding_replica(cfg: ModelConfig, *, pp_size: int, pre_process: bool) -> bool:
    """Does THIS stage carry the MTP embedding replica? See :data:`MTP_EMBED_REPLICA`."""
    return bool(cfg.mtp) and pp_size > 1 and not pre_process


def install_mtp_embedding_replica(unified: Stack, placement, device, *, trainable: bool) -> torch.Tensor:
    """Allocate the zero-initialized replica on this stage and return its weight."""
    from ...common.stack import _Embed
    from ..parallel import shard_plan

    if unified.lm.embed is not None:
        raise HostInstallError("the MTP embedding replica is already installed on this stage")
    spec = shard_plan(unified.cfg, placement, sub_tensor_table(unified.cfg))[MTP_EMBED_REPLICA]
    embed = _Embed(spec.local_shape[0], spec.local_shape[1], device)
    with torch.no_grad():
        embed.weight.zero_()
    embed.weight.requires_grad_(bool(trainable))
    unified.lm.embed = embed
    return embed.weight


def install_component_mtp_embedding_replica(
    model: nn.Module, placement, device, *, trainable: bool, table: Mapping[str, LogicalTensor]
) -> torch.Tensor:
    """:func:`install_mtp_embedding_replica` for an ``isoexec.nn`` model.

    The replica is a real :class:`~isoexec.nn.Embedding` and it is PLACED, not merely allocated: it
    lives at ``lm.embed`` on the head stage, mcore's embedding-group all-reduce writes the owner's
    bytes into it, and the MTP row that reads it reads it through the same vocabulary-parallel seam
    the first stage's embedding uses. An unplaced module there would resolve no ``embed.lookup`` and
    refuse mid-forward at a site the peer comparison reports as installed.
    """
    from ...nn import Embedding, place
    from ..parallel import plan_tensors

    if model.lm.embed is not None:
        raise HostInstallError("the MTP embedding replica is already installed on this stage")
    row = table[MTP_EMBED_REPLICA]
    spec = plan_tensors({MTP_EMBED_REPLICA: row}, placement, row_kinds={}, expert_counts={})[MTP_EMBED_REPLICA]
    embed = Embedding(vocab=row.shape[0], hidden=row.shape[1], device="meta")
    place(embed, placement, prefix="lm.embed")
    # Allocated ZEROED and directly on the device, exactly as `install_mtp_embedding_replica` does:
    # the replica's whole initial value is zero (the embedding-group SUM below is what writes the
    # owner's bytes into it), so there is no meta stage to materialize and this is not a build path
    # that could lose an expert-packing hook it has no experts for.
    embed._parameters["weight"] = nn.Parameter(
        torch.zeros(spec.local_shape, dtype=embed.weight.dtype, device=device), requires_grad=bool(trainable)
    )
    model.lm.embed = embed
    return embed.weight


def sync_mtp_embedding_replica(weight: torch.Tensor, embd_group) -> bool:
    """mcore's own init step (``language_module.py:294-297``): SUM over the embedding group, whose
    members are the pipeline-first stage (holding the real bytes) and the head/MTP stage (holding
    zeros), so the sum leaves both holding the owner's bytes. Returns whether it ran."""
    if embd_group is None or torch.distributed.get_world_size(embd_group) <= 1:
        return False
    if torch.distributed.get_rank() not in torch.distributed.get_process_group_ranks(embd_group):
        return False
    with torch.no_grad():
        torch.distributed.all_reduce(weight.data, group=embd_group)
    return True


def _build_megatron_host_model(
    cfg: ModelConfig,
    *,
    weights: str | Mapping[str, torch.Tensor],
    device,
    topo: HostTopology | None = None,
    pre_process: bool | None = None,
    post_process: bool | None = None,
    recompute: bool = False,
    recompute_span: int = 1,
    table: OpTable | None = None,
    micro_batch_size: int = 1,
    pg_collection: Any = None,
    vp_stage: int | None = None,
    carrier_dtype: torch.dtype = torch.bfloat16,
    freeze_mtp: bool = True,
    placement=None,
    precision_variant: str = DEFAULT_VARIANT,
    scoring: str = "contracted",
    checks: bool = True,
    component_model: nn.Module | None = None,
) -> IsoExecModel:
    """Build, shard, load, and annotate this rank's Megatron pipeline stage.

    ``component_model`` selects the MODEL TIER and nothing else. Left ``None``, this builds the
    incumbent ``common.Stack`` from ``cfg`` and an ``OpTable``. Given an UNPLACED, meta-constructed
    ``isoexec.nn`` model -- a model folder's own ``nn.Module``, e.g.
    ``models.qwen3_5_35b_experimental.Model(family_cfg)`` -- this shards and places THAT instead,
    and the stage module, the mcore carrier config, the checkpoint writer, the DDP wrap and the
    optimizer see the same surface either way (:class:`StageSurface`).

    ``cfg`` is still required on the component path and is not redundant with the model. It is the
    CARRIER config: ``make_transformer_config`` derives the ``TransformerConfig`` mcore's schedule
    and DDP read from it, ``stage_rows`` cuts the pipeline by it, and ``precision_for`` resolves the
    published variant against it. What it no longer does on that path is say what the model IS --
    the tensors, their axes and the resolved ops are read off the tree.

    ``table`` is unused on the component path and refused rather than ignored: the component tier
    resolves through ``nn.place``, and an ``OpTable`` handed in beside it would be a composition
    nothing consults, silently.
    """
    if component_model is not None and table is not None:
        raise HostInstallError(
            "component_model= and table= name two compositions: the component tier resolves every op "
            "through nn.place (the one resolution walk) and consults no OpTable, so a table passed "
            "beside it would be ignored rather than honoured"
        )
    if component_model is not None:
        # First, before the carrier config and long before the checkpoint: the incumbent tier's
        # `megatron_trainer_op_table` refusal, stated for a tier that builds no table.
        require_trainer_kernel_installs()
    if micro_batch_size != 1:
        raise HostInstallError(
            f"micro_batch_size={micro_batch_size}: the [s, b, h] <-> [T, h] flatten is a free view only at b=1"
        )
    if vp_stage is not None:
        raise HostInstallError("A43: VPP is unsupported in v1")
    if topo is None:
        topo = HostTopology.from_placement(placement) if placement is not None else HostTopology()
    if topo.etp_size > 1:
        raise HostInstallError(
            "ETP>1: expert-TENSOR parallelism is not wired through the host build in v1 "
            "(shard() also refuses it together with EP>1: a 2-D expert grid Placement carries no handle for)"
        )
    if topo.ep_size > 1 and placement is None:
        raise HostInstallError(
            "EP>1 needs the live schema.Placement: the token-owner all-to-all addresses a rank by "
            "`global expert id // (E/ep)` and therefore needs the EP group handle and this rank's EP rank"
        )
    if topo.tp_size > 1 and placement is None:
        raise HostInstallError("TP>1 needs the live schema.Placement (tp group handle) for shard()")
    if topo.ep_size > 1 and _mlp_dims(cfg)[1] is None:
        # Reject EP for dense models before constructing Megatron configuration.
        raise HostInstallError(
            "expert parallelism (ep>1) on a DENSE checkpoint: this model declares no MoE experts, so "
            "there is nothing for EP to partition. Run it at expert_model_parallel_size=1."
        )
    if placement is not None and (placement.tp.size, placement.tp.rank) != (topo.tp_size, topo.tp_rank):
        raise HostInstallError(
            f"placement.tp ({placement.tp.size}, rank {placement.tp.rank}) disagrees with the HostTopology "
            f"({topo.tp_size}, rank {topo.tp_rank})"
        )
    if placement is not None and (placement.pp.size, placement.pp.rank) != (topo.pp_size, topo.pp_rank):
        raise HostInstallError(
            f"placement.pp ({placement.pp.size}, rank {placement.pp.rank}) disagrees with the HostTopology "
            f"({topo.pp_size}, rank {topo.pp_rank}); the stage rows are planned from the placement"
        )
    if placement is not None and (placement.cp.size, placement.cp.rank) != (topo.cp_size, topo.cp_rank):
        raise HostInstallError(
            f"placement.cp ({placement.cp.size}, rank {placement.cp.rank}) disagrees with the HostTopology "
            f"({topo.cp_size}, rank {topo.cp_rank}); build the topology with HostTopology.from_placement"
        )
    if placement is not None and bool(getattr(placement, "sp", False)) != bool(topo.sp):
        # Require placement and gradient topology to agree on SP, preventing missing or duplicate norm sums.
        raise HostInstallError(
            f"placement.sp={bool(getattr(placement, 'sp', False))} disagrees with HostTopology.sp={bool(topo.sp)}; "
            "sequence parallelism must be stated identically to the forward and to the gradient stamping "
            "(build the topology with HostTopology.from_placement)"
        )
    pre = topo.pp_rank == 0 if pre_process is None else bool(pre_process)
    post = topo.pp_rank == topo.pp_size - 1 if post_process is None else bool(post_process)
    tcfg = make_transformer_config(cfg, topo, carrier_dtype=carrier_dtype)
    offset, count = stage_rows(tcfg, topo)

    from ..parallel import ShardError, StageRows, shard, shard_component, trivial_placement

    live = placement if placement is not None else trivial_placement(side="trainer")
    rows = StageRows(range(offset, offset + count), pre, post)
    if component_model is None:
        if table is None:
            table = megatron_trainer_op_table(cfg)
        unified = build_unified_model(cfg, table)  # meta, full logical shapes, zero bytes
        _slice_stage(unified, offset, count, pre, post)
        # Use the same build and sharding path at every placement.
        unified = shard(unified, live, device=device, weights=weights, stage_rows=rows)
        surface = stack_surface(unified)
        config_snapshot = None
    else:
        from ...checks.config import config_snapshot as _snapshot
        from ...nn import inventory as _inventory

        # Both are taken of the WHOLE meta tree, before `shard_component` places and cuts it:
        # placement prunes the experts other EP ranks own and the cut drops the other stages' rows,
        # so either read afterwards would describe this rank's model rather than the model.
        config_snapshot = _snapshot(component_model)
        whole = _inventory(component_model)
        try:
            unified = shard_component(component_model, live, device=device, weights=weights, stage_rows=rows)
        except ShardError as exc:
            raise HostInstallError(str(exc)) from exc
        surface = component_surface(unified, cfg=cfg, inventory=whole)
    unified.load_report = {k: v for k, v in unified.shard_report.items() if k != "ignored_hf_keys"}
    if freeze_mtp:
        # Freeze unused MTP rows so DDP does not wait for gradients they cannot produce.
        for n, p in unified.named_parameters():
            if n.startswith("mtp."):
                p.requires_grad_(False)
    # Match the MTP embedding replica's trainability to the MTP rows.
    replicas: tuple[str, ...] = ()
    if bool(cfg.mtp) and topo.pp_size > 1:
        holds_replica = needs_mtp_embedding_replica(cfg, pp_size=topo.pp_size, pre_process=pre)
        if holds_replica:
            if component_model is None:
                w = install_mtp_embedding_replica(unified, live, device, trainable=not freeze_mtp)
            else:
                w = install_component_mtp_embedding_replica(
                    unified, live, device, trainable=not freeze_mtp, table=surface.table
                )
            replicas = (MTP_EMBED_REPLICA,)
        else:
            w = unified.lm.embed.weight  # the OWNER, on the pipeline-first stage
        # Both the embedding owner and replica must enter the initialization collective.
        embd = getattr(pg_collection, "embd", None) if pg_collection is not None else None
        # False means nothing copied the owner's bytes into the replica -- no embedding group was
        # supplied, or this rank is not in it. Recorded rather than assumed.
        reduced = sync_mtp_embedding_replica(w, embd)
        # Only the replica stage owns replica metadata; the owner still joins synchronization.
        unified.mtp_embed_replica = (
            {
                "installed": True,
                "trainable": bool(w.requires_grad),
                "local_shape": tuple(w.shape),
                "init_all_reduced": reduced,
            }
            if holds_replica
            else None
        )
        unified.mtp_embed_group = {"role": "replica" if holds_replica else "owner", "init_all_reduced": reduced}
    model = IsoExecModel(
        tcfg,
        unified,
        topo=topo,
        pre_process=pre,
        post_process=post,
        recompute=recompute,
        recompute_span=recompute_span,
        pg_collection=pg_collection,
        surface=surface,
    )
    model.param_attributes = stamp_param_attributes(
        dict(model.named_parameters()), model.table, topo, ties=surface.ties, extra_replicas=replicas
    )
    model.load_report = unified.load_report
    model.stage = {"offset": offset, "count": count, "pre_process": pre, "post_process": post}
    # Attach checks after sharding and rebinding have resolved the final operator table.
    if checks:
        # The two forms of `state_for`, one per tier: a composition READ off an assembled OpTable,
        # or one read off the placed tree beside the snapshot taken before it was placed. They fold
        # to the same records and therefore to the same execution digest; what differs is where the
        # composition was read, and a call that named both would describe two models.
        composition = (
            dict(cfg=cfg, table=model.unified.ops)
            if component_model is None
            else dict(model=model.unified, config=config_snapshot)
        )
        attach(
            model,
            state_for(
                host="megatron",
                **composition,
                precision=precision_for(cfg, precision_variant),
                scoring=scoring,
                placement=placement,
                nccl_channels=_nccl_channel_caps(placement),
                precision_variant=precision_variant,
                qualifying_topology=_topology_qualifying_declared(),
            ),
        )
    return model


def _topology_qualifying_declared() -> bool:
    """``ISOEXEC_TOPOLOGY_QUALIFYING=1``: this run is a qualification run (``checks/topology.QUALIFYING``).
    Read by the HOST and handed to the check as an argument -- ``checks/`` never reads the environment."""
    import os

    return os.environ.get("ISOEXEC_TOPOLOGY_QUALIFYING", "0") == "1"


# Megatron DDP and optimizer integration.


#: Unregister unowned experts so every DDP bucket parameter can produce a gradient.
OVERLAP_GRAD_REDUCE_EP_PRECONDITION = (
    "overlap_grad_reduce=True at EP>1 needed the zero-extent expert parameters gone (audit B5). "
    "shard_meta() no longer registers non-owned experts, so the precondition holds; the default "
    "stays off at EP>1 until a gate has run a full EP>1 optimizer step with it on."
)


def default_ddp_config(*, ep_size: int = 1, **overrides):
    """mcore's DDP config with the host's pins."""
    from megatron.core.distributed import DistributedDataParallelConfig

    if ep_size < 1:
        raise ValueError(f"ep_size={ep_size}")
    kw = dict(
        use_distributed_optimizer=True,
        overlap_grad_reduce=ep_size == 1,
        overlap_param_gather=False,
        # Use Megatron's standard DDP defaults where no host constraint overrides them.
        check_for_nan_in_grad=False,
    )
    kw.update(overrides)
    return DistributedDataParallelConfig(**kw)


def default_optimizer_config(*, carrier_dtype: torch.dtype = torch.bfloat16, **overrides):
    from megatron.core.optimizer import OptimizerConfig

    kw = dict(
        optimizer="adam",
        lr=1e-5,
        min_lr=0.0,
        weight_decay=0.0,
        clip_grad=1.0,
        bf16=carrier_dtype == torch.bfloat16,
        params_dtype=carrier_dtype,
        use_distributed_optimizer=True,
    )
    kw.update(overrides)
    return OptimizerConfig(**kw)


def dtype_uniform_param_group_overrides(optimizer_config: "OptimizerConfig") -> dict:
    """Keep FP32 parameters in separate optimizer groups without changing hyperparameters."""
    from megatron.core.optimizer import get_standard_config_overrides
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamPredicate
    from megatron.core.optimizer_param_scheduler import ParamGroupOverride

    overrides = dict(get_standard_config_overrides(optimizer_config))
    fp32_key = ParamKey(predicate=ParamPredicate(name="fp32_held", fn=lambda p: p.dtype == torch.float32))
    overrides[fp32_key] = ParamGroupOverride(lr_mult=1.0)
    return overrides


@contextlib.contextmanager
def leaf_fp32_optimizer_shards(enabled: bool):
    """Keep optimizer FP32 shards as leaf tensors during optimizer construction."""
    if not enabled:
        yield []
        return
    from megatron.core import tensor_parallel
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    original = DistributedOptimizer.__dict__["_build_model_and_main_param_groups"]
    repaired: list[tuple[int, ...]] = []

    def patched(cls, gbuf_ranges, param_gbuf_map, opt_group_ranges, config):
        out = original.__func__(cls, gbuf_ranges, param_gbuf_map, opt_group_ranges, config)
        shard_fp32_groups = out[3]
        swap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for group in shard_fp32_groups:
            for i, shard in enumerate(group):
                if shard is None or shard.is_leaf:
                    continue
                leaf = shard.detach()
                tensor_parallel.copy_tensor_model_parallel_attributes(leaf, shard)
                if hasattr(shard, "shared"):
                    leaf.shared = shard.shared
                swap[id(shard)] = (shard, leaf)
                group[i] = leaf
                repaired.append(tuple(shard.shape))
        for group_range in opt_group_ranges:
            params = group_range["orig_group"]["params"]
            for i, p in enumerate(params):
                hit = swap.get(id(p))
                if hit is not None and hit[0] is p:
                    params[i] = hit[1]
        return out

    DistributedOptimizer._build_model_and_main_param_groups = classmethod(patched)
    try:
        yield repaired
    finally:
        DistributedOptimizer._build_model_and_main_param_groups = original


def check_optimizer_config(optimizer_config: "OptimizerConfig", *, checkpoint: bool = False) -> None:
    """Refuse the unqualified checkpoint paths in the pinned mcore 0.19.0 optimizer."""
    from ...checks import Refusal

    if checkpoint and optimizer_config.use_precision_aware_optimizer:
        raise Refusal(
            "optimizer.use_precision_aware_optimizer: distributed checkpoint export is unqualified on "
            "pinned mcore 0.19.0; optimizer steps use dtype-grouped gradient kernels"
        )
    if checkpoint and optimizer_config.optimizer_cpu_offload:
        raise Refusal(
            "optimizer.optimizer_cpu_offload: distributed checkpoint export is unsupported on pinned "
            "mcore 0.19.0 (hybrid_optimizer.param_to_fp32_param KeyError); see V4-STATUS.md production defects"
        )


def wrap_ddp_and_optimizer(
    model: IsoExecModel,
    *,
    ddp_config=None,
    optimizer_config=None,
    pg_collection: Any = None,
    use_gloo_process_groups: bool = False,
):
    """Wrap the stage in native Megatron DDP and optimizer objects, then install training callbacks."""
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.optimizer import get_megatron_optimizer

    opt_cfg = optimizer_config or default_optimizer_config(carrier_dtype=model.config.params_dtype)
    check_optimizer_config(opt_cfg)
    if opt_cfg.use_precision_aware_optimizer:
        from .grad_kernels import install_mixed_dtype_grad_kernels

        install_mixed_dtype_grad_kernels()
    ddp_config = ddp_config or default_ddp_config(ep_size=model.topo.ep_size)
    # Expert parallelism no longer leaves unused zero-extent parameters in DDP buckets.
    for p in model.parameters():
        if p.data._base is not None:
            raise HostInstallError("A41: a parameter is a view before the DDP wrap; DDP asserts dense non-view storage")
    ddp = DistributedDataParallel(model.config, ddp_config, model, pg_collection=pg_collection)
    # CPU optimizer offload reconstructs shard groups and therefore checks FP32 leaf tensors.
    with leaf_fp32_optimizer_shards(opt_cfg.optimizer_cpu_offload) as repaired:
        optimizer = get_megatron_optimizer(
            opt_cfg,
            [ddp],
            config_overrides=dtype_uniform_param_group_overrides(opt_cfg),
            use_gloo_process_groups=use_gloo_process_groups,
            pg_collection=pg_collection,
        )
    optimizer.isoexec_leaf_repaired_fp32_shards = list(repaired)
    cfg = model.config
    # Preserve the host gradient-finalization callback when SkyRL wraps the model.
    cfg.isoexec_enabled = True
    cfg.grad_scale_func = optimizer.scale_loss
    cfg.no_sync_func = ddp.no_sync
    cfg.grad_sync_func = None
    cfg.param_sync_func = None
    cfg.finalize_model_grads_func = make_finalize_model_grads(model)
    cfg.timers = None
    return ddp, optimizer


def make_finalize_model_grads(model: IsoExecModel):
    """Reduce declared replicated-parameter gradients before Megatron's normal finalization."""
    from megatron.core.distributed import finalize_model_grads

    placement = getattr(model.unified, "placement", None)
    group = placement.tp.group if placement is not None and placement.tp.size > 1 else None
    # Reduce MTP embedding gradients even when embeddings are untied.
    embd = getattr(model.pg_collection, "embd", None) if model.pg_collection is not None else None
    replica = model.shared_embedding_or_output_weight() if model.mtp_embed_replica is not None else None
    if replica is not None and replica.requires_grad and embd is not None and torch.distributed.is_initialized():
        replica_grad_group = embd if torch.distributed.get_world_size(embd) > 1 else None
    else:
        replica_grad_group = None
    if group is None and replica_grad_group is None:
        return finalize_model_grads
    params = [p for _, p in model.named_parameters() if p.requires_grad and getattr(p, "reduce_grad_over_tp", False)]

    def _tp_sum() -> None:
        # Coalesce gradients by dtype and device before the TP sum.
        by_kind: dict[tuple[torch.dtype, torch.device], list[torch.Tensor]] = {}
        for p in params:
            g = getattr(p, "main_grad", None)
            if g is None:
                g = p.grad
            if g is not None:
                by_kind.setdefault((g.dtype, g.device), []).append(g)
        for grads in by_kind.values():
            if len(grads) == 1:
                torch.distributed.all_reduce(grads[0], group=group)
                continue
            flat = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(flat, group=group)
            for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
                # copy_ into the ORIGINAL buffer, never rebind: `main_grad` is a view into the DDP
                # flat grad buffer that finish_grad_sync has just reduce-scattered.
                g.copy_(synced)

    def _embd_sum() -> None:
        # Reduce the existing gradient buffer in place; do not detach it from DDP storage.
        g = getattr(replica, "main_grad", None)
        if g is None:
            g = replica.grad
        if g is not None:
            torch.distributed.all_reduce(g, group=replica_grad_group)

    def finalize(model_chunks, num_tokens=None, **kw):
        out = finalize_model_grads(model_chunks, num_tokens, **kw)
        if replica_grad_group is not None:
            _embd_sum()
        if group is not None:
            _tp_sum()
        return out

    finalize.reduce_grad_over_tp_params = len(params)
    finalize.mtp_embed_replica_reduced = replica_grad_group is not None
    return finalize


# Participation and gradient ownership checks.


class ParticipationMonitor:
    """Records which trainable parameters produced a gradient in the last backward (A42: under
    ``overlap_grad_reduce`` DDP's grad-ready counts need EVERY trainable parameter to produce one every
    microbatch, zero-token experts included)."""

    def __init__(self, module: nn.Module) -> None:
        self.names: list[str] = []
        self.seen: set[str] = set()
        self._handles = []
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            self.names.append(name)
            self._handles.append(p.register_post_accumulate_grad_hook(self._mark(name)))

    def _mark(self, name: str):
        def hook(_param):
            self.seen.add(name)

        return hook

    def reset(self) -> None:
        self.seen.clear()

    def missing(self) -> list[str]:
        return sorted(set(self.names) - self.seen)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def rng_tracker_initialized() -> bool:
    """The host PROCESS must have seeded mcore's CUDA RNG tracker (``model_parallel_cuda_manual_seed``)
    before any recompute: ``CheckpointFunction`` snapshots its states."""
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    try:
        return bool(get_cuda_rng_tracker().get_states())
    except Exception:  # noqa: BLE001 -- "not initialized" surfaces as an exception in some versions
        return False


__all__ = [
    "HostInstallError",
    "make_transformer_config",
    "check_pins",
    "lint_parameter_names",
    "stage_rows",
    "MTP_EMBED_REPLICA",
    "StageSurface",
    "stack_surface",
    "component_surface",
    "needs_mtp_embedding_replica",
    "install_mtp_embedding_replica",
    "install_component_mtp_embedding_replica",
    "sync_mtp_embedding_replica",
    "PG_COLLECTION_FIELDS",
    "mpu_process_groups",
    "pg_collection_report",
    "IsoExecModel",
    "OVERLAP_GRAD_REDUCE_EP_PRECONDITION",
    "default_ddp_config",
    "default_optimizer_config",
    "dtype_uniform_param_group_overrides",
    "leaf_fp32_optimizer_shards",
    "wrap_ddp_and_optimizer",
    "megatron_trainer_op_table",
    "require_trainer_kernel_installs",
    "ParticipationMonitor",
    "rng_tracker_initialized",
]
