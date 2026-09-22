"""Megatron HOST for the unified model at STAGE-MODULE altitude (design 04 section 3; rulings A38-A43
and the config-field contract; A4 / A26 / A29 retained inside A38).

``IsoExecModel(MegatronModule)`` implements the ABI every mcore model implements --
``set_input_tensor``, ``model_type``, a real mutable ``config``, ``pre_process`` / ``post_process`` /
``vp_stage`` / ``pg_collection``, ``share_embeddings_and_output_weights`` +
``shared_embedding_or_output_weight()``, ``sharded_state_dict`` -- with OUR layers inside and
mcore's schedules / DDP / distributed optimizer / dist-checkpointing ABOVE it. Nothing of mcore runs
inside the module: our ``Block``s are called with a ``SequenceContext`` built ONCE per
microbatch; the ``[s, b=1, h] <-> [T, h]`` view happens once at the module boundary
(``micro_batch_size > 1`` refused at install); the stage output leaves through
``make_viewless_tensor``; PP slicing reuses mcore's two free functions; recompute wraps our own
layer-span closures via ``tensor_parallel.checkpoint`` with ``is_checkpointing()`` asserting the
``trainer_recompute`` case.

The host never uses ``megatron/training.get_model`` / ``Float16Module``: it owns model setup and
dtype policy and constructs DDP + the optimizer directly (``wrap_ddp_and_optimizer``).

mcore facts this file relies on (megatron-core 0.19.0, file:line in the installed package):
  schedules.py:462 ``set_input_tensor = get_attr_wrapped_model(model, "set_input_tensor")`` (every
  schedule, PP=1 included); :699/1003 ``get_model_type`` (raising); :688 ``get_model_config`` (raising);
  :244-351 loss-scale writes into the MoE/MTP/DSA autoscalers (static tensors, read only inside
  their own backwards); utils.py:717 ``make_viewless_tensor`` and schedules.py:186 ``assert
  out._base is None`` under ``deallocate_pipeline_outputs``; distributed_data_parallel.py:104-125
  DDP collects ``named_parameters()`` with ``requires_grad``; param_and_grad_buffer.py:1212-1214
  ``param.data = new_param_data; assert old_param_data._base is None`` (A41); DDP:449-478 the backward
  post-hook ``param.main_grad.add_(param.grad.data); param.grad = None`` (main_grad without
  gradient_accumulation_fusion); optimizer/__init__.py:349 ``is_expert_parallel = not getattr(param,
  'allreduce', True)``; :123 decoupled_lr reads ``is_embedding_or_output_parameter``; :205 MuP reads
  ``shared_embedding``; distrib_optimizer.py:454 wrapped params must be fp32/fp16/bf16 CUDA tensors;
  clip_grads.py:247-248 grad-norm dedupe via ``shared`` + ``tensor_model_parallel``;
  finalize_model_grads.py:403-404 ``config.qk_layernorm and ("q_layernorm" in name or "k_layernorm"
  in name)`` TP-all-reduces those grads (the pin + lint); :146-147 tied-embedding weight fetched via
  ``share_embeddings_and_output_weights`` / ``shared_embedding_or_output_weight()`` only when the
  embd group has size > 1; random.py:555-650 ``CheckpointFunction`` sets ``IS_CHECKPOINTING`` in BOTH
  its no-grad forward and its recompute backward; transformer_block.py:69 / transformer_layer.py:46
  the slicing free functions read ``num_layers`` / ``pipeline_model_parallel_size`` /
  ``num_layers_in_{first,last}_pipeline_stage`` / ``account_for_*`` / ``pipeline_model_parallel_layout``.
"""

from __future__ import annotations

import contextlib
import logging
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
from ...common.vocabulary import sub_tensor_table, ties_for
from ...models import precision_for
from ...models.precision import DEFAULT_VARIANT
from ...schema import GDN as GdnSpec
from ...schema import Attn, MLA, ModelConfig, SequenceContext, decoder_rows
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


# ======================================================================================================
# config: the pin table, materialized
# ======================================================================================================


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
        # A custom PP layout is REFUSED, not just left at its default (audit B2). With it set,
        # ``get_num_layers_to_build`` (transformer_block.py:84-87) ignores the ``pp_rank`` the host
        # passes and delegates to ``PipelineParallelLayerLayout``, which reads the ``parallel_state``
        # GLOBALS (pipeline_parallel_layer_layout.py:159-160) -- so the stage slice would stop being
        # a function of ``HostTopology`` and start depending on process state the host does not own.
        # ``stage_rows`` exists precisely to keep that a pure read.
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
        # The four below were in the pin table but never WRITTEN: ``check_pins`` asserted them
        # against mcore's own defaults, so the pin held by luck and a default change in a future
        # mcore would have flipped the composition silently instead of raising here. Written now,
        # so the constructor is the single source and ``check_pins`` verifies a value we chose.
        # (audit A5 "config pins missing from 3.3"; each reason is in PINNED_CONFIG_FIELDS.)
        # ``use_kitchen`` is the fifth member of that predicate and is deliberately NOT written:
        # it is not a TransformerConfig field mcore's schedules read on our path, and its pin is
        # verified by ``check_pins`` against the mcore default -- recorded, not forgotten.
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


# ======================================================================================================
# the process-group collection (M7-M-1, audit A2)
# ======================================================================================================


#: The ``ProcessGroupCollection`` fields the unified host's consumers actually read, each with the
#: consumer that reads it, verified against the INSTALLED megatron-core wheel. Twelve names, and
#: they are named rather than taken wholesale because ``use_mpu_process_groups()`` with no argument
#: builds ALL 20 -- including four (``hcp``, ``tp_cp``, ``dp_cp_ag``, ``expt_dp_ag``) whose getters
#: are either unused on our schedule or hard-coded to ``None``, and building a group we never use is
#: a communicator we then have to reason about.
#:
#: A field is present-or-``None``: mcore distinguishes "not provided" (``hasattr`` False -> it
#: raises, e.g. ``process_groups_config.py:361-366`` for ``expt_dp`` and ``:414-419`` for
#: ``tp_ep_pp``, both of which say "Please explicitly set it to None if you don't need it") from
#: "provided as None" (a documented, admitted value). ``use_mpu_process_groups`` sets every
#: requested name, so every one of the twelve is present even where mpu answers ``None``.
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
    """mcore's ``ProcessGroupCollection`` for THIS rank, built from the live ``parallel_state`` mesh.

    Passing this to ``DistributedDataParallel`` / ``get_megatron_optimizer`` / ``IsoExecModel``
    replaces mcore's own fallback -- which is to reach for the ``parallel_state`` globals at each
    call site -- with one object built once, at a known point, from a mesh the caller has already
    validated. The VALUES are the same globals; what changes is that the set is explicit, so a
    reduction riding the wrong communicator is a diff in this table rather than an invisible
    difference between two call sites' defaults.

    Built with mcore's own ``use_mpu_process_groups`` (``process_groups_config.py:167-260``) so the
    per-field getter (and its ``check_initialized=False``) is mcore's, not a transcription.
    """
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


# ======================================================================================================
# the stage module
# ======================================================================================================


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


class IsoExecModel(MegatronModule):
    """One pipeline stage of the unified model, speaking the mcore stage-module ABI.

    ``self.lm`` / ``self.mtp`` ARE the unified model's submodules (registered here directly so
    ``named_parameters()`` yields the LOGICAL FQNs -- the checkpoint keys). The unified model object
    itself is kept un-registered (``_unified``) for its protocol methods.
    """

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
        self.model_cfg: ModelConfig = unified.cfg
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
        self.hidden_size = int(unified.cfg.hidden)
        self.table = sub_tensor_table(unified.cfg)
        # A40 -- tied embedding / head from the TieDecls
        roles = tie_roles(ties_for(unified.cfg))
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
        """The unified model's OWN logprob chain, surfaced on the stage module.

        ``logprobs.log_softmax`` (the arch-selected recipe: fixed vocab leaves, fp32 accumulation,
        the seam ``shard()`` filled with the TP group at TP>1) applied to ``logits / T`` BEFORE any
        truncation (A25). This is the SAME callable the engine host, the eager host and every gate
        run -- exposing it here is what lets the SkyRL trainer's scoring/loss path call the model's
        chain instead of the framework's own vocab-parallel gather.

        ``logits_fp32`` is ``[T, V_local]`` (this rank's contiguous vocab shard), ``targets`` is
        ``[T]`` of next-token ids in the GLOBAL vocabulary; returns ``[T]`` fp32.
        """
        if not self.post_process:
            raise RuntimeError("compute_logprobs is a last-stage operation (no head on this stage)")
        return self.unified.compute_logprobs(logits_fp32, targets, temperature)

    def compute_full_logprobs_for_check(
        self, logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Surface the TP=1 trainer's side-effect-free full-distribution check observation.

        Returns ``(rows [N,V] fp32, temperature scalar fp32)``. The producer scalar is carried with
        the rows so the gate can key exact temperature bits without trusting caller metadata.
        """
        if not self.post_process:
            raise RuntimeError("compute_full_logprobs_for_check is a last-stage operation (no head on this stage)")
        from ..eager.host import compute_full_logprobs_for_check

        return compute_full_logprobs_for_check(logits_fp32, temperature)

    def compute_full_logprobs_for_check_shard(
        self, logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        """This rank's slice of the full-distribution check rows: ``(rows [N, V_local], temperature, (start, end))``.

        At TP=1 it is :meth:`compute_full_logprobs_for_check` with bounds ``(0, V)``; at TP>1 the
        rows are normalized with the sampled path's global denominator over the TP group and only
        this rank's contiguous vocabulary shard is returned. Every TP rank must call it for the same
        rows (SkyRL replicates the micro-batch across TP ranks).
        """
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
        """mcore's ABI name for "the weight the embedding group keeps in sync across PP stages".

        Two callers, both mcore's: ``language_module`` (which we do not run) and
        ``finalize_model_grads._get_shared_word_embedding_weight`` (``:132-148``), which asks for it
        when ``share_embeddings_and_output_weights`` OR ``config.mtp_num_layers``. Ours answers for
        the MTP replica too -- the whole point of M7-M-8 -- even though the tiny checkpoints are
        untied."""
        if self.mtp_embed_replica is not None:
            return self.lm.embed.weight  # the zero-init MTP replica on the head stage (M7-M-8)
        if not self.share_embeddings_and_output_weights:
            return None
        if self.pre_process:
            return self.lm.embed.weight
        return self.lm.head.weight  # the (refused-in-v1) replica on a head-only stage

    def sharded_state_dict(self, prefix: str = "", sharded_offsets=(), metadata=None) -> dict:
        """From the declarations: one ``ShardedTensor`` (or, for a segmented axis, one
        ``ShardedTensorFactory``) per LOCAL parameter, ``.data`` the live param.

        The TP>1 refusal of segment-wise split tensors (GDN ``conv_w``) is GONE: M7-M-4 emits them
        on mcore's own ``apply_swiglu_sharded_factory`` idiom, one regular grid per segment.
        """
        del metadata  # dp_cp group is derived from the topology, not fetched from parallel_state
        plan = getattr(self.unified, "shard_plan", None)
        return build_sharded_state_dict(
            dict(self.named_parameters()),
            self.table,
            self.topo,
            ties=ties_for(self.model_cfg),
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
        # Only the FIRST stage's ids are the packed stream ``[1, T]`` (packing folds the batch into one
        # row). Behind it the worker passes its unpacked ``[b, s]`` batch, which this host never reads,
        # so its shape -- including b > 1 -- is not this host's to judge.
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
        # ``PackedSeqParams`` carries no max_seqlen_q, so the host computes it here -- ONCE per
        # microbatch, beside the cu_seqlens end check that already syncs, rather than once per
        # attention layer inside the model.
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
            # A NON-FIRST pipeline stage is handed the worker's UNPACKED ``[b, s]`` ids: SkyRL's
            # ``preprocess_packed_seqs(pre_process=False)`` returns its input untouched, because mcore
            # never reads token ids behind the first stage. Their width is the padded batch width,
            # not the packed token count (C1-a03: "cu_seqlens end 36 != packed length 60" on the
            # first microbatch that carried padding). The packed length of this stage's stream is the
            # cu_seqlens end, and ``forward`` checks it against the tensor the previous stage sent.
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
        """CP>1: the boundaries stay GLOBAL (that is what the attention seam calls the unchanged core
        with), the token count and the positions are this rank's.

        SkyRL hands a CP rank its zigzag slice of every sequence -- chunk ``r`` then chunk
        ``2cp-1-r`` -- and the global padded ``cu_seqlens``. The positions rope reads are therefore the
        GLOBAL positions of those local tokens, and the layout is registered on the boundary tensor
        so every attention row of this microbatch finds it without another host sync."""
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
        """The worker's call: ``model(packed_ids[1,T], None, None, packed_seq_params=psp, [fp32_output=False])``.

        Returns logits ``[b=1, s, V]`` on the last stage (fp32 upcast of the pinned head chain, or the raw
        head-GEMM dtype when ``fp32_output is False`` -- the worker's scoring path), else the viewless
        stage hidden ``[s, b=1, h]``.
        """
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
        # Sequence parallelism: between the TP seams the stream is this rank's equal rank-ordered
        # chunk. ``seq`` always describes the WHOLE packed stream -- the mixers run on the gathered
        # activation -- so only the residual stream's row count changes.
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
                h = self.unified.embed_input_ids(seq.input_ids)
            if sp:
                # The first-stage input boundary: the replicated ``[T, H]`` stream becomes this rank's
                # chunk exactly once, whichever of the two produced it (placement movement: forward
                # slice, all-gather backward -- ``ops/collectives/tp_bytes._SeqScatter``).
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
        # A39: aux terms are collected per STAGE and handed to the trainer loop (never across a PP
        # boundary); the loop composes coeff * aux_stage locally. Under recompute the dict is filled
        # by the checkpoint's no-grad forward, so ``last_aux`` carries grad only without recompute.
        self.last_aux = aux
        # FIRST_FORWARD used to close HERE (`close_first_forward`), which is where the trainer's
        # install fingerprint was compared against the manifest. There is no phase to close now:
        # what the compare was for -- "the bindings this rank resolved are the ones the pair agreed
        # on" -- is the execution digest, taken once at the end of install and judged by the peer,
        # and check 6 (engagement) is what asks whether the bound kernels actually ran. Neither
        # needs a hook on the forward path.
        if not self.post_process:
            out = h.view(T_stream, 1, H)
            return make_viewless_tensor(out, requires_grad=True, keep_graph=True)
        h = self.unified.final_norm(h)
        raw = self.unified.head_output(h)  # [T, V] in the head binding's declared out dtype
        logits = raw if fp32_output is False else raw.to(torch.float32)
        return make_viewless_tensor(logits.unsqueeze(0), requires_grad=True, keep_graph=True)


# ======================================================================================================
# the host's OpTable: the eager host's trainer bindings, with the TRAINING-side seam it lacks
# ======================================================================================================


def megatron_trainer_op_table(cfg: ModelConfig) -> OpTable:
    """The eager host's production-callable table (``runtimes/eager/host.py::trainer_op_table``); the
    autograd gap in ``moe.route_score`` the M6 A42 monitor found is fixed there at the source (the fp32
    router GEMM goes through ``torch.mm`` -> the installed ``aten::mm`` override, same bits, grads kept).
    ``install_trainer_kernels`` must have run (the aten overrides are process-wide)."""
    from ..eager import host as eager_host

    if not eager_host._INSTALLED:
        raise HostInstallError("call runtimes.eager.host.install_trainer_kernels(model_path) first, or pass an OpTable")
    return eager_host.trainer_op_table(cfg)


def _nccl_channel_caps(placement) -> dict[str, int]:
    """``{mcore group name: max_ctas}`` for this rank's mesh -- receipt material for check 3.

    Carried, never compared: the engine runs a process-wide cap and the trainer runs per-communicator
    ceilings, and both are green because every contracted reduction is pik's fixed leaf tree
    (``checks/toolchain.NOT_COMPARED``). It is in the message so a run's channel plan is READABLE
    beside the composition it ran with, which is what the NCCL investigations kept having to
    reconstruct from launcher logs.
    """
    if placement is None:
        return {}
    from ...ops.collectives.nccl_channels import channel_plan

    plan = channel_plan(placement.tp.size, placement.ep.size, placement.pp.size, placement.dp.size)
    return {group: int(row["max_ctas"]) for group, row in plan.items()}


# ======================================================================================================
# building: meta -> stage slice -> materialize + load -> attributes -> module
# ======================================================================================================


def _slice_stage(unified: Stack, offset: int, count: int, pre_process: bool, post_process: bool) -> None:
    """This host's spelling of the host-neutral cut (``runtimes/parallel.slice_stage``): the same
    function slices an engine pipeline stage, so the two sides cannot disagree about what a stage holds."""
    from ..parallel import ShardError, StageRows, slice_stage

    try:
        slice_stage(unified, StageRows(range(offset, offset + count), bool(pre_process), bool(post_process)))
    except ShardError as exc:
        raise HostInstallError(str(exc)) from exc


#: The zero-initialized word-embedding copy the MTP / head stage carries at PP>1 (M7-M-8, audit B3).
#:
#: mcore allocates it whenever ``mtp_num_layers > 0`` -- tied or NOT
#: (``language_module.py:242-244``: the early return is skipped for
#: ``share_embeddings_and_output_weights`` OR ``mtp_num_layers``) -- because the MTP rows embed
#: their shifted tokens with the word embedding and they live on the last stage
#: (``gpt_model.py:149-156``: ``mtp_process`` puts an ``embedding`` on that rank). At PP == 1 mcore
#: returns early (``:246-250``) and there is nothing to allocate: one stage holds both.
#:
#: The copy is: zero-filled, ``shared = True``, ``shared_embedding = True`` (``:271-273``, mcore's
#: ONLY ``shared = True`` site), all-reduced over the EMBEDDING group at init so it starts equal to
#: the owner's bytes (``:294-297``), and all-reduced over the same group per step on the GRADIENT
#: side (``finalize_model_grads.py:189-201``).
#:
#: It is NEVER weight-synced: ``weights()`` iterates the shard PLAN, which on this stage has no
#: ``lm.embed.weight`` row at all, so the embedding leaves the trainer exactly once, from its owner
#: on the pipeline-first stage (design 2.3's exemption -- a replica is not a second source of
#: truth). And it is never the checkpoint writer either: ``replica_id`` for a replica role is
#: ``(1, 0, dp)``, which ``is_main_replica`` rejects.
MTP_EMBED_REPLICA = "lm.embed.weight"


def needs_mtp_embedding_replica(cfg: ModelConfig, *, pp_size: int, pre_process: bool) -> bool:
    """Does THIS stage carry the MTP embedding replica? See :data:`MTP_EMBED_REPLICA`."""
    return bool(cfg.mtp) and pp_size > 1 and not pre_process


def install_mtp_embedding_replica(unified: Stack, placement, device, *, trainable: bool) -> torch.Tensor:
    """Allocate the zero-initialized replica on this stage and return its weight.

    Installed AFTER ``shard()``, deliberately. ``shard_meta`` asserts a bijection between this
    stage's ``named_parameters()`` and the sub-table ``stage_names`` selects, and ``lm.embed.*`` is
    in that set only on the pipeline-FIRST stage -- which is correct, because the plan is the
    weight-sync's source of truth and the replica must not be a second source. So the replica is not
    planned; it is allocated beside the plan, and the one place that has to know is the attribute
    stamping (``extra_replicas``).

    The local shape is the OWNER's local shape at this placement: the embedding is a ``col`` axis,
    so at TP > 1 each rank's replica must match the vocab shard its TP peer on the first stage
    holds, or the init all-reduce over the embedding group would not typecheck.
    """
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
) -> IsoExecModel:
    """meta-build -> slice to this PP stage (mcore's free functions) -> ``shard()`` (the ONE transform:
    plan, localize, materialize, sliced load, contracted collectives) -> stamp the attribute protocol
    -> the stage module. ``placement`` is the live ``schema.Placement`` (group handles from the host)
    and is required for TP>1 **and for EP>1** (the expert all-to-all needs the EP group handle); at
    the trivial placement ``shard()`` reduces to materialize + a whole-tensor load. Under PP>1 the
    stage's ``StageRows`` is passed through, so the plan is built over THIS stage's logical tensors
    and the bijection with its ``named_parameters()`` is asserted. Refusals: micro_batch_size != 1,
    VPP, ETP>1, EP>1 without a Placement, unknown names."""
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
        # mcore raises `num_moe_experts must be non None to use expert-parallel` five frames deeper,
        # in TransformerConfig.__post_init__. Say what it means here: EP partitions expert weights,
        # and a dense checkpoint has none.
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
        # The forward reads ``placement.sp`` (the stream is sequence-sharded) and the stamping reads
        # ``topo.sp`` (the stream norms' partial gradients join the TP SUM). A caller handing in an
        # explicit topology that disagrees would shard the stream and silently skip that sum -- each
        # norm replica stepping on its own token subset -- or sum complete gradients tp times.
        raise HostInstallError(
            f"placement.sp={bool(getattr(placement, 'sp', False))} disagrees with HostTopology.sp={bool(topo.sp)}; "
            "sequence parallelism must be stated identically to the forward and to the gradient stamping "
            "(build the topology with HostTopology.from_placement)"
        )
    pre = topo.pp_rank == 0 if pre_process is None else bool(pre_process)
    post = topo.pp_rank == topo.pp_size - 1 if post_process is None else bool(post_process)
    tcfg = make_transformer_config(cfg, topo, carrier_dtype=carrier_dtype)
    offset, count = stage_rows(tcfg, topo)

    if table is None:
        table = megatron_trainer_op_table(cfg)
    from ..parallel import StageRows, shard, trivial_placement

    unified = build_unified_model(cfg, table)  # meta, full logical shapes, zero bytes
    _slice_stage(unified, offset, count, pre, post)
    # ONE build path at every placement, including the trivial one. The TP=1/EP=1 branch used to run
    # the eager host's ``materialize_and_load`` instead and then attach a trivial-placement plan
    # afterwards, because the sync layer reads ``placement`` / ``shard_plan`` off the model and that
    # branch produced neither. That was a second transcription of the same transform asserted equal
    # by comment; it is the same call now.
    unified = shard(
        unified,
        placement if placement is not None else trivial_placement(side="trainer"),
        device=device,
        weights=weights,
        stage_rows=StageRows(range(offset, offset + count), pre, post),
    )
    unified.load_report = {k: v for k, v in unified.shard_report.items() if k != "ignored_hf_keys"}
    if freeze_mtp:
        # v1: forward excludes the MTP rows (oracle dropped MTP); a parameter that never produces a
        # gradient would break A42 (DDP grad-ready counts) -- so the rows are frozen, not silently absent.
        for n, p in unified.named_parameters():
            if n.startswith("mtp."):
                p.requires_grad_(False)
    # M7-M-8 / audit B3. The MTP rows embed their shifted tokens with the word embedding and live on
    # the head stage, so at PP>1 that stage needs its own copy -- required whenever `mtp` is set,
    # tied or not. `trainable` follows `freeze_mtp` for the same A42 reason the rows do: with the
    # MTP forward not run, the copy produces no gradient, and a trainable parameter that never does
    # is precisely what breaks DDP's grad-ready counts under `overlap_grad_reduce` (audit B5).
    replicas: tuple[str, ...] = ()
    if bool(cfg.mtp) and topo.pp_size > 1:
        holds_replica = needs_mtp_embedding_replica(cfg, pp_size=topo.pp_size, pre_process=pre)
        if holds_replica:
            w = install_mtp_embedding_replica(
                unified,
                placement if placement is not None else trivial_placement(side="trainer"),
                device,
                trainable=not freeze_mtp,
            )
            replicas = (MTP_EMBED_REPLICA,)
        else:
            w = unified.lm.embed.weight  # the OWNER, on the pipeline-first stage
        # The init reduce runs on BOTH ends, exactly as mcore's does (`language_module.py:294-297`
        # is reached by any rank `_is_in_embd_group()` admits, which is the pipeline-FIRST stage as
        # well as the head/MTP one). Calling it only where the replica lives would be a collective
        # over a group whose other member never enters it -- measured: the PP=2 x TP=2 lane hung
        # there for nine minutes before this was fixed.
        embd = getattr(pg_collection, "embd", None) if pg_collection is not None else None
        # False means nothing copied the owner's bytes into the replica -- no embedding group was
        # supplied, or this rank is not in it. Recorded rather than assumed.
        reduced = sync_mtp_embedding_replica(w, embd)
        # Everything keyed on `mtp_embed_replica is not None` -- the replica role in the attribute
        # stamping and the checkpoint, the per-step embedding-group grad reduce -- is about the
        # stage that HOLDS a replica. The owner stage only participates in the collective.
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
    )
    model.param_attributes = stamp_param_attributes(
        dict(model.named_parameters()), model.table, topo, ties=ties_for(cfg), extra_replicas=replicas
    )
    model.load_report = unified.load_report
    model.stage = {"offset": offset, "count": count, "pre_process": pre, "post_process": post}
    # THE END OF INSTALL. Everything the checks read is resolved exactly here and nowhere earlier:
    # the table is post-`shard()` (the placement's collectives, the EP owner-fold combine, the
    # vocab-parallel embed), and the pins the digest hashes are the ones `shard()` set. This
    # replaced `record_trainer_installs`, which reported each binding into a ledger that a later
    # phase compared against an authored manifest derived from the same source; the resolved table
    # IS the statement now, and the peer's copy of it is what judges it.
    if checks:
        attach(
            model,
            state_for(
                host="megatron",
                cfg=cfg,
                table=model.unified.ops,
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


# ======================================================================================================
# mcore ABOVE the module
# ======================================================================================================


#: What ``overlap_grad_reduce`` at EP>1 used to be refused for (audit B5), kept as the record of the
#: precondition and of what makes it hold now.
#:
#: The refusal read: at EP>1 the model carries per-rank parameters of ZERO EXTENT -- experts this
#: rank does not own. They were in ``named_parameters()`` with ``requires_grad``, so DDP put them in
#: ``self.params`` of a bucket group, but they never produced a gradient, so their backward post-hook
#: never called ``register_grad_ready`` and they never appeared in ``per_param_grad_ready_counts``.
#: With overlap OFF that was survivable. With overlap ON the first batch's ``reset()`` tripped
#: ``assert len(self.per_param_grad_ready_counts) == len(self.params)``
#: (param_and_grad_buffer.py:270-274), and past that the dispatch condition
#: ``per_param_grad_ready_counts == golden_per_param_grad_ready_counts`` (:816-820) could never be
#: satisfied, so the bucket's collective was never issued and :759-763's "Communication call has not
#: been issued for this bucket" fired instead: a hard failure at the end of step 1.
#:
#: The precondition holds because ``runtimes/parallel.shard_meta`` UNREGISTERS the experts
#: this rank does not own (``_prune_unheld_experts``), so ``MoE.experts`` holds only owned experts
#: and every parameter DDP sees produces a gradient. The refusal is gone; the DEFAULT stays off at
#: EP>1 until a gate has run a full EP>1 step with it on -- see ``default_ddp_config``.
OVERLAP_GRAD_REDUCE_EP_PRECONDITION = (
    "overlap_grad_reduce=True at EP>1 needed the zero-extent expert parameters gone (audit B5). "
    "shard_meta() no longer registers non-owned experts, so the precondition holds; the default "
    "stays off at EP>1 until a gate has run a full EP>1 optimizer step with it on."
)


def default_ddp_config(*, ep_size: int = 1, **overrides):
    """mcore's DDP config with the host's pins. ``ep_size`` selects ``overlap_grad_reduce``.

    ``overlap_grad_reduce=True`` at EP=1 is BITWISE-NEUTRAL and was measured that way, not assumed:
    two independent builds on the same weights and the same batch, overlap off vs on, two
    forward/backward + step pairs each -- 167/167 parameters' ``main_grad`` bit-identical by
    sha256 (max |delta| 0.0), identical losses (7.660434246063232, 7.6549506187438965) and identical
    clip-grad norms (17.922513961791992, 17.633569717407227). It is on by default at EP=1 because it
    overlaps the DP reduce-scatter with the backward instead of paying it in one lump at
    ``finish_grad_sync``, and nothing in the host's composition depends on the serial order.

    At EP>1 it is defaulted OFF and no longer refused. The thing it was refused for -- zero-extent
    expert parameters in the DDP buckets -- is gone: ``runtimes/parallel.shard_meta`` unregisters the
    experts this rank does not own, so every parameter in a bucket produces a gradient
    (``OVERLAP_GRAD_REDUCE_EP_PRECONDITION`` records the failure mode and what fixed it). It stays
    OFF by default because "every parameter produces a gradient" is what mcore's assertion needs, not
    what an EP>1 training step has been MEASURED to survive: turning it on changes the bucketing and
    the moment each reduce is dispatched, and no gate has run an EP>1 step with it on. A caller that
    wants it passes ``overlap_grad_reduce=True`` explicitly.

    Two consequences worth writing down. (1) Turning overlap on makes mcore pick its default
    ``bucket_size=40000000`` instead of ``None``, so the DDP grad buffer is split into buckets it was
    not split into before. The dist-checkpoint the gate writes is ``fully_reshardable`` -- per
    model-parameter ShardedTensors, resharding-agnostic by design -- so this should not affect
    checkpoint portability, but a checkpoint written under one bucketing and read under the other has
    NOT been tested. (2) A backward that does NOT run through mcore's schedule now dispatches the
    bucket's reduce from inside itself and nothing awaits the handle; such a backward must be wrapped
    in ``ddp.no_sync()`` or the next scheduled backward asserts "Should not have multiple
    communication calls outstanding at once" (param_and_grad_buffer.py:588). ``gate_megatron``'s
    plain-autograd comparison in gate (b) is the one place in the tree that does this."""
    from megatron.core.distributed import DistributedDataParallelConfig

    if ep_size < 1:
        raise ValueError(f"ep_size={ep_size}")
    kw = dict(
        use_distributed_optimizer=True,
        overlap_grad_reduce=ep_size == 1,
        overlap_param_gather=False,
        # mcore's own default (distributed_data_parallel_config.py:39). This used to be True, which
        # is a per-step debug tax nothing in the composition asks for: `start_grad_sync` ->
        # `check_grads` (param_and_grad_buffer.py:599-603, :313-322) takes an L2 norm over the WHOLE
        # of each bucket's `grad_data` and then forces two device syncs, because
        # `rerun_state_machine.py:518-520` evaluates `if rejection_func(result):` on a 0-dim CUDA
        # bool. MEASURED on this node against the production per-rank fp32 grad buffer (17.5 GiB at
        # 35B / TP4 / EP8): 6.377 ms per call (2.74 TiB/s, i.e. pure HBM bandwidth), x 4 optimizer
        # steps per training step (train_batch_size=128 / policy_mini_batch_size=32) = ~25 ms and
        # 24 device syncs per step. Nothing is lost: the distributed optimizer already computes the
        # clipping grad norm over the same buffers every step, so a NaN still surfaces there.
        # Pass `check_for_nan_in_grad=True` explicitly to get the old behaviour back when debugging.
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
    """mcore's standard overrides PLUS a key that puts fp32-HELD parameters (our router weights) in
    their own optimizer param group with unchanged hyperparameters (``lr_mult=1.0`` is the default).

    Why (megatron-core 0.19.0 fact): ``DistributedOptimizer._build_model_and_main_param_groups``
    (distrib_optimizer.py:464) rewrites each group's ``params`` as ``[*fp32_shards,
    *fp32_from_float16_shards]`` -- REORDERED BY DTYPE -- while ``model_param_group_index_map``
    (:306-314) records each param's order in the ORIGINAL group. A group mixing bf16 and fp32 params
    therefore mis-indexes ``_get_main_param_and_optimizer_states`` (:1047) and every checkpoint path
    built on it (dp_zero / dp_reshardable / fully_reshardable / state_dict:936). Stock GPTModels
    never mix dtypes inside a group (Float16Module casts everything), so the bug is latent there;
    dtype-uniform groups make the two orders agree. The optimizer STEP does not use the map."""
    from megatron.core.optimizer import get_standard_config_overrides
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamPredicate
    from megatron.core.optimizer_param_scheduler import ParamGroupOverride

    overrides = dict(get_standard_config_overrides(optimizer_config))
    fp32_key = ParamKey(predicate=ParamPredicate(name="fp32_held", fn=lambda p: p.dtype == torch.float32))
    overrides[fp32_key] = ParamGroupOverride(lr_mult=1.0)
    return overrides


@contextlib.contextmanager
def leaf_fp32_optimizer_shards(enabled: bool):
    """Make the distributed optimizer's **fp32** parameter shards LEAF tensors while the optimizer is
    built. Yields the list of shard shapes it had to repair (empty when it repaired nothing).

    Why this exists (megatron-core 0.19.0, measured):
    ``DistributedOptimizer._build_model_and_main_param_groups`` (distrib_optimizer.py:389 vs :438)
    builds the per-rank shard of a **bf16** model param as ``model_param.detach().view(-1)[a:b]`` but
    the shard of an **fp32** model param as ``model_param.view(-1)[a:b]`` -- no ``detach()``. Since
    every model param has ``requires_grad=True`` (:371 asserts it), the fp32 shard is an autograd VIEW:
    ``is_leaf == False``. mcore then installs the shards by ASSIGNING ``optimizer.param_groups``
    (:758), which bypasses ``torch.optim.Optimizer.add_param_group`` -- so the non-leaf shard is
    latent and harmless. (mcore even annotates it: ":2523 shard_fp32_groups  # throws grad-access
    warning".)

    ``optimizer_cpu_offload=true`` is the one configuration that does NOT bypass the check: at :753
    the ``HybridDeviceOptimizer`` is RE-CONSTRUCTED over the shard groups, and
    ``torch.optim.Optimizer.__init__`` -> ``add_param_group`` raises
    ``ValueError: can't optimize a non-leaf Tensor`` (torch optimizer.py:1155).

    Stock mcore never hits this because ``Float16Module`` casts every parameter to the carrier dtype,
    so ``shard_fp32_groups`` is empty. The unified model holds the **MoE router weight in fp32 by
    design** (the fp32 router GEMM is what makes routing bitwise), so its fp32 shards are exactly the
    tensors that trip it -- which is why the production 35B-A3B recipe's offload kwargs have never
    worked on this path.

    The repair is the one the bf16 branch already applies: replace the shard with
    ``shard.detach()`` -- the SAME storage (verified: ``data_ptr()`` equal), a leaf,
    ``requires_grad=False``. mcore's own use of these tensors is ``.grad`` / ``.decoupled_grad``
    assignment (:2695), ``copy_`` (:2795) and the optimizer step, none of which needs autograd. The
    swap is done in BOTH places that must agree -- ``shard_fp32_groups`` (what
    ``_copy_model_grads_to_main_grads`` writes the grad onto) and ``opt_group_ranges[i]["orig_group"]
    ["params"]`` (what the inner optimizer steps) -- so the two keep holding the same objects.
    ``copy_tensor_model_parallel_attributes`` is re-stamped because ``detach()`` does not carry it and
    ``clip_grads.py:247`` dedupes the grad norm on it."""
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
    """``DistributedDataParallel(config, ddp_config, module)`` and ``get_megatron_optimizer(config, [ddp])``
    constructed DIRECTLY (never ``megatron/training.get_model`` / ``Float16Module``), then the loop's
    callbacks written into ``model.config`` the way ``megatron/training`` does. Returns ``(ddp, optimizer)``.

    A41: DDP replaces ``param.data`` with slices of its contiguous buffers -- nothing may hold a view
    taken before this call (our layers derive packed views from the live params per forward)."""
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.optimizer import get_megatron_optimizer

    opt_cfg = optimizer_config or default_optimizer_config(carrier_dtype=model.config.params_dtype)
    check_optimizer_config(opt_cfg)
    if opt_cfg.use_precision_aware_optimizer:
        from .grad_kernels import install_mixed_dtype_grad_kernels

        install_mixed_dtype_grad_kernels()
    ddp_config = ddp_config or default_ddp_config(ep_size=model.topo.ep_size)
    # The audit-B5 refusal that stood here (overlap_grad_reduce at EP>1) is gone with its
    # precondition: shard_meta() unregisters non-owned experts, so no bucket holds a parameter that
    # never produces a gradient. See OVERLAP_GRAD_REDUCE_EP_PRECONDITION.
    for p in model.parameters():
        if p.data._base is not None:
            raise HostInstallError("A41: a parameter is a view before the DDP wrap; DDP asserts dense non-view storage")
    ddp = DistributedDataParallel(model.config, ddp_config, model, pg_collection=pg_collection)
    # ``optimizer_cpu_offload`` is the only path that re-constructs the inner optimizer over the
    # distributed optimizer's shard groups, and it is therefore the only one that runs torch's
    # leaf check over them. See ``leaf_fp32_optimizer_shards`` -- our fp32 routers are what trips it.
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
    # The MARKER the SkyRL worker's ``MegatronModelWrapper`` reads: its ``__init__`` unconditionally
    # writes mcore's plain ``finalize_model_grads`` into the model config, which would silently drop
    # the host's own finalize-side protocol (the TP SUM all-reduce over per-unit replicated params
    # installed below). Anything that would overwrite these callbacks must check this flag first.
    cfg.isoexec_enabled = True
    cfg.grad_scale_func = optimizer.scale_loss
    cfg.no_sync_func = ddp.no_sync
    cfg.grad_sync_func = None
    cfg.param_sync_func = None
    cfg.finalize_model_grads_func = make_finalize_model_grads(model)
    cfg.timers = None
    return ddp, optimizer


def make_finalize_model_grads(model: IsoExecModel):
    """mcore's ``finalize_model_grads`` preceded by the host's own finalize-side protocol: the SUM
    all-reduce over the TP group of the grads of per-unit replicated params (``reduce_grad_over_tp``,
    stamped from the declarations) -- the counterpart of mcore's ``qk_layernorm`` / ``sequence_parallel``
    branches (finalize_model_grads.py:403), which the pin table switches off. Identity at TP=1.

    THE ORDER, and it is mcore's. The SUM runs AFTER ``finalize_model_grads``, which is where
    mcore runs its own ``_allreduce_non_tensor_model_parallel_grads`` (finalize_model_grads.py:497
    does the DP reduce-scatter through ``finish_grad_sync``, :519 the TP all-reduce). So this
    computes ``tp_sum(dp_reduce(g))``.

    It used to compute ``dp_reduce(tp_sum(g))`` -- the same value mathematically, a DIFFERENT value
    bitwise, and nobody chose it: it fell out of writing this as a wrapper that did its own work and
    then called mcore. The M6 docstring recorded the deviation and declined to flip it, because
    flipping changes gradient bits and no gate covered it (gate_megatron ran at TP=1, where this whole
    function is the identity). M4 flips it and gates it: ``gate_megatron.py --tp 2`` runs a
    two-rank DDP + distributed-optimizer step and asserts that every ``reduce_grad_over_tp`` grad is
    bitwise identical across the TP ranks before the step and that the clip-grad norm is bitwise
    identical after it.

    Why the order is safe on a reduce-scattered buffer: ``finish_grad_sync`` leaves only this rank's
    DP shard of ``main_grad`` meaningful. The TP group shares a ``dp_rank`` (TP and DP are orthogonal
    axes), so the valid shard is the SAME slice on every TP peer -- the all-reduce sums matching
    slices, and the garbage outside them is never read by the distributed optimizer.

    Grad-norm counting needs nothing added. ``clip_grads.py:247-248`` counts a
    ``tensor_model_parallel=False`` parameter on TP rank 0 only
    (``param_is_not_tensor_parallel_duplicate``, tensor_parallel/layers.py:92-101); after this SUM
    every rank holds the same grad for exactly those parameters, so "counted once" is true and the
    norm agrees across ranks.
    """
    from megatron.core.distributed import finalize_model_grads

    placement = getattr(model.unified, "placement", None)
    group = placement.tp.group if placement is not None and placement.tp.size > 1 else None
    # M7-M-8: the embedding-group SUM over the MTP replica's gradient, ours rather than mcore's.
    # mcore does exactly this at `finalize_model_grads.py:189-201` -- but only reaches it when
    # `_get_shared_word_embedding_weight` returns non-None (`:146`), which needs
    # `share_embeddings_and_output_weights` or `config.mtp_num_layers`. `mtp_num_layers` is PINNED
    # to None here (M-3: mcore must not build its own MTP block; the rows are ours), and the tiny
    # checkpoints are untied -- so mcore's branch is dead for us by construction and the reduce has
    # to live in the host's own finalize hook, where the TP SUM already does.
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
        # COALESCED, exactly as mcore's own counterpart does it (finalize_model_grads.py:418-437):
        # flatten per (dtype, device), ONE all-reduce, unflatten back. This used to issue one NCCL
        # all-reduce per param -- at the 35B/TP4 shape 50 params totalling 35.8 KiB, i.e. 50
        # latency-bound collectives per optimizer step (200 per training step at
        # policy_mini_batch_size=32 / train_batch_size=128), every one of them on the
        # process-wide ONE-CHANNEL communicator where the cost is launch overhead, not bytes. The
        # repo already made exactly this fix in the weight-sync path
        # (`megatron_worker.py::_isoexec_sync_replicated_params`) and did not apply it here.
        #
        # MEASURED bitwise-neutral, not assumed: under the production pin (NCCL_MAX_NCHANNELS=1,
        # NCCL_ALGO=allreduce:tree, TP world 4) 50 x {179, 512, 2048} fp32 tensors x 5 trials
        # compared separate-vs-coalesced element by element -> 0 mismatched elements at every size.
        # A tree all-reduce sums each element down the same fixed rank tree whatever the buffer
        # chunking, so flattening moves bytes, never a summation order. Same measurement:
        # 2.3725 ms -> 0.5060 ms per call at the exact production shape (4.69x).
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
        # mcore's own spelling (`_allreduce_embedding_grad`, finalize_model_grads.py:250-258): read
        # `main_grad` when DDP owns one, else `.grad`, all-reduce in place over the embedding group,
        # never rebind (the buffer is a view into DDP's flat grad buffer).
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


# ======================================================================================================
# conformance: A42 participation invariance
# ======================================================================================================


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
    "needs_mtp_embedding_replica",
    "install_mtp_embedding_replica",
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
    "ParticipationMonitor",
    "rng_tracker_initialized",
]
