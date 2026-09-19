"""vLLM host for the unified model: ``UnifiedModelVLLMWrapper`` (design 04 section 2).

Successor to ``gptmodel_vllm.GPTModelVLLMWrapper`` -- the SAME seams, our model inside:

* **Construction** on ``torch.device("meta")`` from the checkpoint's own ``config.json`` through
  ``models/qwen3_5_35b_a3b.import_hf``; the OpTable is the reference host's (``runtimes/eager/host.py``:
  the production trainer's kernels, so the engine runs the trainer's numerics everywhere) with exactly
  the two engine seams rebound per layer: ``attention.core.gqa`` -> vLLM paged attention through the
  CUSTOM varlen-ns1 backend (``PagedAttentionBinding``), and ``gdn.core`` (subsuming ``conv.short`` /
  ``gdn.l2norm`` / ``gdn.gating``) -> the cpr state machine the old engine runs (``gdn_cpr_state`` +
  ``gdn_engine_patch``, REUSED: chunk phase anchored at per-request position 0, A28).
* **Materialize + load** through M4's ``runtimes/parallel.py::shard(model, Placement(tp=vLLM TP group, ep=1))``
  -- meta -> sharded, materialized, LOADED (dialect map o recipes o ShardAxis slice), with the contracted
  collectives installed; the worker world is the TP group (A8). vLLM's own weight iterator is left
  unconsumed (the model is already loaded); logical names (native sync) copy into the live parameters.
* **Contract** through M3's generic ``models/build_contract.py::build_contract(config, run_config,
  registry)`` with cases {engine_prefill, engine_decode}; the built contract is installed as THE process
  contract so the ledger arms against it; handshake via ``handshake_for`` + toolchain fingerprint.
* **Refusals at install** (schema section 8 / 04 section 7): unmerged LoRA (A31), logit processors
  (A30), post-truncation logprob modes (A25), prefix caching (v1), speculative decoding, engine DP/PP
  (A8: worker world == TP group), piecewise capture (it needs Inductor), non-bf16 KV (A36).
* **Sampler pins** stay the existing ones (``patch_vllm_sampler_logprobs_rowinv`` -- the V1
  ``Sampler.compute_logprobs`` site is the live producer of prompt AND sampled logprobs -- and
  ``patch_vllm_sampler_temperature``); ``compute_logits`` is the model's own head chain.

The host is configured by ``RunConfig`` (schema section 12), derived from the vLLM config or supplied via
``configure(run_config)``; the ONLY env reads are the existing kernel installers' own flags (applied
with setdefault by the reference host's ``install_trainer_kernels``). Importing this module has no
side effects (A20); vLLM's string registration imports it lazily in each worker.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

import torch
from torch import nn

from ...common import (
    GDN,
    Attention,
    OpBinding,
    OpTable,
    build_unified_model,
    temperature_divide,
)
from ...ops.collectives.pik_tp_invariant import (
    pik_transport_status as _pik_transport_status,
)
from ...schema import GDN as GDNRecord
from ...schema import Axis, ModelConfig, PlacementSpec, RunConfig, decoder_rows, n_decoder
from ..parallel import (
    StageRows,
    placement_from_spec,
    shard,
    slice_stage,
    stage_reached_ops,
    trivial_placement,
)
from .bindings import (
    ENGINE_CASES,
    KV_DTYPE,
    BindingError,
    CprStatePoolBinding,
    PagedAttentionBinding,
    ProjectedGDNState,
    attention_rows,
    cpr_chunk_size,
    engine_sequence_context,
    gdn_rows,
    metadata_facts,
    project_attention_kv,
    project_gdn_state,
    vllm_mamba_state_dtypes,
    vllm_mamba_state_shapes,
)
from .loader import LOAD_FORMAT

if TYPE_CHECKING:
    from vllm.config import VllmConfig


logger = logging.getLogger(__name__)

ARCH_DENSE = "IsoExecUnifiedModelForCausalLM"
ARCH_HYBRID = "IsoExecUnifiedModelHybridForCausalLM"

HOST = "vllm"
PIK_LEAVES_DEFAULT = 8
#: The one contracted GDN algorithm (schema section 3) -- the profile variant the generic builder accepts.
PROFILE_VARIANT = "cpr"
_RUN_CONFIG_OVERRIDE: RunConfig | None = None
_CFG_CACHE: dict[str, ModelConfig] = {}


def configure(run_config: RunConfig | None) -> None:
    """Pin the ``RunConfig`` the next wrapper instance in this process uses (harnesses); ``None`` resets
    to deriving it from the vLLM config."""
    global _RUN_CONFIG_OVERRIDE
    _RUN_CONFIG_OVERRIDE = run_config


#: vLLM's ``CUDAGraphMode`` -> the contract's ``RUN_CAPTURE_REGIMES`` member. vLLM is the authority on
#: which mode it runs; this table is the translation, and it is the only place in the tree that names a
#: vLLM capture mode. ``FULL_DECODE_ONLY = (FULL, NONE)`` replays a full graph for pure-decode batches
#: and runs mixed ones eagerly, so its regime is ``full``: the regime names WHICH KIND of graph is
#: replayed, not how many batch shapes reach it. Any mode with a PIECEWISE half maps to ``piecewise``,
#: the stronger constraint of the two.
VLLM_CUDAGRAPH_MODE_TO_REGIME = {
    "NONE": "none",
    "FULL": "full",
    "FULL_DECODE_ONLY": "full",
    "PIECEWISE": "piecewise",
    "FULL_AND_PIECEWISE": "piecewise",
}


def capture_regime_from_vllm(vllm_config) -> str:
    """vLLM's resolved capture mode as a ``RUN_CAPTURE_REGIMES`` member.

    ``compilation_config.cudagraph_mode`` is the ONLY input. It is what vLLM dispatches on
    (``gpu_model_runner``), and ``VllmConfig.__post_init__`` always leaves it a resolved
    ``CUDAGraphMode`` member: the optimization level supplies the default
    (``_apply_optimization_level_defaults``, vllm/config/vllm.py:1134), ``enforce_eager=True`` is
    folded into ``CUDAGraphMode.NONE`` there (``:1044-1045`` and again ``:1256-1259``), and a
    piecewise mode without piecewise compilation is downgraded (``:1142-1153``). So a second read of
    ``enforce_eager`` could only restate the same fact one resolution step earlier -- and one step
    less true, since every downgrade above happens *after* it.

    An unknown mode refuses rather than defaulting: a mode this adapter cannot name is a mode it
    cannot carry replay evidence for.
    """
    name = vllm_config.compilation_config.cudagraph_mode.name
    try:
        return VLLM_CUDAGRAPH_MODE_TO_REGIME[name]
    except KeyError:
        raise ValueError(
            f"vLLM cudagraph_mode {name!r} has no capture regime in "
            f"{sorted(set(VLLM_CUDAGRAPH_MODE_TO_REGIME.values()))}; this adapter cannot describe the "
            f"deployment it would be running under"
        ) from None


def owned_engine_ep(vllm_config) -> int:
    """The expert-parallel degree THIS HOST runs (``additional_config["isoexec"]["engine_ep"]``), 1 when
    the deployment asked for none. Never vLLM's ``enable_expert_parallel``: that is vLLM's all2all."""
    return int(((vllm_config.additional_config or {}).get("isoexec") or {}).get("engine_ep", 1) or 1)


def engine_ep_rank_refusal(ep: int, dp: int, tp: int, dp_rank: int, tp_rank: int, ep_world: int, ep_rank: int) -> str | None:
    """Why vLLM's live EP group cannot carry this host's dispatch, or ``None``.

    The dispatch numbers expert owners by EP-group rank and cuts a DP rank's TP-replicated tokens over
    its TP ranks, so the group must be exactly ``DP x TP`` ranks ordered DP-major, TP-minor -- which is
    how vLLM 0.28 builds it (``parallel_state.py``: ``all_ranks.transpose(1, 2).reshape(-1, dp*pcp*tp)``).
    Checked against the live group before any collective, because a reordered group would route every
    token to a rank that does not hold its expert."""
    if ep != dp * tp:
        return f"engine expert parallelism: ep={ep} must equal data_parallel_size x tensor_parallel_size = {dp * tp}"
    if ep_world != ep:
        return f"engine expert parallelism: vLLM's live EP group has world {ep_world}, the deployment asked for ep={ep}"
    if ep_rank != dp_rank * tp + tp_rank:
        return (
            f"engine expert parallelism: EP-group rank {ep_rank} is not dp_rank x tp + tp_rank = "
            f"{dp_rank} x {tp} + {tp_rank}; the owners are numbered DP-major, TP-minor"
        )
    return None


def run_config_from_vllm(vllm_config) -> RunConfig:
    """The RunConfig the vLLM deployment implies (no env reads)."""
    par = vllm_config.parallel_config
    tp = int(getattr(par, "tensor_parallel_size", 1) or 1)
    # Expert parallelism OWNED by this host (Placement.ep over vLLM's EP group; vLLM's own switch is
    # off and refused): at EP>1 every rank owns whole experts (expert TP 1) and the EP group spans the
    # engine's DP ranks, so the spec carries that DP degree. At EP=1 nothing changes.
    ep = owned_engine_ep(vllm_config)
    dp = int(getattr(par, "data_parallel_size", 1) or 1) if ep > 1 else 1
    return RunConfig(
        profile_variant=PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=HOST,
        placement=PlacementSpec(
            tp=tp, ep=ep, dp=dp, leaves=PIK_LEAVES_DEFAULT, leaf_dtype="bf16", side="engine", etp=tp if ep == 1 else 1
        ),
        backward_tier="none",
        capture_regime=capture_regime_from_vllm(vllm_config),
        score_temperature=(vllm_config.additional_config or {}).get("isoexec", {}).get("score_temperature", 1.0),
    )


def read_hf_config_dict(model_path: str) -> dict:
    """The checkpoint's RAW ``config.json`` (local dir or hub id). The vLLM ``hf_config`` object is not
    used: ``hf_overrides`` has replaced ``architectures`` with ours, and ``to_dict()`` adds transformers'
    defaults, both of which the strict importer would (rightly) refuse."""
    local = os.path.join(model_path, "config.json")
    if os.path.isfile(local):
        with open(local) as fh:
            return json.load(fh)
    from transformers.utils.hub import cached_file

    path = cached_file(model_path, "config.json")
    with open(path) as fh:
        return json.load(fh)


def model_config_for(model_path: str) -> ModelConfig:
    cfg = _CFG_CACHE.get(model_path)
    if cfg is None:
        import importlib
        from ...models import _folder_for

        raw = read_hf_config_dict(model_path)
        importer = importlib.import_module(f"isoexec.models.{_folder_for(raw)}")
        cfg = importer.config_from_hf(raw)
        _CFG_CACHE[model_path] = cfg
    return cfg


# ======================================================================================================
# install-time refusals
# ======================================================================================================


#: The two ``LogprobsMode`` members that make the returned logprob a DIFFERENT number from
#: ``log_softmax(logits)``: vLLM computes them after ``apply_logits_processors`` and after
#: ``apply_temperature`` (``v1/sample/sampler.py``), so a grammar mask or a top-k truncation is
#: already in the value. Named by literal rather than imported: the pinned wheel has no
#: ``PROCESSED_LOGPROBS_MODES`` tuple (it landed after this wheel), and an import of one would be an
#: ``ImportError`` at install rather than a refusal.
PROCESSED_LOGPROBS_MODES = ("processed_logits", "processed_logprobs")

#: The mode this host asks for, and the only one whose returned value is the contract's logprob.
#: ``raw_logits`` is pre-processor too, but it is not a logprob at all -- nothing normalizes it -- so
#: the gate's comparison against ``trainer_score`` would be comparing two different quantities.
ADMITTED_LOGPROBS_MODE = "raw_logprobs"

#: ``speculative_config.method`` values whose runner asks the model for Eagle3-style AUXILIARY hidden
#: states (``gpu_model_runner.py:595-612`` sets ``use_aux_hidden_state_outputs``, and ``:4285-4287``
#: then unpacks ``forward``'s return as a 2-tuple). Our ``forward`` returns one tensor; a deployment
#: that asked for these would get a TypeError deep in the runner rather than a refusal here.
AUX_HIDDEN_STATE_SPEC_METHODS = ("eagle3", "dflash", "extract_hidden_states")


def _model_row_kinds(cfg: ModelConfig | None) -> tuple[bool | None, bool | None]:
    """``(has GDN rows, has MoE rows)`` -- or ``(None, None)`` when the caller could not supply a config.

    ``None`` is not "no": every refusal that reads these treats an unknown answer as the refusing one,
    because the alternative is a deployment admitted on a fact nobody checked.
    """
    if cfg is None:
        return None, None
    rows = decoder_rows(cfg)
    # ``GDNRecord`` is the schema RECORD, not ``common.GDN`` (the nn.Module this file also imports).
    return any(isinstance(m, GDNRecord) for m, _ in rows), any(mlp.is_moe for _, mlp in rows)


def logits_gather_mode() -> str:
    """How vLLM's LogitsProcessor assembles the full vocabulary row at TP>1: ``"all_gather"`` (every
    rank holds the complete row, ``current_platform.use_all_gather()``), ``"gather"`` (rank 0 only),
    or ``"unavailable"`` when vLLM cannot be imported (a CPU harness). A platform method, not a
    config field, so it is read here and never defaulted inside a refusal."""
    try:
        from vllm.platforms import current_platform
    except ImportError:
        return "unavailable"
    return "all_gather" if bool(current_platform.use_all_gather()) else "gather"


def install_refusals(vllm_config, run_config: RunConfig, cfg: ModelConfig | None = None) -> list[str]:
    """Every reason this deployment may NOT host the unified model under the contract; empty = admit.

    Every vLLM config field is read as a plain attribute, never through a ``getattr`` default: a
    refusal that defaults is a refusal upstream can delete by renaming a field, silently (check 8
    rule 3, ``checks/lint.refusal_field_violations``). An ``AttributeError`` here is the correct,
    loud answer to "vLLM renamed the knob this refusal is about". Every name is pinned against the
    live wheel by ``tests/test_refusal_fields_cpu.py``.

    ``cfg`` is the canonical ``ModelConfig``; the two refusals that depend on which ROWS the model has
    (spec decode over GDN state, engine DP over a fixed-order expert combine) refuse when it is
    absent rather than admit.

    **Admitted here, and each is a deliberate reversal:**

    * ``enable_prefix_caching``. Design section 3.1: allowed, with ``mamba_cache_mode="align"`` --
      vLLM's joint lattice for a hybrid model -- which vLLM itself resolves from the model's
      ``supports_mamba_prefix_caching`` (False for this host) and which requires chunked prefill
      (``models/config.py:370-372`` asserts it). What this function checks is that the resolution
      landed where the contract needs it, not that the feature is off.
    * ``enable_chunked_prefill``. The cpr chain resumes a continuation chunk from the carried state;
      ``gdn_engine_patch.assert_engine_args_compatible`` owns that judgement and still runs.
    * **logit processors generally.** The blanket refusal was over-broad: under
      ``logprobs_mode="raw_logprobs"`` vLLM computes the returned logprobs BEFORE
      ``apply_logits_processors`` and before temperature, so a processor changes which token is
      SAMPLED and not what is REPORTED -- and the sampled token is an input to the trainer, not a
      number it must reproduce. The one exception is the grammar bitmask, which is applied to
      ``logits`` in the runner (``gpu_model_runner.py:4410``) before the sampler ever sees them, and
      it is refused on its own below.
    * ``scheduler_config.async_scheduling``. Deliberately unread: it reorders when the scheduler
      builds the next step's input, not what any kernel computes.
    """
    out: list[str] = []
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    speculative_config = vllm_config.speculative_config
    has_gdn, has_moe = _model_row_kinds(cfg)

    # --- what the engine RETURNS (A25) ------------------------------------------------------------
    mode = model_config.logprobs_mode
    if mode in PROCESSED_LOGPROBS_MODES:
        out.append(
            f"A25: logprobs_mode={mode!r} returns the logprob AFTER the logit processors and the "
            "temperature divide (v1/sample/sampler.py), so it is not log_softmax(logits) and a grammar "
            f"mask or a top-k truncation would be inside it; use {ADMITTED_LOGPROBS_MODE!r}"
        )
    elif mode != ADMITTED_LOGPROBS_MODE:
        out.append(
            f"A25: logprobs_mode={mode!r} is pre-processor but is not a logprob -- nothing normalizes "
            f"it -- so it cannot be compared against the trainer's scoring chain; use {ADMITTED_LOGPROBS_MODE!r}"
        )
    full_distribution_comparison = bool(
        (vllm_config.additional_config or {}).get("isoexec", {}).get("full_distribution_comparison", False)
    )
    if model_config.max_logprobs == -1 and not full_distribution_comparison:
        out.append(
            "max_logprobs=-1 asks vLLM for the WHOLE vocabulary per row on every request; the host "
            "scores the trainer's own tokens (SamplingParams.logprob_token_ids) and a full-vocabulary "
            "return is a different memory and transport regime that nothing here is sized for"
        )
    if full_distribution_comparison and parallel_config.tensor_parallel_size != 1:
        # The full row is produced by the V1 Sampler hook, which sees the logits AFTER the
        # LogitsProcessor gathered the vocab-parallel shards (rank order = token-id order, then
        # pruned to org_vocab_size). Under all-gather every TP rank holds that complete [N, V] row,
        # so the TP=1 full-row entry (rowinv_full_logprobs, world=1) serves unchanged and every
        # rank's census attests it. A gather-to-rank-0 platform would leave the other ranks with
        # no row to serve (logits=None), which the evidence contract cannot attribute; refuse it.
        gather = logits_gather_mode()
        if gather != "all_gather":
            out.append(
                f"full_distribution_comparison at tensor_parallel_size={parallel_config.tensor_parallel_size} "
                f"requires the LogitsProcessor to all-gather the vocab shards on every rank "
                f"(current_platform.use_all_gather()); this platform reports {gather!r}"
            )
    if vllm_config.use_v2_model_runner:
        # vLLM resolves Model Runner V2 by default for a dense attention-only architecture
        # (config/vllm.py::use_v2_model_runner). Its sampler (v1/worker/gpu/sample) never calls
        # Sampler.compute_logprobs, and its runner is not the GPUModelRunner whose sample_tokens
        # carries the engagement check, so the hooks install and never engage: the engine would
        # return vLLM's own log-softmax, one fp32 ULP away from the trainer's row on some rows.
        out.append(
            "vLLM resolved Model Runner V2 (VllmConfig.use_v2_model_runner); the full-row "
            "Sampler.compute_logprobs hook and the sample_tokens engagement check live on the V1 "
            "GPUModelRunner and are never reached under V2, so the returned logprobs would be vLLM's "
            "own normalizer. Set VLLM_USE_V2_MODEL_RUNNER=0 (ISOEXEC_VLLM_ENV pins it); a feature that "
            "forces V2 (prefill context parallelism, dspark/DFlash2 drafts, diffusion) is not hosted"
        )
    backend = vllm_config.structured_outputs_config.backend
    if backend != "auto":
        out.append(
            f"structured outputs are pinned to the {backend!r} grammar backend; the grammar bitmask is "
            "applied to `logits` IN PLACE in the runner (gpu_model_runner.py:4410 -> "
            "structured_output/utils.apply_grammar_bitmask) BEFORE the sampler computes raw_logprobs, "
            "so the returned logprob would carry the mask. Lift path: return the mask with the rollout"
        )

    # --- what the attention path is allowed to be (A36) -------------------------------------------
    if not model_config.disable_cascade_attn:
        out.append(
            "cascade attention splits one query's KV into a shared-prefix pass and a suffix pass and "
            "combines them, which is a different reduction from the single varlen pass the CUSTOM "
            "backend discharges; vLLM disables it under VLLM_BATCH_INVARIANT itself (config/vllm.py:"
            "1390-1394), so reaching here means a deployment opted back in"
        )
    kv_dtype = str(cache_config.cache_dtype)
    model_dtype = model_config.dtype
    if kv_dtype not in ("auto", "bfloat16") or model_dtype != torch.bfloat16:
        out.append(
            f"A36: attention.core kv_dtype is pinned {KV_DTYPE} (this refuses every fp8/nvfp4 KV cache); "
            f"cache_dtype={kv_dtype!r} model dtype={model_dtype}"
        )

    # --- topology (A8) ----------------------------------------------------------------------------
    tp = int(parallel_config.tensor_parallel_size)
    pp = int(parallel_config.pipeline_parallel_size)
    dp = int(parallel_config.data_parallel_size)
    world = int(parallel_config.world_size)
    if pp != 1:
        # ADMITTED as a stage partition. A pipeline stage is a contiguous slice of the same Stack
        # (``parallel.slice_stage``, the cut the Megatron stage makes); the boundary moves the [T, H]
        # residual stream between stages as bytes (vLLM's send/recv of ``IntermediateTensors``, and at
        # TP>1 a slice-per-rank send + rank-ordered all-gather of a stream that is bitwise replicated
        # over the TP group), so no reduction changes and the last stage's rows are the PP=1 rows.
        # What is refused is what a stage cut cannot express yet.
        if cfg is None:
            out.append(
                f"A8: engine pipeline parallel (pipeline_parallel_size={pp}) plans its stages from the model's "
                "rows, and the canonical config is unknown here, which refuses"
            )
        else:
            if cfg.tied_head:
                out.append(
                    f"A40: a tied embedding/head across engine pipeline stages (pipeline_parallel_size={pp}) needs "
                    "a head-stage replica of the embedding and a weight sync that writes both; refused, as on the "
                    "trainer"
                )
            if pp > n_decoder(cfg):
                out.append(
                    f"A8: engine pipeline parallel (pipeline_parallel_size={pp}) exceeds the model's "
                    f"{n_decoder(cfg)} decoder rows; a stage with no rows is not a stage"
                )
        if speculative_config is not None:
            out.append(
                f"speculative decoding under engine pipeline parallel (pipeline_parallel_size={pp}, method="
                f"{speculative_config.method!r}): the draft rows colocate with the head stage and no gate has run "
                "a draft over a staged target"
            )
    owned_ep = int(run_config.placement.ep)
    if dp != 1:
        if has_moe is True and owned_ep == dp * tp:
            # DP over an MoE model WITH this host's own expert parallelism across the DP ranks: the
            # combine order is owned by Placement (fixed ascending-expert fold), and vLLM keeps the DP
            # ranks in lockstep for a model its config classifies as MoE (DPEngineCoreProc runs a dummy
            # batch on an idle rank). Both halves are checked: the classification here, the live group
            # in _placement().
            if not model_config.is_moe:
                out.append(
                    f"engine expert parallelism over data_parallel_size={dp}: vLLM does not classify this "
                    "checkpoint as MoE (model_config.is_moe is false), so its DP engine cores would run "
                    "independently and the expert dispatch collectives would not pair"
                )
        elif has_moe is not False:
            out.append(
                f"A8: engine data parallel over an MoE model makes the expert combine a non-fixed-order "
                f"collective (data_parallel_size={dp}"
                + ("; the model's rows are unknown here, which refuses)" if has_moe is None else ")")
                + f" unless this host's own expert parallelism spans the DP ranks (engine_ep = DP x TP = {dp * tp}, "
                f"got {owned_ep})"
            )
        elif os.environ.get("ISOEXEC_ENGINE_DENSE_DP") != "1":
            out.append(
                f"A8: engine data parallel is admissible for a dense model in principle -- DP padding is "
                f"bit-harmless under batch invariance -- but it is refused (data_parallel_size={dp}) unless the "
                "deployment declares ISOEXEC_ENGINE_DENSE_DP=1 and attests per-replica served rows at every "
                "weight version (integrations/skyrl/config.py::engine_args sets it for SkyRL)"
            )
    if parallel_config.enable_expert_parallel or parallel_config.enable_eplb:
        out.append(
            f"vLLM's own expert parallelism is refused (enable_expert_parallel="
            f"{parallel_config.enable_expert_parallel}, enable_eplb={parallel_config.enable_eplb}, "
            f"all2all_backend={parallel_config.all2all_backend!r}): the contracted `moe.combine` is a "
            "fixed-order fp32 sum whose order this host owns through Placement, not an all2all vLLM "
            "schedules"
        )
    if parallel_config.enable_dbo:
        out.append(
            f"dual batch overlap splits a batch into microbatches (enable_dbo=True, ubatch_size="
            f"{parallel_config.ubatch_size}), which changes the shapes every reduction sees within a step"
        )
    cp = int(parallel_config.decode_context_parallel_size)
    pcp = int(parallel_config.prefill_context_parallel_size)
    if cp != 1 or pcp != 1:
        out.append(
            f"context parallelism splits one sequence's KV across ranks and re-combines the attention "
            f"partials (decode_context_parallel_size={cp}, prefill_context_parallel_size={pcp}); the "
            "CUSTOM backend's forward asserts dcp_world_size == 1"
        )
    if world != tp * pp:
        out.append(f"A8: the vLLM worker world ({world}) must be exactly TP x PP ({tp} x {pp})")

    # --- features that reinterpret weights or state -----------------------------------------------
    if vllm_config.lora_config is not None:
        out.append("A31: engine LoRA (unmerged base + A.B) is a different rounding schedule; v1 is merged-only")
    if vllm_config.kv_transfer_config is not None:
        out.append(
            "a KV connector moves KV pages in and out of this engine from another process; the pages "
            "this host reads through the block table must be the ones its own forward wrote"
        )
    if speculative_config is not None:
        method = speculative_config.method
        if method in AUX_HIDDEN_STATE_SPEC_METHODS:
            out.append(
                f"speculative method {method!r} makes the runner ask the model for auxiliary hidden "
                "states (gpu_model_runner sets use_aux_hidden_state_outputs and unpacks `forward`'s "
                "return as a 2-tuple); this host's forward returns the one [T,H] stream"
            )
        if has_gdn is not False:
            out.append(
                f"A7: speculative decoding over GDN rows advances the recurrent state by tokens that may "
                f"be rejected, and the cpr state machine has no rollback (method={method!r}, "
                f"num_speculative_tokens={speculative_config.num_speculative_tokens}"
                + ("; the model's rows are unknown here, which refuses)" if has_gdn is None else ")")
            )

    # --- prefix caching + chunked prefill: ADMITTED, and checked where they land -------------------
    prefix_caching = bool(cache_config.enable_prefix_caching)
    chunked = bool(scheduler_config.enable_chunked_prefill)
    mamba_cache_mode = cache_config.mamba_cache_mode
    if prefix_caching and has_gdn is not False:
        if mamba_cache_mode != "align":
            out.append(
                f"prefix caching over GDN rows is admitted only in vLLM's align lattice "
                f"(mamba_cache_mode={mamba_cache_mode!r}): 'all' would cache a state at every "
                "block boundary, which this host's chunk-anchored state machine does not produce, and "
                "'none' with prefix caching on means the attention rows would reuse a prefix the GDN "
                "rows did not"
            )
        elif not chunked:
            out.append(
                "mamba_cache_mode='align' requires chunked prefill (vLLM asserts it at "
                "models/config.py:370-372): align caches the state of the last token of each SCHEDULER "
                "STEP, so a whole-prompt prefill has no step boundary to cache at"
            )

    # --- the RunConfig describes THIS deployment ---------------------------------------------------
    if run_config.placement.tp != tp:
        out.append(
            f"RunConfig.placement.tp={run_config.placement.tp} disagrees with the engine tensor_parallel_size={tp}"
        )
    if owned_ep != 1:
        # This host's own expert parallelism: the first qualified shape is eager, single-stage, over the
        # engine's DP ranks. Everything else it could compose with is refused until it has its own gate.
        if has_moe is not True:
            out.append(f"engine expert parallelism (ep={owned_ep}) needs a model with MoE rows; this one has none")
        if owned_ep != dp * tp:
            out.append(
                f"engine expert parallelism: ep={owned_ep} must equal data_parallel_size x tensor_parallel_size = "
                f"{dp} x {tp} (the EP group vLLM builds is its DP x TP ranks)"
            )
        if pp != 1:
            out.append(f"engine expert parallelism under pipeline stages (pipeline_parallel_size={pp}) has no gate")
        if speculative_config is not None:
            out.append("engine expert parallelism with speculative decoding has no gate")
        if capture_regime_from_vllm(vllm_config) != "none":
            out.append(
                "engine expert parallelism is qualified eager only: a captured graph would freeze the "
                "variable-split all-to-all's sizes"
            )
        # Chunked prefill is NOT refused: it is vLLM's V1 default and every qualified deployment of this
        # host runs with it on; it changes which tokens share a step, which the row-invariant expert
        # kernels already have to tolerate with or without expert parallelism (I06-a01 refused itself here).
        if cache_config.enable_prefix_caching:
            out.append(
                "engine expert parallelism is qualified without prefix caching "
                f"(enable_prefix_caching={cache_config.enable_prefix_caching})"
            )
    if run_config.host != HOST:
        out.append(f"RunConfig.host={run_config.host!r} is not {HOST!r}")
    # CAPTURE. Not a blanket veto: capture is the runtime's decision and the model's job is to be
    # compatible with it (design section 2.9, "Capture -- host-owned"). What is refused is the ONE
    # mode that would take a numerics decision away from the contract.
    #
    # `piecewise` is that mode. vLLM: "piecewise cudagraphs require piecewise compilation
    # (mode=VLLM_COMPILE and non-empty splitting_ops), full cudagraphs are supported with and without
    # compilation" (vllm/config/compilation.py). VLLM_COMPILE puts Inductor between our op bindings
    # and the GPU, and Inductor generates float code: it is free to re-associate the chains the
    # contract pins, and shape-specialized compiled kernels are what produced the TP=2 gated-norm bug
    # the bridge recorded. Design 2.9 says "Compile == eager ... therefore piecewise capture is safe",
    # but it says so CONDITIONED on the pointwise glue compiling under the pinned Inductor config, and
    # nothing in `ops/` registers a `torch.library` custom op yet -- so the precondition is
    # unimplemented, not merely unmeasured. Refuse until there is a compiled-vs-eager bitwise test.
    #
    # `full` is admitted: FULL / FULL_DECODE_ONLY need no compilation at all, so the captured graph
    # replays the very instruction stream the eager pass emitted.
    if run_config.capture_regime == "piecewise":
        out.append(
            "capture_regime='piecewise' requires vLLM's piecewise COMPILATION (mode=VLLM_COMPILE + "
            "splitting_ops), which puts Inductor between the contracted op bindings and the GPU; no op "
            "in ops/ is a torch.library custom op yet, so Inductor may re-associate pinned float chains. "
            "Use cudagraph_mode=FULL_DECODE_ONLY (CompilationMode.NONE), which captures without compiling"
        )
    engine_regime = capture_regime_from_vllm(vllm_config)
    if run_config.capture_regime != engine_regime:
        out.append(
            f"RunConfig.capture_regime={run_config.capture_regime!r} disagrees with the regime this "
            f"engine resolved ({engine_regime!r}, from compilation_config.cudagraph_mode); the RunConfig "
            f"was pinned against a different deployment"
        )

    # --- the GDN state machine's own judgement -----------------------------------------------------
    # Consulted only when the model HAS GDN rows (or when the caller could not say, which is the
    # refusing answer): its subject is what a continuation chunk or a reused prefix does to
    # ``ssm_state``, and an attention-only model has none. That is what makes the attention-only
    # config the first place prefix caching lands (design section 3.1; M5-M7 plan section 7.1 V11).
    capturing = run_config.capture_regime != "none"
    if has_gdn is not False and (prefix_caching or chunked or capturing):
        # The cpr state machine supports continuations only under its own resume flag, and it has its
        # own judgement about CUDA graphs; the existing engine compatibility assert owns both (it
        # reads the installer's flags). `capturing` comes from the capture REGIME, i.e. from
        # `cudagraph_mode`, so this assert is asked about the deployment vLLM actually resolved.
        # Under cpr the assert also INSTALLS the lazy resync driver as a side effect, which is what
        # makes decode capturable, so a capturing build has to reach it -- hence `or capturing`.
        # Both feature flags are now passed as they ARE rather than as constants: this function no
        # longer refuses them up front, so the state machine is the one that gets to answer.
        try:
            from .gdn_engine_patch import assert_engine_args_compatible

            assert_engine_args_compatible(
                {
                    "enable_prefix_caching": prefix_caching,
                    "enable_chunked_prefill": chunked,
                    "speculative_config": None,
                },
                capturing=capturing,
            )
        except Exception as e:  # noqa: BLE001 -- the refusal text is the evidence
            out.append(f"engine args: {e}")
    from .sequence_parallel import install_refusals as sequence_parallel_refusals

    out.extend(sequence_parallel_refusals(vllm_config, cfg))
    return out


# ======================================================================================================
# the engine OpTable: the reference host's kernels + the two engine seams
# ======================================================================================================


def _unbound_attention(*args, **kwargs):
    raise BindingError("attention.core.gqa reached before the host bound this layer's paged attention (bind() not run)")


def _unbound_gdn_core(*args, **kwargs):
    raise BindingError("gdn.core reached before the host bound this layer's cpr state pool (bind() not run)")


def lm_head_slice_sampled_rows(h: torch.Tensor) -> torch.Tensor:
    """``logprobs.lm_head_slice:sampled_rows``: vLLM has already sliced the sampled rows with its own
    ``logits_indices`` (``gpu_model_runner`` indexes the hidden states before calling
    ``compute_logits``), so the op is the identity and only NAMES the site-asymmetry against the
    trainer's ``identity`` -- the equivalence it owes is row-subset invariance of the head GEMM, which
    ``gate_vllm_engine`` measures end to end every run."""
    return h


def gather_vocab(logits_local: torch.Tensor, group) -> torch.Tensor:
    """All-gather a vocab-parallel logits shard along the vocab dim in rank order (a byte copy)."""
    if group is None:
        return logits_local
    world = torch.distributed.get_world_size(group=group)
    if world == 1:
        return logits_local
    parts = [torch.empty_like(logits_local) for _ in range(world)]
    torch.distributed.all_gather(parts, logits_local.contiguous(), group=group)
    return torch.cat(parts, dim=-1)


def log_softmax_rowinv_full(
    logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0, *, group=None
):
    """The engine's logprob chain as a callable: ``rowinv_full_logprobs`` (the same leaf-tree denominator
    the V1 Sampler hook runs) on ``logits / T``, gathered at ``targets`` when given (A25: before any
    truncation). ``group`` is shard()'s vocab-parallel seam: the local shard is gathered to the full row
    first (the engine's sampler always sees the gathered row; leaf boundaries depend only on G). The live
    site in a vLLM worker is the Sampler hook; this binding serves harnesses."""
    from ...ops.logprobs.rowinv import rowinv_full_logprobs

    logits_fp32 = gather_vocab(logits_fp32, group)
    # The divide is the engines' divide, by a float32 tensor -- see common.stack.temperature_divide.
    x = temperature_divide(logits_fp32, temperature)
    full = rowinv_full_logprobs(
        x, src_dtype=x.dtype, reference=lambda: torch.log_softmax(x, dim=-1, dtype=torch.float32)
    )
    if full is None:
        raise RuntimeError("rowinv declined the full-row layout; refusing to serve silently different bits")
    if targets is None:
        return full
    return full.gather(-1, targets.to(torch.long).unsqueeze(-1)).squeeze(-1)


def engine_fused_norm_rope(entries: dict, base: OpTable, cfg: ModelConfig) -> None:
    """Rebind ``rope.apply`` and the zero-centred norm sites to the fused engine twins, IN PLACE.

    These four kernels are ours (``ops/rope/rope_fused``, ``ops/norms/fused_outnorm``); each declares
    ``bitwise_equal_to`` the eager impl it replaces in its own ``_register.py``, and the contract's
    engine half has always named them (``models/build_contract.py``: ``rope.apply`` and
    ``norms.rms.*`` / ``norms.gated_out`` are ``_split(eager, fused)``). They stopped being bound
    when the bridge died: their installers reach the engine by patching a megatron module and by a
    mark stamped on ``freqs`` -- two seams a unified host has neither of. The table IS the seam here,
    which is also why it is the right one: ``OpBinding.impl_id`` is what ``record_installs`` attests,
    so binding through the table closes the fingerprint obligation and swapping the kernel behind a
    monkeypatch would not.

    ``norms.qk`` is deliberately left eager: the contract names ``eager_zero_centered`` on BOTH sides
    there (``_qk_rule``), so fusing it would open a refusal rather than close one.

    Each binding keeps the eager callable as its shape fallback, so an unsupported width runs the
    reference oracle's own function rather than a private transcription of it.
    """
    from ...ops.norms.fused_outnorm import (
        engine_gated_out_zero_centered,
        engine_rms_zero_centered,
    )
    from ...ops.rope.rope_fused import engine_rope_apply

    r = base["rope.apply"]
    entries["rope.apply"] = OpBinding(engine_rope_apply(r.fn), "fused", pins=dict(r.pins or {}))
    if cfg.norm != "rms_zero_centered":
        # `fused` is the zero-centred kernel (`1.0 + weight` formed in registers) and `_norms_rule`
        # names `eager_torch_rms` on BOTH sides for a plain-gamma model. Binding it there would run a
        # different function AND open a refusal.
        return
    for op_id in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"):
        b = base[op_id]
        entries[op_id] = OpBinding(engine_rms_zero_centered(b.fn), "fused", pins=dict(b.pins or {}))
    g = base["norms.gated_out"]
    entries["norms.gated_out"] = OpBinding(engine_gated_out_zero_centered(g.fn), "fused", pins=dict(g.pins or {}))


def engine_fused_moe(entries: dict, base: OpTable, cfg: ModelConfig) -> None:
    """Bind the two MoE regions the contract's engine half has always named: ``moe.route_mechanics``
    -> ``fused_o2`` and ``moe.expert_mlp`` -> ``fused``.

    Same class as ``engine_fused_norm_rope`` and closed the same way. Both kernels are in this tree
    and both declare ``bitwise_equal_to`` the eager impl they replace; both stopped being bound when
    the bridge died, because both installers reach the engine through a seam a unified host does not
    have -- ``mark_engine_router_o2`` walks megatron ``router`` / ``token_dispatcher`` submodules,
    and ``install_fused_experts`` rebinds ``SequentialMLP.forward`` and reads ``local_experts`` off
    it. Neither exists on this path, so neither installer has a caller and no flag could turn them
    on. The table is the seam, and it is the right one: ``OpBinding.impl_id`` is the string
    ``record_installs`` attests, so a monkeypatch would move the kernel and leave the ledger red.

    ENGINE-ONLY BY CONSTRUCTION -- only the vLLM/SGLang wrapper builds this table -- which also
    removes the hazard both installers were fenced against: neither kernel has an
    ``autograd.Function``, and a class-level rebind under ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` would
    reach the trainer and sever the MoE backward while the forward-only gate stayed green.

    Each binding keeps ``base[op].fn`` -- the reference oracle's own callable -- as its fallback, so
    a shape either kernel declines runs the twin the manifest's ``bitwise_equal_to`` points at, bit
    for bit, rather than a private transcription of it.

    Skipped entirely for a dense config: a model with no MoE record has neither region in the table.
    """
    if "moe.route_mechanics" not in base or "moe.expert_mlp" not in base:
        return
    from ...ops.moe.moe_fused_experts import engine_expert_mlp_fused
    from ...ops.moe.moe_router_o2_kernel import engine_route_mechanics_o2

    m = base["moe.route_mechanics"]
    if m.impl_id != "sigmoid_noaux_bias_select":
        entries["moe.route_mechanics"] = OpBinding(engine_route_mechanics_o2(m.fn), "fused_o2", pins=dict(m.pins or {}))
    e = base["moe.expert_mlp"]
    if e.impl_id == "cuda_wgmma_v1":
        entries["moe.expert_mlp"] = e
        return
    # `leaves` is the ETP=1 fc2 leaf count the contract pins on this very entry; `shard()` divides it
    # by ETP and hands the result back through the `n_leaves` seam at ETP>1.
    leaves = int((e.pins or {}).get("leaves", 8))
    entries["moe.expert_mlp"] = OpBinding(
        engine_expert_mlp_fused(e.fn, default_leaves=leaves), "fused", pins=dict(e.pins or {})
    )


def engine_shared_expert_owner(eager_fn):
    """``moe.shared_expert`` for the engine table: the eager ``shared_expert_megatron`` (impl id
    ``eager``, unchanged -- every GEMM of the region is still the eager one) that can hand its fc2
    K-reduction to the owner combine.

    ``row_parallel`` is the seam ``shard()`` fills. Given the eager seam (``make_row_parallel``, or
    the TP=1 default) this IS ``eager_fn``. Given ``make_row_parallel_partial`` -- marked
    ``partial_only``, what ``sharded_op_table`` hands out at the owner placement -- it runs the same
    fc1 + glu (``shared_expert_glu``, the one transcription both share), the same fc2 leaf GEMM over
    this rank's K-shard with the store aimed at the owner combine's symmetric buffer when the sink
    grants one, and the same bf16 sigmoid gate, and returns a ``SharedExpertPartial`` carrying the
    seam's own ``finish`` -- so ``.eager()`` is the eager answer bit for bit, and the combine either
    executes that tree per owned token or calls ``finish``. The ``accepts_partial_row_parallel`` mark
    is what ``sharded_op_table`` checks before it defers the tree.

    Both paths fill ``shared_expert_glu``'s ``epilogue`` seam with the bridge's one-launch glu
    (``moe_preamble_o12.engine_shared_glu_epilogue``: ``fused_shared_glu`` admitted per width by an
    int16 compare against the eager chain, eager on refusal and under capture-before-admission). The
    kernel was in this tree and live on the bridge under MOE_PREAMBLE_O12=1; its installer rebound
    ``SharedExpertMLP.forward`` on mcore instances and had no unified caller."""
    import inspect

    from ...common.moe.layer import SharedExpertPartial
    from ...ops.moe.moe_preamble_o12 import engine_shared_glu_epilogue
    from ..eager.host import (
        row_parallel_trainer,
        shared_expert_gate_score,
        shared_expert_glu,
        shared_glu_epilogue,
    )

    # The glu seam: the bridge's one-launch `_glu_kernel` (MOE_PREAMBLE_O12), admitted per width
    # against the eager chain it replaces. Handed to the eager twin too (TP=1), when it takes it --
    # the A19 reference oracle's `ref_shared_expert` does not, and keeps its own glu.
    glu = engine_shared_glu_epilogue(shared_glu_epilogue)
    try:
        eager_takes_glu = "glu_epilogue" in inspect.signature(eager_fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - a callable with no introspectable signature
        eager_takes_glu = False

    def shared(x, gate, up, down, expert_gate, *, row_parallel=row_parallel_trainer):
        if not getattr(row_parallel, "partial_only", False):
            if eager_takes_glu:
                return eager_fn(x, gate, up, down, expert_gate, row_parallel=row_parallel, glu_epilogue=glu)
            return eager_fn(x, gate, up, down, expert_gate, row_parallel=row_parallel)
        from ...ops.moe.moe_pik_combine_owner import stage_shared_partial

        h = shared_expert_glu(x, gate, up, epilogue=glu)
        T, H = int(h.shape[0]), int(down.shape[0])
        dst = stage_shared_partial(T, H, row_parallel.wire_dtype(), row_parallel.group, x.device)
        part = row_parallel(h, down, out=dst)
        g = shared_expert_gate_score(x, expert_gate) if expert_gate is not None else None
        return SharedExpertPartial(partial=part, gate=g, finish=row_parallel.finish)

    shared.__name__ = shared.__qualname__ = "engine_shared_expert_owner"
    shared.accepts_partial_row_parallel = True  # type: ignore[attr-defined]
    return shared


def engine_owner_moe(entries: dict, base: OpTable, cfg: ModelConfig) -> None:
    """Bind ``moe.combine`` to the OWNER COMBINE (``ops/moe/moe_pik_combine_owner.engine_combine_owner``)
    and ``moe.shared_expert`` to its owner-aware twin. Impl ids unchanged -- ``pik_leaf_tree`` and
    ``eager`` -- because the FUNCTION is unchanged: the same fixed leaf tree, the same k-order fp32
    fold, the same bf16 root round of the shared expert, the same single round of the sum, executed
    for each token by the rank that owns it instead of by every rank, over one symmetric-memory push
    instead of a [P,H] tree all-reduce plus a second all-reduce for the shared expert's fc2.

    Same class as ``engine_fused_moe`` and closed the same way. The bridge ran this (its recipe set
    ISOEXEC_MOE_PIK_OWNER_COMBINE=1 and MOE_SHARED_OWNER_FUSION=1), through two mcore instance
    seams a unified host does not have -- a dispatcher mark the ``combine`` wrapper looked for, and a
    ``SharedExpertMLP.forward`` rebind that stashed the shared partial on that dispatcher. Both died
    with the bridge; the kernels stayed and never ran, and the flag's default of "1" turned nothing
    on. The table is the seam: this binding exposes ``owner_group``, and ``runtimes/parallel.py::
    sharded_op_table`` -- seeing it -- defers both fc2 cross-rank trees to the combine at ETP>1 / EP=1
    and hands it the group. At TP=1 (and on any table the placement did not wire) both bindings ARE
    the eager callables they wrap.

    ENGINE-ONLY BY CONSTRUCTION (only the vLLM/SGLang wrappers build this table), and bit-neutral by
    MEASUREMENT: every geometry is admitted by an int16 compare of the two compositions on live
    operands with a group-wide verdict before it is served, and refused geometries run the in-place
    trees. ``OpBinding.impl_id`` is what ``record_installs`` attests; the pins say where the trees run."""
    if "moe.combine" not in base or "moe.expert_mlp" not in base:
        return
    from ...ops.moe.moe_pik_combine_owner import engine_combine_owner

    c = base["moe.combine"]
    entries["moe.combine"] = OpBinding(
        engine_combine_owner(c.fn), c.impl_id, subsumes=c.subsumes, pins=dict(c.pins or {})
    )
    if "moe.shared_expert" in base:
        se = base["moe.shared_expert"]
        entries["moe.shared_expert"] = OpBinding(
            engine_shared_expert_owner(se.fn),
            se.impl_id,
            subsumes=se.subsumes,
            # An extra key the comparator does not read, like `seams`: it says which launch computes
            # the region's glu, not what the region computes.
            pins={**dict(se.pins or {}), "glu_epilogue": "fused_o12_admitted"},
        )


def engine_op_table(cfg: ModelConfig, base: OpTable, *, chunk_size: int | None = None) -> OpTable:
    """``base`` (the reference host's table) with the engine seams: ``conv.short`` leaves the table
    (``gdn.core`` SUBSUMES it -- the cpr state machine owns the conv, its state, and the core), the two
    seam ops become per-layer placeholders until ``bind()``, the head-slice / log_softmax stages
    take their engine impl ids, the rope / zero-centred-norm sites (``engine_fused_norm_rope``)
    and the two MoE sites (``engine_fused_moe``) take the fused engine kernels the contract names,
    and ``moe.combine`` / ``moe.shared_expert`` take the owner combine (``engine_owner_moe``)."""
    C = chunk_size if chunk_size is not None else (cpr_chunk_size(cfg) if gdn_rows(cfg) else None)
    entries = {k: base[k] for k in base.op_ids() if k not in ("conv.short", "gdn.l2norm", "gdn.gating")}
    engine_fused_norm_rope(entries, base, cfg)
    engine_fused_moe(entries, base, cfg)
    engine_owner_moe(entries, base, cfg)
    entries["attention.core.gqa"] = OpBinding(
        _unbound_attention, PagedAttentionBinding.impl_id, pins=dict(PagedAttentionBinding.pins)
    )
    entries["gdn.core"] = OpBinding(
        _unbound_gdn_core,
        "native_fused_sigmoid",
        subsumes=("conv.short", "gdn.l2norm", "gdn.gating"),
        pins={"kernel": "cpr", "state": "cpr_pool", "chunk_size": C, "ssm_state_dtype": "fp32"},
    )
    entries["logprobs.lm_head_slice"] = OpBinding(lm_head_slice_sampled_rows, "sampled_rows")
    lp = base["logprobs.log_softmax"]
    entries["logprobs.log_softmax"] = OpBinding(log_softmax_rowinv_full, "rowinv_leaftree", pins=dict(lp.pins))
    return OpTable(entries)


# ======================================================================================================
# the GDN state layer (vLLM-visible MambaBase; owns nothing but the pool and the metadata seam)
# ======================================================================================================


def _state_layer_base():
    """``(nn.Module, MambaBase)`` -- MambaBase is imported lazily so this module imports without vLLM."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    return MambaBase


_STATE_CLS = None


def state_layer_cls():
    """Build ``GDNStateLayer`` on first use. It must genuinely subclass ``MambaBase``: vLLM
    enumerates KV-cache layers by ``isinstance`` (``get_kv_cache_spec``)."""
    global _STATE_CLS
    if _STATE_CLS is not None:
        return _STATE_CLS
    MambaBase = _state_layer_base()
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    class GDNStateLayer(nn.Module, MambaBase):
        """One GDN record's engine state: the cpr pool (fp32 entry chain + open-chunk buffers + conv
        window), vLLM's mamba pages as the slot-id source, and the ``gdn.core`` call routed through the
        old engine's state machine (``gdn_engine_patch.gdn_layer_core``).

        The pool is built HERE, in ``__init__``, and every device tensor in it is a registered buffer
        (design 00 section 2.5 "Pools": *allocated in materialize as a registered buffer, never lazily
        on first forward*). Two engine mechanisms depend on that and on nothing else:

        * **weight accounting.** ``gpu_worker`` measures the memory an engine's weights cost as the
          delta across ``load_model``, and sizes the KV cache with what is left. A pool built on the
          first forward is invisible to that measurement and is then taken out of the KV budget at
          runtime instead -- the pool is real either way, so the only question is whether vLLM knows
          about it when it does the arithmetic. Moving the allocation MOVES the reported KV block
          count. That is the point, not a regression.
        * **sleep/wake.** Registered buffers retain ownership across sleep. Ordinary buffers
          follow vLLM's snapshot/restore path. Exclusive CPR arenas have their own discard-only
          cumem tag; the sleep adapter excludes their registered views from CPU snapshots and
          remaps/zeros them at KV wake. A weights-only wake must never restore their unmapped pages.

        And spec collection becomes trivially idempotent: ``get_kv_cache_spec`` (inherited from
        ``MambaBase``) reads only ``get_state_shape``/``get_state_dtype``, both pure over the
        projection, and vLLM runs it twice on a cudagraph startup (``v1/engine/core.py``, then
        ``gpu_model_runner``). With a lazy pool the two runs straddled a build.
        """

        def __init__(self, *, vllm_config, prefix: str, mixer: GDN, projection: ProjectedGDNState, min_pages: bool):
            super().__init__()
            self.prefix = prefix
            self._mixer = [mixer]  # a list, not a submodule: the mixer's params must not be double-registered
            self.projection = projection
            self.min_pages = bool(min_pages)
            self.chunk_size = int(mixer.chunk_size)
            self.max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
            self.kv_cache = (torch.tensor([]), torch.tensor([]))
            ctx = vllm_config.compilation_config.static_forward_context
            if prefix in ctx:
                raise ValueError(f"duplicate layer name {prefix!r} in vLLM's static forward context")
            ctx[prefix] = self
            # name on the pool -> name of the buffer registered for it, filled by `_register_pool_tensor`
            # WHILE the pool constructor runs (see `_build_pool`).
            self._pool_buffers: dict[str, str] = {}
            self._cc = self._build_pool()

        # -- vLLM's MambaBase protocol ------------------------------------------------------------------
        @property
        def mamba_type(self):
            return MambaAttentionBackendEnum.GDN_ATTN

        def get_state_shape(self):
            if self.min_pages:
                from ...ops.gdn.gdn_ops import GDN_CPR_MIN_STATE_SHAPES

                return GDN_CPR_MIN_STATE_SHAPES
            return (self.projection.conv_shape, self.projection.ssm_shape)

        def get_state_dtype(self):
            from ...common.vocabulary import torch_dtype

            return (torch_dtype(self.projection.conv_dtype), torch_dtype(self.projection.ssm_dtype))

        # -- the pool ---------------------------------------------------------------------------------------
        def pool(self):
            return self._cc

        def _build_pool(self):
            """Allocate this layer's cpr pool. Called once, from ``__init__``, after ``shard()``.

            Every size comes from the LIVE sharded parameters (``m.k``/``m.v`` head counts) and from
            ``max_num_seqs``; nothing here needs vLLM's kv_cache, which is bound later. The slot->row
            map starts with the ``ISOEXEC_GDN_SLOT_MAP_SIZE`` reservation.
            The native cache-initialization boundary finalizes it against resolved
            ``num_blocks`` after profiling and before capture. Its address is then
            frozen; the forward audit refuses any later incompatible KV geometry.
            """
            from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE

            from ...ops.gdn.gdn_cpr_state import build_cpr_gdn

            if int(FLA_CHUNK_SIZE) != self.chunk_size:
                raise BindingError(
                    f"{self.prefix}: GDN.chunk_size {self.chunk_size} != the cpr kernel's pinned chunk {FLA_CHUNK_SIZE}"
                )
            m = self._mixer[0]
            conv_weight = m.conv_w.squeeze(1)  # [D, W]
            if conv_weight.is_meta:
                raise BindingError(
                    f"{self.prefix}: the pool is allocated in __init__ and sized off the LIVE parameters, "
                    "so the state layer must be constructed after shard() (bind(), not build)"
                )
            dk, dv = m.dk, m.dv
            hk_local = int(m.k.shape[0]) // dk  # the LIVE (sharded) head counts, off the parameters
            hv_local = int(m.v.shape[0]) // dv
            cc = build_cpr_gdn(
                max_num_seqs=self.max_num_seqs,
                chunk_size=self.chunk_size,
                on_alloc=self._register_pool_tensor,
                conv_weight=conv_weight,
                conv_bias=None,
                A_log=m.A_log,
                dt_bias=m.dt_bias,
                num_k_heads=hk_local,
                head_k_dim=dk,
                num_v_heads=hv_local,
                head_v_dim=dv,
                activation="silu",
                dtype=conv_weight.dtype,
                device=conv_weight.device,
            )
            # Decode stays pure device work; boundaries are serviced pre-forward by the lazy driver
            # (``install_cpr_lazy_driver``), which the wrapper installs at bind.
            cc.lazy_resync = True
            logger.info(
                "[isoexec-vllm] %s: cpr pool built in __init__ (C=%d, capacity=%d, slot_map=%d)",
                self.prefix,
                self.chunk_size,
                self.max_num_seqs,
                int(cc.slot2row.numel()),
            )
            return cc

        def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
            """``on_alloc`` for the pool: register one owned device tensor as a buffer of THIS module.

            Called by ``RecurrentGDN._publish`` at the moment each tensor is allocated, so the model
            owns its state as registered buffers at the point of allocation (design 00 section 2.2 /
            2.5) rather than by mirroring a hand-written list of the pool's attribute names afterwards.
            Two consequences worth naming: the set of buffers cannot drift from the set of tensors the
            pool allocates, and a re-publication (``CprGDN`` replaces the two tensors its base class
            allocated) re-registers instead of leaving this module holding the discarded one --
            ``register_buffer`` overwrites an existing buffer name.

            ``persistent=False``: this is engine state, not checkpoint content, and must not appear in
            ``state_dict()`` -- weight sync matches on parameter names and a persistent buffer would
            put per-request scratch into that namespace.
            """
            buf = "cpr_" + name.lstrip("_")
            self.register_buffer(buf, tensor, persistent=False)
            self._pool_buffers[name] = buf

        def assert_pool_buffers_current(self) -> None:
            """Every registered buffer IS still the pool's tensor of that name.

            Cheap (a dict lookup and an identity test per tensor, no device work, capture-safe) and run
            from ``_state()``, i.e. once per layer per forward, and again after a wake. Allocation-time
            registration is the mechanism; this is the check that the mechanism was not bypassed by a
            direct ``pool.<attr> = ...`` somewhere that does not go through ``_publish``. A stale buffer
            would be a silent fault: sleep/wake would export and restore a tensor the kernels no longer
            read.
            """
            for name, buf in self._pool_buffers.items():
                if getattr(self._cc, name) is not self._buffers[buf]:
                    raise BindingError(
                        f"{self.prefix}: the cpr pool's {name!r} is no longer the tensor registered as "
                        f"buffer {buf!r}. Something assigned it without going through "
                        "RecurrentGDN._publish, so sleep/wake would export and restore the wrong tensor"
                    )

        def pool_bytes(self) -> int:
            """Device bytes this layer's pool holds -- what the weight-memory delta now includes."""
            seen, total = set(), 0
            for name in self._pool_buffers:
                t = getattr(self._cc, name)
                key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                if key in seen:
                    continue
                seen.add(key)
                total += t.numel() * t.element_size()
            return total

        def _state(self):
            """The pool, with the mixer's LIVE weights rebound.

            Read every call rather than captured at build: weight sync rebinds ``.data``, and a
            captured tensor would pin the pre-update weights (design 04 section 6: derived caches
            follow weight_version). Allocates nothing.
            """
            self.assert_pool_buffers_current()
            m = self._mixer[0]
            self._cc.conv_weight, self._cc.conv_bias = m.conv_w.squeeze(1), None
            self._cc.A_log, self._cc.dt_bias = m.A_log, m.dt_bias
            return self._cc

        @torch.no_grad()
        def core(self, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
            """``mixed_qkv [T, D]`` PRE-conv (q|k|v), ``a``/``b`` ``[T, HV]`` -> ``o [T_actual, HV, DV]`` or
            ``None`` during vLLM's metadata-less dummy run."""
            from .gdn_engine_patch import gdn_layer_core, gdn_metadata

            md = gdn_metadata(self.prefix)
            if md is None:
                return None
            return gdn_layer_core(self._state(), md, mixed_qkv, a, b)

    _STATE_CLS = GDNStateLayer
    return _STATE_CLS


# ======================================================================================================
# per-layer twins (what bind() installs as each mixer's ``core``)
# ======================================================================================================


def _attention_stage_fn(binding: PagedAttentionBinding, layer_ref: str):
    """``attention.core.gqa(q, k, v, cu_seqlens, max_seqlen, scale) -> o[T, hq, dv]`` over paged KV."""

    def core(q, k, v, cu_seqlens, max_seqlen, scale):
        del cu_seqlens, max_seqlen, scale  # the paged seam is metadata-driven; scale lives on the vLLM layer
        T, hq, _d = q.shape
        dv = v.shape[-1]
        out = torch.empty((T, hq, dv), dtype=q.dtype, device=q.device)
        binding(q, k, v, layer_ref=layer_ref, seq=None, out=out)
        return out

    return core


def adjacent_columns(*parts: torch.Tensor) -> torch.Tensor | None:
    """The one ``[T, sum(widths)]`` row-major view the ``parts`` already are, or ``None``.

    True when every part is a 2-D unit-last-stride view of the SAME storage, all with the same row
    stride and row count, and each one starts exactly where the previous one ends -- which is what
    the fused GDN in_proj hands out (``common/gdn.py::_in_proj``: column slices of one GEMM output).
    Then the concatenation is a view, not a copy: no bytes move, the consumer reads the same
    addresses the copy would have held. Anything else returns ``None`` and the caller cats."""
    base = parts[0]
    if base.dim() != 2 or base.stride(1) != 1:
        return None
    T, rs = base.shape[0], base.stride(0)
    try:
        sp = base.untyped_storage().data_ptr()
    except Exception:  # noqa: BLE001 -- exotic storages: cat
        return None
    off = base.storage_offset()
    width = 0
    for t in parts:
        if (
            t.dim() != 2
            or t.shape[0] != T
            or t.stride(1) != 1
            or t.stride(0) != rs
            or t.dtype is not base.dtype
            or t.untyped_storage().data_ptr() != sp
            or t.storage_offset() != off + width
        ):
            return None
        width += t.shape[1]
    if width > rs:
        return None
    return torch.as_strided(base, (T, width), (rs, 1), off)


def _install_core(mixer, placeholder, twin) -> None:
    """``mixer.core = twin`` -- the one host seam of the flat model (design 00 section 2.2).

    Runs once per layer, AFTER ``shard()``: ``Stack.bind`` resets ``core`` to the table's placeholder,
    so a bind that preceded it would be undone, and a bind that ran twice would wrap a twin."""
    if mixer.core is not placeholder:
        raise BindingError(f"{mixer.ns}: core is already bound ({mixer.core!r}); bind() runs once, after shard()")
    mixer.core = twin


def _gdn_core_stage_fn(state_layer):
    """``gdn.core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size) -> o[T, hv, dv]``.

    ``conv.short`` is subsumed (identity), so ``q/k/v`` arrive PRE-conv; the cpr state machine
    consumes the ``[T, q|k|v]`` channel layout. Since the in_proj is one GEMM, q|k|v are adjacent
    column views of its output and that layout is a VIEW (``adjacent_columns``); the conv kernels
    read their token stride from the tensor (``causal_conv1d_fn`` / ``_update`` take ``x.stride()``),
    so no copy is made. Parts that are not adjacent are cat-ed as before (pure data movement)."""

    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size):
        del A_log, dt_bias, cu_seqlens, chunk_size  # read live off the mixer by the state layer
        T = q.shape[0]
        hv, dv = v.shape[1], v.shape[2]
        q2, k2, v2 = q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)
        mixed = adjacent_columns(q2, k2, v2)
        if mixed is None:
            mixed = torch.cat([q2, k2, v2], dim=-1)
        o = state_layer.core(mixed, alpha, beta)
        if o is None:  # metadata-less dummy run: shape-correct zeros, no state touched
            return q.new_zeros(T, hv, dv)
        if o.shape[0] != T:  # padded rows (never observed under enforce_eager; kept shape-safe)
            full = q.new_zeros(T, hv, dv)
            full[: o.shape[0]] = o
            return full
        return o

    return core


# ======================================================================================================
# the wrapper
# ======================================================================================================


def _checks_receipt(model) -> dict | None:
    """The composition this host states, for ``describe()``. ``None`` before ``attach``."""
    from ...checks.handshake import STATE_ATTR

    state = getattr(model, STATE_ATTR, None)
    if state is None:
        return None
    return {
        "config": state.config,
        "execution": state.execution,
        "topology": state.topology.as_dict(),
        "precision": state.precision,
        "scoring": state.scoring,
        "weight_version": state.weight_version,
    }


def _conv_layout() -> str:
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        return "DS" if is_conv_state_dim_first() else "SD"
    except Exception:  # noqa: BLE001 -- no vLLM: the default layout
        return "DS"


_SURFACE_CHECKED = False


def _check_vllm_surface() -> None:
    """Run ``compat.check_vllm_compat`` once per process, from inside the model build.

    It resolves every symbol by importing the module that defines it, and some of those imports
    create a CUDA context (vLLM's FLA ops reach triton's ``get_current_target``). That is fine here --
    ``__init__`` runs inside ``load_model``, after the worker's device is set -- and it is not fine in
    the general plugin, which runs before vLLM has chosen a device."""
    global _SURFACE_CHECKED
    if _SURFACE_CHECKED:
        return
    _SURFACE_CHECKED = True
    from .compat import check_vllm_compat

    check_vllm_compat()


def _row_indices(rows) -> list[int]:
    """The decoder-row indices of a ``(index, spec)`` row table (``attention_rows`` / ``gdn_rows``)."""
    return [int(index) for index, _ in rows]


def _min_pages() -> bool:
    from ...ops.gdn.gdn_ops import gdn_cpr_min_pages

    return bool(gdn_cpr_min_pages())


class UnifiedModelVLLMWrapper(nn.Module):
    """vLLM model class hosting the unified model (dense capability tuple: not hybrid)."""

    # A config declaring rope_parameters.mrope_section makes vLLM require SupportsMRoPE; for text-only
    # requests all three rows coincide (sharp edge 5), so the protocol is satisfied and the rows collapsed.
    supports_mrope = True
    # Duck-typed ``SupportsPP`` (vllm/model_executor/models/interfaces.py: the class needs the flag, a
    # ``make_empty_intermediate_tensors`` attribute and a ``forward`` that accepts ``intermediate_tensors``).
    supports_pp = True
    ARCH = ARCH_DENSE

    # -- vLLM reads the state geometry off the CLASS before any instance exists -------------------------
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        if _min_pages():
            from ...ops.gdn.gdn_ops import GDN_CPR_MIN_STATE_SHAPES

            return GDN_CPR_MIN_STATE_SHAPES
        cfg = model_config_for(vllm_config.model_config.model)
        tp = int(vllm_config.parallel_config.tensor_parallel_size)
        shapes = vllm_mamba_state_shapes(cfg, tp=tp, conv_layout=_conv_layout())
        if shapes is None:
            raise BindingError("get_mamba_state_shape_from_config on a model with no GDN records")
        return shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        cfg = model_config_for(vllm_config.model_config.model)
        dts = vllm_mamba_state_dtypes(cfg)
        if dts is None:
            raise BindingError("get_mamba_state_dtype_from_config on a model with no GDN records")
        return dts

    def get_mrope_input_positions(self, input_tokens, mm_features=None, **kwargs):
        if mm_features:
            raise BindingError("the unified-model vLLM host is text-only; got multimodal features")
        n = len(input_tokens)
        return torch.arange(n, dtype=torch.long).unsqueeze(0).repeat(3, 1), 0

    # -- construction -----------------------------------------------------------------------------------
    @property
    def logical_model(self):
        return self.core_model

    def __init__(self, *, vllm_config, prefix: str = "", run_config: RunConfig | None = None):
        super().__init__()
        self.vllm_config = vllm_config
        self.model_path = vllm_config.model_config.model
        self.run_config = run_config or _RUN_CONFIG_OVERRIDE or run_config_from_vllm(vllm_config)
        # The canonical config comes FIRST: the refusals that depend on which rows the model has
        # (spec decode over GDN state, engine DP over a fixed-order expert combine) refuse without it.
        self.cfg = model_config_for(self.model_path)
        from .sequence_parallel import requested as engine_sp_requested

        self.engine_sp = engine_sp_requested(vllm_config)
        refusals = install_refusals(vllm_config, self.run_config, self.cfg)
        if refusals:
            raise RuntimeError("[isoexec-vllm] REFUSED at install:\n  - " + "\n  - ".join(refusals))
        self.tp_size = int(self.run_config.placement.tp)
        self._materialized = False
        # Check 6's two latches (see ``forward``): the engine's first REAL batch, then the check.
        self._engagement_checked = False
        self.load_report: dict | None = None
        # The weight-sync name map (see `_named_parameters` / `_param_names`), rebuilt only when
        # `_materialize` replaces the parameters.
        self._param_cache: tuple[dict, set[str]] | None = None
        self._sync_names: set[str] = set()

        # vLLM 0.28 moved its vendored FLA tree without changing the kernels'
        # module layout. Install a process-local alias after CUDA device setup;
        # older vLLM builds retain their original modules unchanged.
        from .fla_compat import install_fla_namespace_compat

        install_fla_namespace_compat()

        # The vLLM surface inventory (`compat.VLLM_SYMBOLS`). Here rather than in the plugin: resolving
        # those symbols imports vLLM modules that initialize CUDA through triton, and the plugin must
        # not. Warn-only unless ISOEXEC_COMPAT_STRICT=1. Idempotent per process.
        _check_vllm_surface()

        # api.register reaches this constructor without the legacy environment-
        # gated general plugin. Lazy MoE packing still must use the native
        # weights pool, or it duplicates pinned allocations and survives sleep.
        from ...ops.moe.moe_fused_weights import alloc_sleepable
        from ...ops.moe.param_storage import set_buffer_allocator

        set_buffer_allocator(alloc_sleepable)

        # The reference host's process-wide installs (explicit, once; the SAME kernels the trainer runs).
        from ..eager.host import install_trainer_kernels, trainer_op_table

        self.installs = install_trainer_kernels(self.model_path)

        # Sampler pins, in the worker process where the sampler runs (V1 Sampler.compute_logprobs is the
        # live producer of prompt + sampled logprobs; temperature 1.0 divide is the identity).
        from .vllm_patches import (
            patch_vllm_sampler_logprobs_rowinv,
            patch_vllm_sampler_temperature,
        )

        self.sampler_pins = {
            "rowinv_full_row_hook": bool(patch_vllm_sampler_logprobs_rowinv()),
            "temperature_identity": bool(patch_vllm_sampler_temperature()),
            # The row the hook sees at TP>1 is the LogitsProcessor's gathered row; the receipt
            # records how it was assembled (see install_refusals).
            "logits_gather": logits_gather_mode(),
        }

        # Bindings + model (meta): the reference table with the two engine seams.
        self.attention_binding = PagedAttentionBinding()
        self.state_binding = CprStatePoolBinding()
        self.base_table = trainer_op_table(self.cfg)
        self.table = engine_op_table(self.cfg, self.base_table)
        self.core_model = build_unified_model(self.cfg, self.table)
        self.attn_layers = nn.ModuleList()
        self.state_layers = nn.ModuleList()

        # INSTALL. It used to be sequenced by a `ContractAdapter`: build the authored contract,
        # check its claims, bind, then close a phase of an obligation ledger. Install is just
        # install now -- `shard()` then `_bind()` -- and what the adapter's sequence existed to
        # produce is the `CheckState` `_bind` attaches at its end.
        self._install()

    # -- install = shard() (materialize + load + collectives) then bind (the two engine seams) ----------------
    def _install(self) -> None:
        self._materialize()
        self._bind()

    def _placement(self):
        """The live Placement from vLLM's TP group (worker world == TP group, A8).

        ``side="engine"``: the engine branch of decision 1 -- a projection with fewer units than TP
        ranks is REPLICATED over the ranks that share a unit, which is what a paged KV cache needs
        (each rank owns whole kv heads). The trainer splits it instead and gathers the activation.
        ``etp`` is the TP axis: at EP=1 every rank tensor-shards every expert over the TP group."""
        spec = self.run_config.placement
        pp = self._pp_axis()
        if spec.ep > 1:
            return self._expert_parallel_placement(spec, pp)
        if spec.tp == 1 and pp.size == 1:
            return trivial_placement(side=spec.side, leaves=spec.leaves, leaf_dtype=spec.leaf_dtype)
        one = Axis(1, 0, None)
        if spec.tp == 1:
            return placement_from_spec(spec, tp=one, ep=one, dp=one, pp=pp, etp=one, cp=one)
        from vllm.distributed import get_tp_group

        g = get_tp_group()
        if int(g.world_size) != spec.tp:
            raise BindingError(f"vLLM TP group world {g.world_size} != placement tp {spec.tp}")
        t = Axis(int(g.world_size), int(g.rank_in_group), g.device_group)
        return placement_from_spec(spec, tp=t, ep=one, dp=one, pp=pp, etp=t, cp=one, host_groups=g,
                                   sp=getattr(self, "engine_sp", False))

    def _expert_parallel_placement(self, spec, pp: Axis):
        """EP>1: the EP axis is vLLM's OWN EP group -- which vLLM builds for every MoE model as the
        DP x TP ranks of a pipeline stage whether or not its own expert parallelism is on -- validated
        against the dispatch's numbering before any collective runs on it. Expert TP is 1: every rank
        owns whole experts; the dense TP axis (if any) is unchanged."""
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        one = Axis(1, 0, None)
        tp_group, dp_group, ep_group = get_tp_group(), get_dp_group(), get_ep_group()
        tp, tp_rank = int(tp_group.world_size), int(tp_group.rank_in_group)
        dp, dp_rank = int(dp_group.world_size), int(dp_group.rank_in_group)
        refusal = engine_ep_rank_refusal(
            int(spec.ep), dp, tp, dp_rank, tp_rank, int(ep_group.world_size), int(ep_group.rank_in_group)
        )
        if refusal is None and int(self.cfg_experts()) % int(spec.ep) != 0:
            refusal = f"engine expert parallelism: {self.cfg_experts()} experts do not divide over ep={spec.ep} owners"
        if refusal:
            raise BindingError(refusal)
        t = one if tp == 1 else Axis(tp, tp_rank, tp_group.device_group)
        e = Axis(int(spec.ep), int(ep_group.rank_in_group), ep_group.device_group)
        held = int(self.cfg_experts()) // int(spec.ep)
        print(
            f"[ISOEXEC-ENGINE-EP] OWNER pid={os.getpid()} ep_rank={e.rank} ep={e.size} dp_rank={dp_rank} dp={dp} "
            f"tp_rank={tp_rank} tp={tp} experts=[{e.rank * held},{(e.rank + 1) * held}) of={self.cfg_experts()} "
            f"group_ranks={list(ep_group.ranks)}",
            flush=True,
        )
        return placement_from_spec(
            spec, tp=t, ep=e, dp=Axis(dp, dp_rank, None), pp=pp, etp=one, cp=one,
            host_groups=tp_group if tp > 1 else None,
        )

    def cfg_experts(self) -> int:
        """Routed experts per MoE row of this model (0 for a dense model)."""
        counts = {int(mlp.num_experts) for _, mlp in decoder_rows(self.cfg) if getattr(mlp, "num_experts", 0)}
        if len(counts) > 1:
            raise BindingError(f"engine expert parallelism: MoE rows disagree on the expert count {sorted(counts)}")
        return counts.pop() if counts else 0

    def _pp_axis(self) -> Axis:
        """The pipeline axis from vLLM's RESOLVED PP group (not from the request): size 1 when vLLM
        built no pipeline. The group handle is carried for the report only -- this host never
        communicates on it; vLLM's worker moves the stream between stages."""
        size = int(self.vllm_config.parallel_config.pipeline_parallel_size)
        if size == 1:
            return Axis(1, 0, None)
        from vllm.distributed import get_pp_group

        g = get_pp_group()
        if int(g.world_size) != size:
            raise BindingError(f"vLLM PP group world {g.world_size} != pipeline_parallel_size {size}")
        return Axis(size, int(g.rank_in_group), g.device_group)

    def _stage_rows(self, pp: Axis) -> StageRows | None:
        """This stage's rows under vLLM's own layer partition (``get_pp_indices``, which also honours
        ``VLLM_PP_LAYER_PARTITION``), or ``None`` at PP=1. The first stage owns the embedding, the
        last the final norm, the head and the MTP rows -- the cut ``parallel.slice_stage`` makes."""
        if pp.size == 1:
            return None
        from vllm.distributed.utils import get_pp_indices

        rows = n_decoder(self.cfg)  # the MTP rows are not pipeline rows: they colocate with the head
        start, end = get_pp_indices(rows, pp.rank, pp.size)
        if not 0 <= start < end <= rows:
            raise BindingError(
                f"pipeline stage {pp.rank}/{pp.size} got rows [{start}, {end}) of {rows}: every stage must hold "
                "at least one decoder row"
            )
        return StageRows(range(int(start), int(end)), pp.rank == 0, pp.rank == pp.size - 1)

    def _materialize(self) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        placement = self._placement()
        if placement.tp.size > 1:
            # Transport for pik's tree all-reduce over vLLM's TP group. The engine is one rank per GPU, so
            # the symmetric-memory P2P path the bridge ran for 97 colocated steps (`TRANSPORT RESOLVED:
            # p2p` on all 8 engine ranks of jo6lw4wt) applies here too; `_disable_pik_p2p` exists for the
            # TRAINER, whose colocated ranks abort the rendezvous. Until this line the unified host forced
            # NCCL unconditionally (e63f713), so every row-parallel all-reduce in `generate` rode 16 NCCL
            # channels at NCCL_NTHREADS=1 -- a transport the bridge never put that traffic on. Bitwise
            # neutral either way: both transports evaluate the same fixed leaf tree (gate_vllm_engine --tp).
            # ISOEXEC_PIK_P2P=0 forces NCCL, as it does for apply_pik_tp_invariant.
            from ...ops.collectives.pik_tp_invariant import select_engine_transport

            self.pik_transport_intent = select_engine_transport("ENGINE")
        from ...schema import MLA

        stage_rows = self._stage_rows(placement.pp)
        if stage_rows is not None:
            slice_stage(self.core_model, stage_rows)
        shard(self.core_model, placement, device=device, weights=self.model_path,
              pack_experts_at_allocation=any(isinstance(mixer, MLA) for mixer, _ in self.cfg.layers),
              stage_rows=stage_rows)
        self.placement = placement
        if placement.sp:
            from .sequence_parallel import EngineSequenceParallel

            self._engine_sp_layout = EngineSequenceParallel(placement)
        self.stage_rows = stage_rows
        self.is_first_stage = stage_rows is None or stage_rows.pre
        self.is_last_stage = stage_rows is None or stage_rows.post
        self._pp_forwards_noted = 0
        self.table = self.core_model.ops  # the sharded table (collectives installed)
        self.load_report = dict(getattr(self.core_model, "shard_report", {}))
        # shard() replaces every meta parameter with a real one, so the name map built before it
        # would hand `load_weights` the meta tensors. This is the ONLY point that invalidates it.
        self._param_cache = None
        self._sync_names = set()
        self._materialized = True
        print(
            f"[ISOEXEC-ISOEXEC] shard(): tp={placement.tp.size} rank={placement.tp.rank} report={self.load_report}",
            flush=True,
        )
        if stage_rows is not None:
            held = sum(1 for _ in self.core_model.parameters())
            print(
                f"[ISOEXEC-ENGINE-PP] STAGE pid={os.getpid()} pp_rank={placement.pp.rank} pp={placement.pp.size} "
                f"tp_rank={placement.tp.rank} tp={placement.tp.size} rows=[{stage_rows.rows.start},{stage_rows.rows.stop}) "
                f"of={n_decoder(self.cfg)} pre={stage_rows.pre} post={stage_rows.post} parameters={held}",
                flush=True,
            )

    # -- bind: the host-specific step of design 04 section 1.1 ----------------------------------------------
    def _bind(self) -> None:
        from ...common.mla import LatentAttention
        vc: VllmConfig = self.vllm_config
        cache_config = vc.cache_config
        gdn = gdn_rows(self.cfg)
        if gdn:
            from ...ops.gdn.gdn_batch_invariant import (
                pin_fla_autotune_configs,
                pin_gdn_rmsnorm_rows_per_block,
            )
            from .gdn_engine_patch import (
                install_cpr_lazy_driver,
                lift_gdn_batch_invariance_veto,
            )

            pin_fla_autotune_configs()
            pin_gdn_rmsnorm_rows_per_block()
            lift_gdn_batch_invariance_veto()
            install_cpr_lazy_driver()
        # vLLM's paged-attention layer, aliased: ``Attention`` is the unified model's mixer class.
        from vllm.model_executor.layers.attention import Attention as PagedAttention

        StateLayer = state_layer_cls() if gdn else None
        min_pages = _min_pages() if gdn else False
        layout = _conv_layout()
        n_attn = n_gdn = n_mla = 0
        for layer in self.core_model.lm.layers:
            mixer, ns, index = layer.mixer, layer.ns, layer.index
            if isinstance(mixer, LatentAttention):
                from .mla import make_attention, stage, install_kv_wake_reset
                if vc.model_config.enable_sleep_mode:
                    install_kv_wake_reset()
                spec = mixer.spec
                attn = make_attention(num_heads=mixer.num_q_heads, kv_lora_rank=spec.kv_lora_rank,
                    qk_rope_head_dim=spec.qk_rope_head_dim, scale=mixer.scale, cache_config=cache_config,
                    prefix=f'{ns}.mixer.core')
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                _install_core(mixer, self.table['attention.core.mla'].fn, stage(attn))
                n_mla += 1
            elif isinstance(mixer, Attention):
                pk = project_attention_kv(self.cfg, index, mixer.spec, tp=self.tp_size)
                if (mixer.num_q_heads, mixer.num_kv_heads) != (pk.num_q_heads_local, pk.num_kv_heads_local):
                    raise BindingError(
                        f"{ns}: shard() left ({mixer.num_q_heads}, {mixer.num_kv_heads}) local heads but the projection says "
                        f"({pk.num_q_heads_local}, {pk.num_kv_heads_local})"
                    )
                attn = PagedAttention(
                    num_heads=pk.num_q_heads_local,
                    head_size=pk.head_dim,
                    scale=mixer.scale,
                    num_kv_heads=pk.num_kv_heads_local,
                    cache_config=cache_config,
                    quant_config=None,
                    prefix=f"{ns}.mixer.core",
                    **({"head_size_v": pk.v_head_dim} if pk.v_head_dim != pk.head_dim else {}),
                )
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                _install_core(
                    mixer, self.table["attention.core.gqa"].fn, _attention_stage_fn(self.attention_binding, ns)
                )
                n_attn += 1
            elif isinstance(mixer, GDN):
                proj = project_gdn_state(self.cfg, index, mixer.spec, tp=self.tp_size, conv_layout=layout)
                if (mixer.hk, mixer.hv) != (proj.local["num_key_heads"], proj.local["num_value_heads"]):
                    raise BindingError(f"{ns}: shard() local heads ({mixer.hk}, {mixer.hv}) != projection {proj.local}")
                st = StateLayer(
                    vllm_config=vc, prefix=f"{ns}.mixer.state", mixer=mixer, projection=proj, min_pages=min_pages
                )
                self.state_layers.append(st)
                self.state_binding.bind(ns, st)
                _install_core(mixer, self.table["gdn.core"].fn, _gdn_core_stage_fn(st))
                n_gdn += 1
        held = self.stage_rows.rows if self.stage_rows is not None else range(n_decoder(self.cfg))
        want_attn = sum(1 for index in _row_indices(attention_rows(self.cfg)) if index in held)
        want_gdn = sum(1 for index in _row_indices(gdn) if index in held)
        if n_attn != want_attn or n_gdn != want_gdn:
            raise BindingError(
                f"bound {n_attn} attention / {n_gdn} GDN layers; rows [{held.start}, {held.stop}) of the table "
                f"have {want_attn} / {want_gdn}"
            )
        self.bound = {"attention_layers": n_attn, "mla_layers": n_mla, "gdn_layers": n_gdn, "min_pages": min_pages, "conv_layout": layout}
        self._attach_checks()
        print(
            f"[ISOEXEC-ISOEXEC] bound {n_attn} paged-attention + {n_mla} absorbed MLA + {n_gdn} cpr GDN layer(s) "
            f"(tp={self.tp_size}, min_pages={min_pages}); cases={list(ENGINE_CASES)}",
            flush=True,
        )

    def _attach_checks(self) -> None:
        """THE END OF INSTALL on this host: the table is post-``shard()`` and post-``_bind``.

        Everything the peer will judge is resolved exactly here -- the paged attention seam, the cpr
        state pool, the placement's collectives -- so this is where the process states what it bound.
        The topology is read off vLLM's own RESOLVED ``parallel_config`` rather than off the run
        config: ``enable_expert_parallel`` and the pipeline degree are decided while vLLM builds its
        engine config, and reading the request instead of the resolution is how a launch that asked
        for one shape and ran another passes a check.
        """
        from ...checks.handshake import attach, state_for
        from ...models import precision_for
        from .nccl_channels import channel_limits

        variant = self.run_config.precision_variant
        attach(
            self,
            state_for(
                host="vllm",
                cfg=self.cfg,
                table=self.table,
                precision=precision_for(self.cfg, variant),
                scoring="contracted",
                score_temperature=self.run_config.score_temperature,
                vllm_config=self.vllm_config,
                nccl_channels=channel_limits(),
                precision_variant=variant,
                # A qualification harness declares ISOEXEC_TOPOLOGY_QUALIFYING=1; the HOST reads it
                # and the check receives it as an argument (checks/ never reads the environment).
                qualifying_topology=os.environ.get("ISOEXEC_TOPOLOGY_QUALIFYING", "0") == "1",
                # A pipeline stage owes engagement evidence only for the op ids whose sites it holds.
                reached=(
                    None if self.stage_rows is None else stage_reached_ops(self.cfg, self.stage_rows)
                ),
            ),
        )

        if "isoexec" in (self.vllm_config.additional_config or {}):
            from .scoring_temperature import install

            install(self, self.run_config.score_temperature)

        from .engagement import install as install_engagement_check

        install_engagement_check()

        # The unified block exposes stage callbacks; the legacy module-patching
        # debug installer does not observe these directly bound operators.
        from ...debug.trace import get_tracer, wrap_region

        tracer = get_tracer()
        if tracer is not None:
            for index, layer in enumerate(self.core_model.lm.layers):
                def capture_stage(name, value, index=index):
                    if torch.cuda.is_current_stream_capturing():
                        return
                    region = f"block.{name}"
                    call = tracer.bump(region)
                    if tracer.sampled(call):
                        tracer.record(region, "engine", value, layer=index, layer_src="module", call=call)

                layer.trace = capture_stage
            self.compute_logits = wrap_region("logprobs.head", self.compute_logits)

    # -- vLLM model protocol ------------------------------------------------------------------------------
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.core_model.embed_input_ids(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_input_ids(input_ids)

    def _step_metadata(self):
        """This step's attention metadata object (any bound layer's), or None (dummy/profiling run)."""
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        if md is None:
            return None
        if isinstance(md, list):
            md = md[0]
        if isinstance(md, dict):
            for ref in self.attention_binding.layer_refs():
                got = md.get(f"{ref}.mixer.core")
                if got is not None:
                    return got
            for ref in self.state_binding.layer_refs():
                got = md.get(f"{ref}.mixer.state")
                if got is not None:
                    return got
            return next(iter(md.values()), None)
        return md

    def make_empty_intermediate_tensors(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        """The receive buffer vLLM allocates on a non-first stage (``gpu_model_runner``: once, at
        ``max_num_tokens`` rows) and copies every received stream into before ``forward``.

        ONE tensor, the residual stream: the unified block carries no separate ``residual``. The
        buffer's dtype is the RUNNER's (``model_config.dtype``) and the copy into it converts
        silently, so a stream sent in any other dtype would be re-rounded at every stage boundary.
        The SENDING stage refuses that (``forward``); here the buffer is only required to be the
        dtype the senders are held to."""
        from vllm.sequence import IntermediateTensors

        if dtype != self._stream_dtype():
            raise BindingError(
                f"pipeline stage boundary: vLLM asked for a {dtype} receive buffer, but the stages send the "
                f"residual stream as {self._stream_dtype()} (A36)"
            )
        return IntermediateTensors(
            {"hidden_states": torch.zeros((int(batch_size), int(self.cfg.hidden)), dtype=dtype, device=device)}
        )

    def _stream_dtype(self) -> torch.dtype:
        """The dtype the residual stream crosses a stage boundary in: vLLM's model dtype, which
        ``install_refusals`` pins to bf16 (A36) and which sizes the receive buffer."""
        return self.vllm_config.model_config.dtype

    def _note_pp_forward(self, T: int, h_in: torch.Tensor, source: str) -> None:
        """The first forwards of a pipeline stage, in the log (eager only: never inside a capture)."""
        if self._pp_forwards_noted >= 3 or torch.cuda.is_current_stream_capturing():
            return
        self._pp_forwards_noted += 1
        rows = self.stage_rows.rows
        print(
            f"[ISOEXEC-ENGINE-PP] FORWARD#{self._pp_forwards_noted} pid={os.getpid()} pp_rank={self.placement.pp.rank} "
            f"rows=[{rows.start},{rows.stop}) tokens={T} input={source} in_dtype={h_in.dtype} in_shape={tuple(h_in.shape)} "
            f"output={'hidden(final_norm)' if self.is_last_stage else 'intermediate'}",
            flush=True,
        )

    def forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        staged = self.stage_rows is not None
        if intermediate_tensors is not None and (not staged or self.is_first_stage):
            raise BindingError(
                "intermediate tensors reached a stage that owns the embedding: only a non-first pipeline stage "
                "takes its input stream from the previous stage (A8)"
            )
        if intermediate_tensors is None and staged and not self.is_first_stage:
            raise BindingError("a non-first pipeline stage was run without the previous stage's stream (A8)")
        if input_ids is not None:
            T = int(input_ids.shape[0])
        elif inputs_embeds is not None:
            T = int(inputs_embeds.shape[0])
        else:
            T = int(intermediate_tensors["hidden_states"].shape[0])
        # vLLM computed max_query_len / max_seq_len on the HOST when it built the batch, so
        # SequenceContext carries them: recovering max_q with `cu_seqlens.diff().max().item()` would
        # be a device sync per attention layer per step, on a value the paged seam then discards.
        md = self._step_metadata()
        qsl, max_q, max_kv, _n_actual = metadata_facts(md)
        seq = engine_sequence_context(
            input_ids,
            positions,
            query_start_loc=qsl,
            max_query_len=max_q,
            max_seq_len=max_kv,
            num_tokens=T,
            check_mrope=not torch.cuda.is_current_stream_capturing(),
        )
        if not staged:
            h = inputs_embeds if inputs_embeds is not None else self.core_model.embed_input_ids(input_ids)
            if getattr(self, "engine_sp", False):
                from ...checks.handshake import state_of

                return self._engine_sp_layout.forward(
                    self.core_model, h, seq, actual_tokens=_n_actual, max_query_len=max_q,
                    weight_version=state_of(self).weight_version,
                )
            return self.core_model.forward(h, seq).hidden
        # A PIPELINE STAGE. The same layer loop ``Stack.forward`` runs, over this stage's rows only:
        # the first stage embeds, every other stage continues the stream the previous one sent, and
        # only the last applies the final norm (``Stack.final_norm`` is that stage alone). The rope
        # table is a function of ``seq`` and is built per stage by ``ensure_rope_freqs``, exactly as
        # the Megatron stage does it.
        if self.is_first_stage:
            h = inputs_embeds if inputs_embeds is not None else self.core_model.embed_input_ids(input_ids)
            source = "embed"
        else:
            h = intermediate_tensors["hidden_states"]
            source = "previous_stage"
            if h.dtype != self._stream_dtype() or h.dim() != 2 or int(h.shape[1]) != int(self.cfg.hidden):
                raise BindingError(
                    f"pipeline stage boundary: received {tuple(h.shape)}/{h.dtype}, expected [T, {self.cfg.hidden}]/"
                    f"{self._stream_dtype()}"
                )
        self._note_pp_forward(T, h, source)
        if self.core_model.rope_tables is not None:
            from ...common.rope import ensure_rope_freqs

            ensure_rope_freqs(seq, self.core_model.rope_tables)
        for layer in self.core_model.lm.layers:
            h = layer(h, seq, None)
        if not self.is_last_stage:
            from vllm.sequence import IntermediateTensors

            if h.dtype != self._stream_dtype():
                raise BindingError(
                    f"pipeline stage boundary: this stage's stream is {h.dtype} but the next stage buffers it as "
                    f"{self._stream_dtype()}; the copy would re-round it (A36)"
                )
            return IntermediateTensors({"hidden_states": h})
        return self.core_model.final_norm(h)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The model's OWN head chain (fp32 out, A36) on the sampled rows vLLM hands in; at TP>1 the
        vocab-parallel head shards are gathered in rank order (a byte copy) so the sampler sees the full
        row -- the row the trainer's leaf-tree chain sees too (leaf boundaries depend only on G) -- and
        the padding columns are dropped, exactly as the trainer's ``compute_logits`` drops them.

        One positional argument, matching the wheel's call
        (``gpu_model_runner._compute_logits`` -> ``model.compute_logits(sample_hidden_states)``): the
        ``sampling_metadata`` parameter older vLLM passed was dropped upstream and was dead here."""
        if not getattr(self, "is_last_stage", True):
            raise BindingError("compute_logits on a pipeline stage that does not own the head (A8)")
        h = self.core_model.lm_head_slice_fn(hidden_states)
        local = (self.core_model.head_output(h, replicated_tokens=True)
                 if getattr(self, "engine_sp", False) else self.core_model.head_output(h))
        group = self.placement.tp.group if getattr(self, "placement", None) is not None else None
        return self.core_model.trim_to_vocab(gather_vocab(local, group).to(torch.float32))

    # -- weights ----------------------------------------------------------------------------------------------
    def _name_map(self) -> tuple[dict, set[str]]:
        """``(logical name -> Parameter, vLLM-prefixed names)``, built once per materialization.

        Both were rebuilt on EVERY call of ``load_weights``, which the weight-transfer engine invokes
        once per CHUNK: two full ``named_parameters()`` traversals plus one string concat per tensor,
        measured at 47.3 ms/call over this model's 32,189 parameters -- +3.7 s on every weight sync,
        spent re-deriving a map that cannot have changed. ``load_weights`` only ever ``copy_``s into
        the parameters it finds, so nothing between two chunks can move a name; ``_materialize`` is
        the one event that can, and it drops the entry.
        """
        if self._param_cache is None:
            params = dict(self.core_model.named_parameters())
            self._param_cache = (params, {"core_model." + n for n in params})
            # The names a weight SYNC may address: the parameters plus the declared synced buffers
            # (the fp32 router `expert_bias`). `load_weights` copies through `api.load`, which writes
            # both; the set is what keeps an unrecognized name a LOUD refusal there rather than a
            # chunked receiver's silent skip.
            self._sync_names = set(params) | {n for n, b in self.core_model.named_buffers() if b is not None}
        return self._param_cache

    def _param_names(self) -> set[str]:
        # A COPY, 0.66 ms: before the cache every caller got a private set, and handing out an alias
        # to long-lived internal state would be a semantic change riding along with a perf one.
        return set(self._name_map()[1])

    def load_weights(self, weights) -> set[str]:
        """RL weight sync ONLY: logical names, this rank's shards, copied into the live parameters.

        Checkpoint loading does not arrive here. ``shard()`` loads the checkpoint at install through
        the dialect map, and the registered ``isoexec`` model loader (``loader.py``, selected
        by ``load_format="isoexec"``) is the no-op that says so to vLLM -- so vLLM's default loader
        never opens a safetensors file for this model and never offers an HF-named iterator.

        The copy itself is ``api.load`` (``sync/weights.load_weights``) -- the SAME function the
        sender's own round trip is checked against and the same one the SGLang host loads through.
        What stood here was a second copy loop over the same logical names with its own shape and
        dtype refusals, which is exactly the shape of a thing that drifts: it saw only
        ``named_parameters()``, so a declared synced BUFFER in the stream (the fp32 router
        ``expert_bias``) was refused as "not a logical tensor of this model" rather than loaded.
        ``strict=False`` because the weight-transfer engine calls this once per CHUNK and no chunk
        carries the whole model; the sender's end-of-sync check is what closes that.

        """
        if not self._materialized:
            raise RuntimeError("[isoexec-vllm] weight sync arrived before the model was materialized")
        from ... import api

        self._name_map()  # fills `_sync_names`
        known = self._sync_names
        # A pipeline stage is offered the whole-model stream and copies the rows it holds; a tensor of
        # another stage is skipped BY NAME RULE (``parallel.other_stage_prefixes``), so a name that no
        # stage has still refuses below.
        from ..parallel import other_stage_prefixes

        other = other_stage_prefixes(self.cfg, self.stage_rows) if self.stage_rows is not None else ()

        def _logical(name: str) -> str | None:
            for pre in ("core_model.", "unimodel.", "module.", ""):
                if not name.startswith(pre):
                    continue
                bare = name[len(pre) :]
                if bare in known:
                    return bare
                if other and bare.startswith(other):
                    return None
            raise ValueError(
                f"{name}: not a logical tensor of this model. Weight SYNC sends logical names; "
                "checkpoint LOADING is done by shard() at install and never reaches load_weights "
                f"(the engine must be built with load_format={LOAD_FORMAT!r})"
            )

        mapped = ((_logical(name), t) for name, t in weights)
        n = api.load(self.core_model, ((name, t) for name, t in mapped if name is not None), strict=False)
        self.load_report = {"native": n}
        print(f"[ISOEXEC-ISOEXEC] load_weights: {n} logical tensors copied (weight sync)", flush=True)
        return self._param_names()

    # -- report material -----------------------------------------------------------------------------------
    def describe(self) -> dict:
        return {
            "arch": self.ARCH,
            "run_config": {
                "profile_variant": self.run_config.profile_variant,
                "precision_variant": self.run_config.precision_variant,
                "host": self.run_config.host,
                "placement": {
                    "tp": self.run_config.placement.tp,
                    "ep": self.run_config.placement.ep,
                    "dp": self.run_config.placement.dp,
                    "pp": self.placement.pp.size,
                    "pp_rank": self.placement.pp.rank,
                },
                "capture_regime": self.run_config.capture_regime,
            },
            "bound": getattr(self, "bound", None),
            "vocab": {"vocab_size": self.cfg.vocab, "padded_vocab_size": self.cfg.padded_vocab},
            # What this host will hand a peer, in place of the contract identities that used to be
            # reported here: the digests it resolved, which are what the peer compares.
            "checks": _checks_receipt(self),
            "table": self.table.describe(),
            "attention": self.attention_binding.describe(),
            "state": self.state_binding.describe(),
            "sampler_pins": self.sampler_pins,
            "installs": {k: v for k, v in self.installs.items() if k != "env"},
            "load": self.load_report,
            # What pik's tree all-reduce actually RAN on in this process (intent vs resolved).
            "pik_transport": {
                "intent": getattr(self, "pik_transport_intent", None),
                **_pik_transport_status(),
            },
        }


class UnifiedModelVLLMHybridWrapper(UnifiedModelVLLMWrapper):
    """The GDN-hybrid capability tuple. ``is_hybrid`` is read off the CLASS and cached per class name,
    hence a separate class (see ``model_classes.py`` for the rationale)."""

    is_hybrid = True
    ARCH = ARCH_HYBRID

    @classmethod
    def get_mamba_state_copy_func(cls):
        """The (conv, ssm) slice layout of one mamba block, consulted only under
        ``mamba_cache_mode='align'`` -- which is to say, only once prefix caching is on over GDN rows.

        V8 + V11. ``install_refusals`` no longer refuses align: design section 3.1 admits it and
        ``_engine_kwargs_for_model`` asks vLLM for it whenever a hybrid model turns prefix caching
        on. What refuses align on a hybrid checkpoint TODAY is downstream of this method and is
        measured rather than assumed: under cpr, ``gdn_engine_patch.assert_engine_args_compatible``
        refuses prefix caching outright (the chunk-anchored ``ssm_state`` has no state at an
        arbitrary reused prefix); under recurrent + native state, vLLM's align lattice splits the
        mamba layers across several KV-cache groups and the GDN metadata bookkeeping refuses
        fail-closed because only cpr installs the canonical-group alias. So this func is correct and
        currently unreached on a hybrid model, and it is reached on no other -- an attention-only
        checkpoint has no mamba pages at all, which is where prefix caching is gated today."""
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateCopyFuncCalculator,
        )

        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()


def find_inprocess_model(llm):
    """Reach the in-process wrapper inside a vLLM ``LLM`` (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)."""
    seen: set[int] = set()

    def walk(o, d=0):
        if id(o) in seen or d > 8:
            return None
        seen.add(id(o))
        if isinstance(o, UnifiedModelVLLMWrapper):
            return o
        for a in (
            "llm_engine",
            "engine_core",
            "model_executor",
            "driver_worker",
            "model_runner",
            "model",
            "worker",
            "engine",
        ):
            if hasattr(o, a):
                try:
                    r = walk(getattr(o, a), d + 1)
                except Exception:  # noqa: BLE001
                    r = None
                if r is not None:
                    return r
        return None

    return walk(llm)


__all__ = [
    "ARCH_DENSE",
    "ARCH_HYBRID",
    "HOST",
    "PROFILE_VARIANT",
    "configure",
    "run_config_from_vllm",
    "read_hf_config_dict",
    "model_config_for",
    "install_refusals",
    "PROCESSED_LOGPROBS_MODES",
    "ADMITTED_LOGPROBS_MODE",
    "AUX_HIDDEN_STATE_SPEC_METHODS",
    "engine_fused_moe",
    "engine_owner_moe",
    "engine_shared_expert_owner",
    "adjacent_columns",
    "engine_op_table",
    "gather_vocab",
    "lm_head_slice_sampled_rows",
    "log_softmax_rowinv_full",
    "state_layer_cls",
    "UnifiedModelVLLMWrapper",
    "UnifiedModelVLLMHybridWrapper",
    "find_inprocess_model",
]
