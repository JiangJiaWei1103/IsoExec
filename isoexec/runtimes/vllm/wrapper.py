"""vLLM host for the unified model: `UnifiedModelVLLMWrapper`."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn

from ...common import build_unified_model
from ...core.bindings import OpBinding, OpTable
from ...ops.logprobs.temperature import temperature_divide
from ...ops.collectives.pik_tp_invariant import (
    pik_transport_status as _pik_transport_status,
)
from ...schema import GDN as GDNRecord
from ...schema import MLA as MLARecord
from ...schema import Axis, ModelConfig, PlacementSpec, RunConfig, decoder_rows, n_decoder
from ..parallel import (
    StageRows,
    placement_from_spec,
    shard,
    shard_component,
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
from ...models import build_component_model
from ..engine_surface import (
    ATTN,
    COMPONENT_TIER,
    GDN_KIND,
    MLA_KIND,
    STACK_TIER,
    GdnLive,
    component_surface,
    stack_surface,
)
from .loader import LOAD_FORMAT
from .registration import COMPONENT_MODEL_KEY, component_model_folder

if TYPE_CHECKING:
    from vllm.config import VllmConfig


logger = logging.getLogger(__name__)


def _install_sleepable_moe_allocator():
    """Bind the vLLM-owned CuMem allocator to the architecture-neutral MoE storage seam."""
    from ...ops.moe import set_buffer_allocator
    from .vllm_plugin import alloc_sleepable

    set_buffer_allocator(alloc_sleepable)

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


#: Translate vLLM's resolved graph mode into the shared capture vocabulary.
VLLM_CUDAGRAPH_MODE_TO_REGIME = {
    "NONE": "none",
    "FULL": "full",
    "FULL_DECODE_ONLY": "full",
    "PIECEWISE": "piecewise",
    "FULL_AND_PIECEWISE": "piecewise",
}


def capture_regime_from_vllm(vllm_config) -> str:
    """Return the capture regime selected by vLLM's resolved configuration."""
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
    """Reject EP groups whose rank order does not match expert dispatch ownership."""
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
    # Use host-owned EP with whole experts and an explicit engine DP degree.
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


# Deployment compatibility checks.


#: Processed logprob modes include sampling transformations and violate the raw-logprob contract.
PROCESSED_LOGPROBS_MODES = ("processed_logits", "processed_logprobs")

#: Require normalized raw logprobs; raw logits are not interchangeable.
ADMITTED_LOGPROBS_MODE = "raw_logprobs"

#: Identify speculative methods requiring unsupported auxiliary hidden-state outputs.
AUX_HIDDEN_STATE_SPEC_METHODS = ("eagle3", "dflash", "extract_hidden_states")


def _model_row_kinds(cfg: ModelConfig | None) -> tuple[bool | None, bool | None]:
    """Detect GDN and MoE rows; return unknown values when configuration is unavailable."""
    if cfg is None:
        return None, None
    rows = decoder_rows(cfg)
    # ``GDNRecord`` is the schema RECORD, not ``common.GDN`` (the nn.Module this file also imports).
    return any(isinstance(m, GDNRecord) for m, _ in rows), any(mlp.is_moe for _, mlp in rows)


def logits_gather_mode() -> str:
    """Report whether vLLM gathers logits onto every rank, rank zero, or neither."""
    try:
        from vllm.platforms import current_platform
    except ImportError:
        return "unavailable"
    return "all_gather" if bool(current_platform.use_all_gather()) else "gather"


def component_tier_refusals(cfg: ModelConfig | None, *, folder: str, engine_sp: bool) -> list[str]:
    """What the component tier does not serve YET, refused at install and named by what is missing.

    Both are absences in ``isoexec.nn`` rather than decisions of this host, so both name the
    component that does not exist rather than a flag that is off. A deployment that hits either runs
    the incumbent ``Stack`` tier by leaving ``additional_config.isoexec.component_model`` out, which
    is what every deployment does today.
    """
    out: list[str] = []
    if cfg is not None and any(isinstance(mixer, MLARecord) for mixer, _ in decoder_rows(cfg)):
        out.append(
            f"additional_config.isoexec.{COMPONENT_MODEL_KEY}={folder!r} over a checkpoint with "
            "latent-attention (MLA) rows: isoexec.nn ships Attention and GDN and no MLA component, so "
            "this model has no component tier to run on. Leave the key out to run the Stack tier"
        )
    if engine_sp:
        out.append(
            f"engine sequence parallelism with additional_config.isoexec.{COMPONENT_MODEL_KEY}="
            f"{folder!r}: the SP layout observes each row's pre-norm token count through the Stack "
            "block's ``trace`` seam, and isoexec.nn.DecoderBlock has no such seam. Engine SP is "
            "admitted on the Stack tier only"
        )
    return out


def install_refusals(
    vllm_config, run_config: RunConfig, cfg: ModelConfig | None = None, *, component_model: str | None = None
) -> list[str]:
    """Return unsupported deployment settings, reading resolved fields without silent defaults."""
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
        # Observe full vocabulary rows after the engine has gathered and unpadded logits.
        gather = logits_gather_mode()
        if gather != "all_gather":
            out.append(
                f"full_distribution_comparison at tensor_parallel_size={parallel_config.tensor_parallel_size} "
                f"requires the LogitsProcessor to all-gather the vocab shards on every rank "
                f"(current_platform.use_all_gather()); this platform reports {gather!r}"
            )
    if vllm_config.use_v2_model_runner:
        # Require the qualified V1 sampler path even when vLLM defaults to V2.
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
        # Validate pipeline parallelism as a partition of model stages.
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
            # Require host-owned expert dispatch to preserve combine order across engine DP ranks.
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
        # Admit engine EP only within the qualified eager, single-stage topology.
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
        # Allow chunked prefill because numerical kernels are invariant to the token batch layout.
        if cache_config.enable_prefix_caching:
            out.append(
                "engine expert parallelism is qualified without prefix caching "
                f"(enable_prefix_caching={cache_config.enable_prefix_caching})"
            )
    if run_config.host != HOST:
        out.append(f"RunConfig.host={run_config.host!r} is not {HOST!r}")
    # Reject capture modes that require compilation to change the numerical path.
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

    # Consult GDN state compatibility only for models that contain recurrent rows.
    capturing = run_config.capture_regime != "none"
    if has_gdn is not False and (prefix_caching or chunked or capturing):
        # Use the state implementation's continuation and capture checks, including its resync setup.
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
    from .sequence_parallel import requested as engine_sp_requested

    out.extend(sequence_parallel_refusals(vllm_config, cfg))
    if component_model is not None:
        out.extend(component_tier_refusals(cfg, folder=component_model, engine_sp=engine_sp_requested(vllm_config)))
    return out


# Engine operator table.


def _unbound_attention(*args, **kwargs):
    raise BindingError("attention.core.gqa reached before the host bound this layer's paged attention (bind() not run)")


def _unbound_gdn_core(*args, **kwargs):
    raise BindingError("gdn.core reached before the host bound this layer's cpr state pool (bind() not run)")


def lm_head_slice_sampled_rows(h: torch.Tensor) -> torch.Tensor:
    """Keep sampled hidden rows unchanged; vLLM has already selected them."""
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
    """Compute full engine logprobs, or select requested tokens, using the shared numerical recipe."""
    from ...ops.logprobs import full_logprobs

    logits_fp32 = gather_vocab(logits_fp32, group)
    # The divide is the engines' divide, by a float32 tensor -- see common.stack.temperature_divide.
    x = temperature_divide(logits_fp32, temperature)
    full = full_logprobs(x, src_dtype=x.dtype, reference=lambda: torch.log_softmax(x, dim=-1, dtype=torch.float32))
    if full is None:
        raise RuntimeError("selected logprobs provider declined the full-row layout; refusing to serve silently different bits")
    if targets is None:
        return full
    return full.gather(-1, targets.to(torch.long).unsqueeze(-1)).squeeze(-1)


def engine_fused_moe(entries: dict, base: OpTable, cfg: ModelConfig) -> None:
    """Bind the engine's deterministic fused router."""
    if "moe.route_mechanics" not in base:
        return
    from ...ops.moe import engine_route_mechanics_o2

    m = base["moe.route_mechanics"]
    if m.impl_id != "sigmoid_noaux_bias_select":
        entries["moe.route_mechanics"] = OpBinding(engine_route_mechanics_o2(m.fn), "fused_o2", pins=dict(m.pins or {}))


def engine_shared_expert_owner(eager_fn):
    """Compute shared-expert partials with the reduction seam supplied by the placement."""
    import inspect

    from ...ops.moe.carriers import SharedExpertPartial
    from ...ops.moe import engine_shared_glu_epilogue
    from ..eager.host import (
        row_parallel_trainer,
        shared_expert_gate_score,
        shared_expert_glu,
        shared_glu_epilogue,
    )

    # Admit fused GLU per width against the eager rounding sequence.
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
        from ...ops.moe import stage_shared_partial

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
    """Bind the owner-side expert combine and its matching shared-expert implementation."""
    if "moe.combine" not in base or "moe.expert_mlp" not in base:
        return
    from ...ops.moe import engine_combine_owner

    c = base["moe.combine"]
    entries["moe.combine"] = OpBinding(
        engine_combine_owner(c.fn), c.impl_id, owns=dict(c.owns), pins=dict(c.pins or {})
    )
    if "moe.shared_expert" in base:
        se = base["moe.shared_expert"]
        entries["moe.shared_expert"] = OpBinding(
            engine_shared_expert_owner(se.fn),
            se.impl_id,
            owns=dict(se.owns),
            # An extra key the comparator does not read, like `seams`: it says which launch computes
            # the region's glu, not what the region computes.
            pins={**dict(se.pins or {}), "glu_epilogue": "fused_o12_admitted"},
        )


def engine_op_table(cfg: ModelConfig, base: OpTable, *, chunk_size: int | None = None) -> OpTable:
    """Adapt the trainer operator table to the engine's cache, sampler, and expert-combine interfaces."""
    C = chunk_size if chunk_size is not None else (cpr_chunk_size(cfg) if gdn_rows(cfg) else None)
    entries = {k: base[k] for k in base.op_ids() if k not in ("conv.short", "gdn.l2norm", "gdn.gating")}
    engine_fused_moe(entries, base, cfg)
    engine_owner_moe(entries, base, cfg)
    entries["attention.core.gqa"] = OpBinding(
        _unbound_attention, PagedAttentionBinding.impl_id, pins=dict(PagedAttentionBinding.pins)
    )
    # The engine's fused core computes the conv the trainer binds standalone, plus the l2norm and
    # the gate. Each owned op names the impl whose bits this callable produces for it. The l2norm
    # and the gate are the core's own id; the conv is whichever form the base table bound, read off
    # that binding rather than written again here, so the two hosts cannot name different convs.
    # (`conv_sm90.integration.bind` then retags the standalone entry and this one together.)
    owned = {"gdn.l2norm": "native_fused_sigmoid", "gdn.gating": "native_fused_sigmoid"}
    conv = base.get("conv.short")
    if conv is not None:
        owned["conv.short"] = conv.impl_id
    entries["gdn.core"] = OpBinding(
        _unbound_gdn_core,
        "native_fused_sigmoid",
        owns=owned,
        pins={"kernel": "cpr", "state": "cpr_pool", "chunk_size": C, "ssm_state_dtype": "fp32"},
    )
    entries["logprobs.lm_head_slice"] = OpBinding(lm_head_slice_sampled_rows, "sampled_rows")
    entries["logprobs.log_softmax"] = OpBinding(log_softmax_rowinv_full, "aten_reference")
    # Apply architecture retagging after rebuilding engine-specific bindings.
    from ...ops._dispatch import bind_arch_impls

    bind_arch_impls(entries, cfg)
    return OpTable(entries)


# What this host BINDS, stated as resolutions rather than as table entries.
#
# An ``OpTable`` carries the same three facts -- the op id, the impl id, the pins -- and a host that
# assembles one states them there (``engine_op_table`` above). A component tier has no table: a
# stage arrives at the component WITH its provenance, through ``attach_core`` and through the two
# head slots ``nn/head.py`` leaves unbound, and it is recorded on the module that runs it. So the
# same three facts are stated once here, in the one shape both tiers can take: ``engine_op_table``
# reads the impl id and the pins off these constants, and the component adapter hands the whole
# resolution over.


#: The provider every binding in this module answers under. Nothing hashes it -- a trainer and an
#: engine legitimately differ in provider -- but ``provider="test"`` is what a slot filled with a
#: bare callable records, and the execution fold REFUSES that. A production core arriving with a
#: real provider is what keeps that refusal meaningful.
#:
#: It is this module's DEFAULT and not a constant the two builders below close over, because the
#: SGLang host binds the same three facts through the same two builders and its cores are its own:
#: ``nn/attention.py::attach_core`` says a core "shows up in the identity report as the vLLM or
#: SGLang binding it is", and a record stamped ``runtimes.vllm`` on an SGLang host would make that
#: line false. See ``runtimes/sglang/wrapper.py::ENGINE_PROVIDER``.
ENGINE_PROVIDER = "runtimes.vllm"

#: ``logprobs.lm_head_slice`` on this host: the rows the sampler selected. The other member of the
#: ``logprobs.row_select`` twin class is the trainer's ``identity``, and which rows arrived is
#: exactly what the two sides compare.
SLICE_IMPL = "sampled_rows"


def _declared_version(op: str, impl: str) -> int | None:
    """The version ``ops/*/spec.py`` declares for ``(op, impl)``, read off the built registry.

    Read rather than written down for the reason ``nn/_seams._declared_version`` gives: a version is
    the only declared signal that a schedule changed, and a host that wrote its own copy would be
    stating a fact it does not own. ``None`` where the registry declares nothing, which is what an
    ``OpTable``'s records answer for every entry.
    """
    from ...core.registry_build import build_registry

    registry = build_registry()
    if not registry.has_op(op):
        return None
    spec = registry.get_op(op).impls.get(impl)
    return None if spec is None else spec.version


def engine_resolution(
    op: str,
    impl: str,
    fn,
    *,
    inputs: Mapping[str, object] | None = None,
    owns=None,
    provider: str = ENGINE_PROVIDER,
):
    """One engine binding as a :class:`~isoexec.nn._slots.ResolvedOp`.

    ``owns`` belongs on the CALLABLE and nowhere else: ``ResolvedOp.owns`` is a property over
    ``fn.owns`` and ``checks/execution.py::_owned_impl`` reads the same attribute, so a copy beside
    it would be a second home for one sentence.

    It goes on a SHIM rather than on the function handed in, for the reason ``nn/_resolve._owning``
    gives: a resolution is a per-SITE answer and must not leave state on a callable the process
    shares. ``lm_head_slice_sampled_rows`` is a module-level function bound at every head, and two
    rows binding one stage object would otherwise have the second row's ownership statement read
    back at the first. ``functools.wraps`` carries the wrapped callable's own attributes and its
    ``__wrapped__`` link forward, so ``inspect.signature`` -- which is how ``bind_seam`` decides
    whether a binding exposes a seam -- still reaches the real one.
    """
    import functools

    from ...nn import ResolvedOp

    if owns:
        inner = fn

        @functools.wraps(inner)
        def stage(*args, **kwargs):
            return inner(*args, **kwargs)

        stage.owns = dict(owns)
        fn = stage
    return ResolvedOp(op, impl, _declared_version(op, impl), provider, dict(inputs or {}), fn)


def gdn_core_resolution(site: str, fn, *, provider: str = ENGINE_PROVIDER):
    """The engine's state-bearing ``gdn.core``, NAMED by the kernel package the arch selected.

    The identity is not written here, and that is the whole content of this function. On an arch
    that ships a GDN package, the engine's cpr core and the trainer's recurrence are that package:
    ``gdn_sm90/integration.bind`` says so on a host table by retagging ``gdn.core`` -- and every
    ``owns`` entry naming its two in-kernel ops -- to the package's own ``IMPL``, over whatever
    placeholder the host wrote. ``engine_op_table`` writes such a placeholder (``native_fused_sigmoid``)
    and ``bind_arch_impls`` replaces it one line later; a host with no table has no line to be
    replaced, so it asks the family facade directly and gets the same answer from the same constant.

    Spelling an id here instead was measured, not argued: it made the engine's ``gdn.core``,
    ``gdn.l2norm`` and ``gdn.gating`` three per-op differences against a component trainer that had
    asked the facade -- three ops out of twenty-one, at sites running the identical kernel.

    ``conv.short`` is asked of the same facade for the same reason: this core reads the paged conv
    window and computes the convolution in kernel, and what it must not do is name a different
    convolution from the one the peer ran standalone.

    NO INPUTS, which is the same statement ``isoexec.nn.GDN`` makes when it resolves a trainer
    core: every operand of the delta rule is a tensor the forward hands it, and the scalars an
    ``OpTable`` pins here -- the kernel name, the state form, the chunk length, the ssm dtype --
    are all implied by ``(impl, version)``. The fold drops them either way (this impl declares no
    input), so carrying them would buy nothing and cost a second copy of four kernel-fixed values
    on the side of the comparison that has no table to keep them in. They are still REPORTED: the
    pool's chunk length and state dtype are ``state_binding.describe()``'s, and the pool asserts
    that chunk length against vLLM's own constant when it is built.
    """
    from ...nn import resolve

    core = resolve("gdn.core", site=f"{site}.core")
    owns = dict(core.owns) or {core.op: core.impl}
    owns[core.op] = core.impl
    owns["conv.short"] = resolve("conv.short", site=f"{site}.conv").impl
    return engine_resolution(core.op, core.impl, fn, owns=owns, provider=provider)


# GDN state ownership and engine cache metadata.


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
        """Store one GDN layer's recurrent pool and vLLM cache-slot mapping.

        ``live`` is the tier-neutral view of the row's GDN tensors and LOCAL head geometry
        (:class:`~isoexec.runtimes.engine_surface.GdnLive`). The pool is sized off the live
        parameters, so it is built from the row that was sharded rather than from the config, on
        either tier; the chunk length comes with the view because the component tier deliberately
        holds no model-side copy of it.
        """

        def __init__(self, *, vllm_config, prefix: str, live: GdnLive, projection: ProjectedGDNState, min_pages: bool):
            super().__init__()
            self.prefix = prefix
            # a list, not a submodule: the mixer's params must not be double-registered
            self._live = [live]
            self.projection = projection
            self.min_pages = bool(min_pages)
            self.chunk_size = int(live.chunk_size)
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
                from ...ops.gdn import GDN_CPR_MIN_STATE_SHAPES

                return GDN_CPR_MIN_STATE_SHAPES
            return (self.projection.conv_shape, self.projection.ssm_shape)

        def get_state_dtype(self):
            from ...common.vocabulary import torch_dtype

            return (torch_dtype(self.projection.conv_dtype), torch_dtype(self.projection.ssm_dtype))

        # -- the pool ---------------------------------------------------------------------------------------
        def pool(self):
            return self._cc

        def _build_pool(self):
            """Allocate the layer's recurrent pool from live shard dimensions and sequence capacity."""
            from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE

            from ...ops.gdn import build_state_pool as build_pool

            if int(FLA_CHUNK_SIZE) != self.chunk_size:
                raise BindingError(
                    f"{self.prefix}: GDN.chunk_size {self.chunk_size} != the cpr kernel's pinned chunk {FLA_CHUNK_SIZE}"
                )
            live = self._live[0]
            conv_weight = live.conv_weight()  # [D, W]
            if conv_weight.is_meta:
                raise BindingError(
                    f"{self.prefix}: the pool is allocated in __init__ and sized off the LIVE parameters, "
                    "so the state layer must be constructed after shard() (bind(), not build)"
                )
            dk, dv = live.key_head_dim, live.value_head_dim
            hk_local, hv_local = live.key_heads, live.value_heads
            cc = build_pool(
                max_num_seqs=self.max_num_seqs,
                chunk_size=self.chunk_size,
                on_alloc=self._register_pool_tensor,
                conv_weight=conv_weight,
                conv_bias=None,
                A_log=live.a_log(),
                dt_bias=live.dt_bias(),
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
                "[isoexec-vllm] %s: %s pool built in __init__ (C=%d, capacity=%d, slot_map=%d)",
                self.prefix,
                type(cc).__name__,
                self.chunk_size,
                self.max_num_seqs,
                int(cc.slot2row.numel()),
            )
            return cc

        def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
            """Register each newly allocated recurrent-state tensor as a module buffer."""
            buf = "cpr_" + name.lstrip("_")
            self.register_buffer(buf, tensor, persistent=False)
            self._pool_buffers[name] = buf

        def assert_pool_buffers_current(self) -> None:
            """Verify that registered buffers still reference the recurrent pool's current tensors."""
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
            """Return recurrent state with current weights rebound after synchronization."""
            self.assert_pool_buffers_current()
            live = self._live[0]
            self._cc.conv_weight, self._cc.conv_bias = live.conv_weight(), None
            self._cc.A_log, self._cc.dt_bias = live.a_log(), live.dt_bias()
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


# Per-layer engine core bindings.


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
    """Return one storage-sharing view when projected columns are adjacent; otherwise return None."""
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


def _gdn_core_stage_fn(state_layer):
    """Run the GDN core using adjacent pre-convolution projections and the bound recurrent state.

    ``chunk_size`` is the ninth positional argument the ``Stack`` mixer passes and the component
    tier does not have: the chunk length is the cpr kernel's pin, implied by ``(impl, version)``,
    and ``isoexec.nn.GDN`` holds no second copy of it to hand over. It defaults so that ONE callable
    serves both call conventions -- and it is deleted unread either way, because the state layer
    reads the pinned value off the pool it built.
    """

    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None):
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


# Engine model wrapper.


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
    """Check vLLM compatibility during model construction, after the worker device is selected."""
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
    from ...ops.gdn import gdn_cpr_min_pages

    return bool(gdn_cpr_min_pages())


class UnifiedModelVLLMWrapper(nn.Module):
    """vLLM model class hosting the unified model (dense capability tuple: not hybrid)."""

    # Collapse identical text-only MRoPE rows while satisfying vLLM's required interface.
    supports_mrope = True
    # Expose the pipeline-stage methods required by vLLM.
    supports_pp = True
    ARCH = ARCH_DENSE

    # -- vLLM reads the state geometry off the CLASS before any instance exists -------------------------
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        if _min_pages():
            from ...ops.gdn import GDN_CPR_MIN_STATE_SHAPES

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
        # The MODEL TIER, and nothing else: absent (the default) is the incumbent ``common.Stack``
        # built from ``cfg`` and an ``OpTable``; a folder names the ``isoexec.nn`` model this engine
        # shards and places instead. Everything downstream reads ``self.surface``.
        self.component_model = component_model_folder(vllm_config)
        self.model_tier = STACK_TIER if self.component_model is None else COMPONENT_TIER
        refusals = install_refusals(
            vllm_config, self.run_config, self.cfg, component_model=self.component_model
        )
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

        # Alias the relocated FLA package after CUDA device selection.
        from .fla_compat import install_fla_namespace_compat

        install_fla_namespace_compat()

        # Check vLLM compatibility during construction, when CUDA imports are safe.
        _check_vllm_surface()

        # Install native-pool MoE packing even when registration bypasses the general plugin.
        _install_sleepable_moe_allocator()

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

        # Bindings + model (meta): the reference table with the two engine seams, or -- on the
        # component tier -- the model folder's own module, which carries no table at all.
        self.attention_binding = PagedAttentionBinding()
        self.state_binding = CprStatePoolBinding()
        if self.model_tier == COMPONENT_TIER:
            # No ``trainer_op_table`` here, and that is a refusal rather than an omission: the
            # component tier resolves every op through ``nn.place``, so a table built beside it
            # would be a composition nothing consults. ``install_trainer_kernels`` above is what
            # this host needed from that module, and it has already run.
            from ...checks.config import config_snapshot

            self.base_table = self.table = None
            self.core_model = build_component_model(self.component_model, read_hf_config_dict(self.model_path))
            # The config half of the tree form, taken of the WHOLE meta tree before it is placed.
            # ``state_for`` takes it by TYPE and says why: a snapshot is the statement that it was
            # read before ``nn.place`` could prune the mixture's experts or the pipeline cut could
            # drop the other stages' rows, and a bare digest cannot say that it was.
            self._config_snapshot = config_snapshot(self.core_model)
        else:
            self.base_table = trainer_op_table(self.cfg)
            self.table = engine_op_table(self.cfg, self.base_table)
            self.core_model = build_unified_model(self.cfg, self.table)
            self._config_snapshot = None
        self.attn_layers = nn.ModuleList()
        self.state_layers = nn.ModuleList()

        # Shard first, then bind engine operations and attach the resolved checks.
        self._install()

    # -- install = shard() (materialize + load + collectives) then bind (the two engine seams) ----------------
    def _install(self) -> None:
        self._materialize()
        self._bind()

    def _placement(self):
        """Build the engine placement from the live TP group and whole-unit replication policy."""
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
        """Use vLLM's validated DP-major/TP-minor EP group with whole experts on each owner."""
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
            # Use P2P on one-rank-per-GPU engine groups unless explicitly disabled.
            from ...ops.collectives.pik_tp_invariant import select_engine_transport

            self.pik_transport_intent = select_engine_transport("ENGINE")
        stage_rows = self._stage_rows(placement.pp)
        if self.model_tier == COMPONENT_TIER:
            # The inventory is read of the WHOLE meta tree, before ``shard_component`` cuts and
            # places it: that is the only moment it describes the model rather than this rank's
            # share of it, and the weight sync needs the global picture. ``shard_component`` makes
            # the pipeline cut itself (it has to, to plan before it places), so there is no separate
            # ``slice_*`` call on this arm.
            from ...nn import inventory as _inventory

            whole = _inventory(self.core_model)
            shard_component(
                self.core_model, placement, device=device, weights=self.model_path, stage_rows=stage_rows
            )
            surface = component_surface(self.core_model, inventory=whole, snapshot=self._config_snapshot)
        else:
            from ...schema import MLA

            if stage_rows is not None:
                slice_stage(self.core_model, stage_rows)
            shard(self.core_model, placement, device=device, weights=self.model_path,
                  pack_experts_at_allocation=any(isinstance(mixer, MLA) for mixer, _ in self.cfg.layers),
                  stage_rows=stage_rows)
            self.table = self.core_model.ops  # the sharded table (collectives installed)
            surface = stack_surface(self.core_model, cfg=self.cfg, table=self.table)
        self.surface = surface
        self.placement = placement
        if placement.sp:
            from .sequence_parallel import EngineSequenceParallel

            self._engine_sp_layout = EngineSequenceParallel(placement)
        self.stage_rows = stage_rows
        self.is_first_stage = stage_rows is None or stage_rows.pre
        self.is_last_stage = stage_rows is None or stage_rows.post
        self._pp_forwards_noted = 0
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
        """Give every held row its cache-bearing core, and the head the two stages the engine owes.

        The loop reads :attr:`EngineSurface.rows` and no line of it asks which model tier it is on.
        What each tier does with the resolution it is handed is that tier's own adapter: the
        ``Stack`` assigns ``mixer.core``, and an ``isoexec.nn`` mixer takes the whole resolution
        through ``attach_core``, which records the provenance on the module that runs it and settles
        what the core's own ``owns`` leaves for the standalone convolution.
        """
        vc: VllmConfig = self.vllm_config
        cache_config = vc.cache_config
        gdn = gdn_rows(self.cfg)
        if gdn:
            from ...ops.gdn import (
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
        # The mixer RECORDS, by decoder-row index: what the cache projections read. They come from
        # the carrier config on both tiers, because vLLM sized its pages from that same config
        # before any model existed; ``_check_state_declarations`` is where a tier that declares the
        # cache itself has its declaration compared against this one.
        records = decoder_rows(self.cfg)
        for row in self.surface.rows:
            ns, index, mixer = row.ns, row.index, row.mixer
            if row.kind == MLA_KIND:
                from .mla import make_attention, stage, install_kv_wake_reset
                if vc.model_config.enable_sleep_mode:
                    install_kv_wake_reset()
                spec = mixer.spec
                attn = make_attention(num_heads=mixer.num_q_heads, kv_lora_rank=spec.kv_lora_rank,
                    qk_rope_head_dim=spec.qk_rope_head_dim, scale=row.scale, cache_config=cache_config,
                    prefix=f'{ns}.mixer.core')
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                row.attach_core(
                    engine_resolution("attention.core.mla", self.table["attention.core.mla"].impl_id, stage(attn))
                )
                n_mla += 1
            elif row.kind == ATTN:
                pk = project_attention_kv(self.cfg, index, records[index][0], tp=self.tp_size)
                self._check_state_declarations(row, pk.layer_ref, index)
                if row.local_units != (pk.num_q_heads_local, pk.num_kv_heads_local):
                    raise BindingError(
                        f"{ns}: shard() left {row.local_units} local heads but the projection says "
                        f"({pk.num_q_heads_local}, {pk.num_kv_heads_local})"
                    )
                attn = PagedAttention(
                    num_heads=pk.num_q_heads_local,
                    head_size=pk.head_dim,
                    scale=row.scale,
                    num_kv_heads=pk.num_kv_heads_local,
                    cache_config=cache_config,
                    quant_config=None,
                    prefix=f"{ns}.mixer.core",
                    **({"head_size_v": pk.v_head_dim} if pk.v_head_dim != pk.head_dim else {}),
                )
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                # No inputs, for the reason ``gdn_core_resolution`` gives at length: the kernel, the
                # backend and the causal window are implied by ``(impl, version)`` and are reported
                # by ``attention_binding.describe()``, which the receipt already carries.
                row.attach_core(
                    engine_resolution(
                        "attention.core.gqa",
                        PagedAttentionBinding.impl_id,
                        _attention_stage_fn(self.attention_binding, ns),
                    )
                )
                n_attn += 1
            elif row.kind == GDN_KIND:
                proj = project_gdn_state(self.cfg, index, records[index][0], tp=self.tp_size, conv_layout=layout)
                self._check_state_declarations(row, proj.layer_ref, index)
                if row.local_units != (proj.local["num_key_heads"], proj.local["num_value_heads"]):
                    raise BindingError(f"{ns}: shard() local heads {row.local_units} != projection {proj.local}")
                st = StateLayer(
                    vllm_config=vc, prefix=f"{ns}.mixer.state", live=row.gdn, projection=proj, min_pages=min_pages
                )
                self.state_layers.append(st)
                self.state_binding.bind(ns, st)
                row.attach_core(gdn_core_resolution(f"{ns}.mixer", _gdn_core_stage_fn(st)))
                n_gdn += 1
        self._bind_head_stages()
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

    def _check_state_declarations(self, row, layer_ref: str, index: int) -> None:
        """A tier that declares its own engine-side cache has it compared against the config's.

        vLLM sizes its KV and Mamba pages from the CLASSMETHODS above, before any instance exists,
        and those read the ``ModelConfig``. An ``isoexec.nn`` component declares the same cache
        itself, through ``state_specs()``. Two declarations of one cache is exactly the drift this
        refactor removes everywhere else, and here the second one cannot be removed -- the engine
        genuinely has to answer before it has a model -- so it is compared instead, at the one
        moment both are in hand. A row whose tier makes no second declaration (the ``Stack``, whose
        specs ARE ``common/state.py``'s) compares nothing, which is the true statement for it.
        """
        if not row.state_specs:
            return
        from ...common.state import row_state_specs

        declared = tuple(row_state_specs(decoder_rows(self.cfg)[index]))
        if tuple(row.state_specs) != declared:
            raise BindingError(
                f"{layer_ref}: the component declares engine state {list(row.state_specs)} and the config "
                f"fold declares {list(declared)}; vLLM sized its pages from the second before this model "
                f"existed, so a difference here is a cache the forward does not fit"
            )

    def _bind_head_stages(self) -> None:
        """The two scoring stages an ENGINE owes, and which side owes them.

        ``logprobs.lm_head_slice`` is ``sampled_rows`` here because vLLM selected the sampler's rows
        before ``compute_logits`` was called; the trainer's ``identity`` is the other member of the
        same ``logprobs.row_select`` twin class, and which rows arrived is what the two compare.
        ``logprobs.log_softmax`` is the family's own recipe carrying this rank's vocab-parallel
        group -- the id read off the family facade, exactly as ``engine_op_table`` reads it off the
        trainer table it adapts, and the callable the engine's own, because the engine normalizes a
        FULL row (the full-distribution comparison asks for one) over columns it must gather first.

        The two are passed as THUNKS, not as built resolutions. The tier whose table already states
        both has nothing to fill and calls neither, and a resolution built for an adapter that
        discards it would be a composition nothing consults -- small here, and the same mistake this
        port refuses at every other size.
        """

        def slice_stage():
            return engine_resolution("logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows)

        def log_softmax_stage():
            from ...nn import resolve as resolve_op
            from ...nn._seams import bind_seam

            site = "lm.head.log_softmax"
            family = resolve_op("logprobs.log_softmax", site=site)
            stage = engine_resolution(family.op, family.impl, log_softmax_rowinv_full)
            if self.placement.tp.size == 1:
                return stage
            # At TP>1 the vocabulary is column-split, so the normalizer sums over columns this rank
            # does not hold. The group is a host handle a component never creates, which is why the
            # head left this slot unbound; it is handed over as the same keyword seam, under the
            # same name, that a trainer's head is handed (``nn/head.py::SEAM_GROUP``).
            return bind_seam(stage, site=site, group=self.placement.tp.group)

        self.surface.attach_head_stages(slice_stage, log_softmax_stage)

    def _attach_checks(self) -> None:
        """Attach compatibility checks after sharding and all engine bindings are complete."""
        from ...checks.handshake import attach, state_for
        from ...models import precision_for
        from .nccl_channels import channel_limits

        variant = self.run_config.precision_variant
        # The two forms of `state_for`, one per model tier: a composition READ off an assembled
        # OpTable, or one read off the placed tree beside the snapshot taken before it was placed.
        # They fold to the same records and therefore to the same execution digest; what differs is
        # where the composition was read, and a call that named both would describe two models.
        attach(
            self,
            state_for(
                host="vllm",
                **self.surface.composition(),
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
                # The tree form needs no such fold: the records name the ops THIS stage resolved,
                # which is what the config fold was approximating, so it derives `reached` itself.
                reached=(
                    None
                    if self.stage_rows is None or self.model_tier == COMPONENT_TIER
                    else stage_reached_ops(self.cfg, self.stage_rows)
                ),
            ),
        )

        if "isoexec" in (self.vllm_config.additional_config or {}):
            from .scoring_temperature import install

            install(self, self.run_config.score_temperature)

        from .engagement import install as install_engagement_check

        install_engagement_check()

    # -- vLLM model protocol ------------------------------------------------------------------------------
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.surface.embed_input_ids(input_ids)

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
        """Allocate the residual-stream receive buffer for a non-first pipeline stage."""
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
        # Reuse host-computed sequence lengths to avoid per-layer GPU synchronization.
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
            h = inputs_embeds if inputs_embeds is not None else self.surface.embed_input_ids(input_ids)
            if getattr(self, "engine_sp", False):
                from ...checks.handshake import state_of

                return self._engine_sp_layout.forward(
                    self.core_model, h, seq, actual_tokens=_n_actual, max_query_len=max_q,
                    weight_version=state_of(self).weight_version,
                )
            # ``run_rows`` then ``final_norm`` is what each tier's own ``forward`` composes, spelled
            # out here so the staged branch below is the SAME two calls with the norm made
            # conditional -- one decoder path, not two that have to be kept equal.
            return self.surface.final_norm(self.surface.run_rows(h, seq))
        # Embed on the first stage, run local decoder rows, and normalize only on the final stage.
        if self.is_first_stage:
            h = inputs_embeds if inputs_embeds is not None else self.surface.embed_input_ids(input_ids)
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
        h = self.surface.run_rows(h, seq)
        if not self.is_last_stage:
            from vllm.sequence import IntermediateTensors

            if h.dtype != self._stream_dtype():
                raise BindingError(
                    f"pipeline stage boundary: this stage's stream is {h.dtype} but the next stage buffers it as "
                    f"{self._stream_dtype()}; the copy would re-round it (A36)"
                )
            return IntermediateTensors({"hidden_states": h})
        return self.surface.final_norm(h)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute the model's FP32 logits, gather vocabulary shards in rank order, and remove padding."""
        if not getattr(self, "is_last_stage", True):
            raise BindingError("compute_logits on a pipeline stage that does not own the head (A8)")
        h = self.surface.lm_head_slice(hidden_states)
        local = (self.surface.head_output(h, replicated_tokens=True)
                 if getattr(self, "engine_sp", False) else self.surface.head_output(h))
        group = self.placement.tp.group if getattr(self, "placement", None) is not None else None
        return self.surface.trim_to_vocab(gather_vocab(local, group).to(torch.float32))

    # -- weights ----------------------------------------------------------------------------------------------
    def _name_map(self) -> tuple[dict, set[str]]:
        """Cache logical parameter names and vLLM prefixes for repeated weight-sync chunks."""
        if self._param_cache is None:
            params = dict(self.core_model.named_parameters())
            self._param_cache = (params, {"core_model." + n for n in params})
            # Include declared synchronized buffers and reject unknown weight names.
            self._sync_names = set(params) | {n for n, b in self.core_model.named_buffers() if b is not None}
        return self._param_cache

    def _param_names(self) -> set[str]:
        # A COPY, 0.66 ms: before the cache every caller got a private set, and handing out an alias
        # to long-lived internal state would be a semantic change riding along with a perf one.
        return set(self._name_map()[1])

    def load_weights(self, weights) -> set[str]:
        """Load synchronized logical shards into live parameters; checkpoint loading uses a separate path."""
        if not self._materialized:
            raise RuntimeError("[isoexec-vllm] weight sync arrived before the model was materialized")
        from ... import api

        self._name_map()  # fills `_sync_names`
        known = self._sync_names
        # Skip tensors belonging to other stages by declared name rules; reject unknown names.
        from ..parallel import decoder_row_namespaces, other_stage_prefixes

        other = (
            other_stage_prefixes(decoder_row_namespaces(self.core_model), self.stage_rows)
            if self.stage_rows is not None
            else ()
        )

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

    # -- scoring ----------------------------------------------------------------------------------------------
    def compute_logprobs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """``logprobs.log_softmax`` over ``logits / T``, through whichever tier holds the stage."""
        return self.surface.log_probs(logits_fp32, targets, temperature)

    @property
    def engagement_source(self):
        """The ``(op, impl)`` source check 6's census is keyed on -- the table, or the tree's records.

        ``checks/engagement.py`` takes either, and which one this process has is the model tier's
        answer, so it is asked of the surface rather than read off an attribute one tier does not
        set. The records are re-walked here rather than kept from install: the census reads LIVE
        counters keyed on the pairs, and a pair list held since install could only ever be the same
        list or a stale one.
        """
        return self.surface.engagement_source()

    # -- report material -----------------------------------------------------------------------------------
    def describe(self) -> dict:
        return {
            "arch": self.ARCH,
            # Which MODEL TIER ran, and -- on the component tier -- which model folder it was built
            # from. The tier alone is half an answer to "what is this composition": the folder is
            # what a deployment declared and what a reader opens.
            "model_tier": self.surface.tier,
            "component_model": self.component_model,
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
            # The logical tensor count of the WHOLE model, as this tier reads it: a ``ModelConfig``
            # fold on one side, the modules that registered the parameters on the other.
            "inventory": len(self.surface.table),
            # What this host will hand a peer, in place of the contract identities that used to be
            # reported here: the digests it resolved, which are what the peer compares.
            "checks": _checks_receipt(self),
            "table": self.surface.ops_report(),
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
        """Return Mamba state-copy functions for aligned prefix-cache operation."""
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
    "component_tier_refusals",
    "ENGINE_PROVIDER",
    "gdn_core_resolution",
    "SLICE_IMPL",
    "engine_resolution",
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
