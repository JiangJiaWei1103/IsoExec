"""vLLM execution of authored V2 stage programs and contract-owned resources.

Imports of vLLM and its CUDA implementations are worker-local. The authored
stage and native cache resources have separate ownership; no V1 layer surface
or model schema is reconstructed here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from importlib import import_module
from typing import Any, TYPE_CHECKING

import torch
from torch import nn

from isoexec.model.binding import bind_stateful_op
from isoexec.model.contract import ModelContract
from isoexec.model.v2.metadata import ModelMetadata
from isoexec.model.v2.prepare import LocalStoragePreparation, PreparedStage
from isoexec.checks import Refusal
from isoexec.nn.head import LMHead
from isoexec.runtimes.engine_ops import (
    BindingError, SLICE_IMPL, engine_resolution, gather_vocab,
    lm_head_slice_sampled_rows, log_softmax_rowinv_full,
)
from isoexec.runtimes.vllm.bindings import CprStatePoolBinding, PagedAttentionBinding
from isoexec.runtimes.vllm.state_providers import StateResourceContext, contract_providers
from isoexec.schema import SequenceContext, torch_dtype

from .preinstance import PreInstanceFacts, preinstance_facts

if TYPE_CHECKING:
    from isoexec.model.v2.source import ModelSource
    from isoexec.model.v2.sync_state import StageSynchronization, UpdateAuthority
    from isoexec.schema import Placement
    from isoexec.sync.v2_receiver import V2WeightUpdate

def _native(module: str) -> Any:
    return import_module(module)


PROVIDER = "runtimes.vllm.v2"
ARCH_DENSE = "IsoExecV2ForCausalLM"
ARCH_HYBRID = "IsoExecV2HybridForCausalLM"
TOKEN_IDS_KEY = "roots/input_ids"


def _text_sequence_context(metadata: ModelMetadata, input_ids: torch.Tensor,
                           positions: torch.Tensor, *, query_start_loc: torch.Tensor | None,
                           max_query_len: int | None, max_seq_len: int | None = None,
                           num_tokens: int, check_mrope: bool = True) -> SequenceContext:
    """Bind the position rank declared by authored components to V2 root inputs."""
    from isoexec.runtimes.vllm.bindings import engine_sequence_context

    seq = engine_sequence_context(input_ids, positions, query_start_loc=query_start_loc,
                                  max_query_len=max_query_len, max_seq_len=max_seq_len,
                                  num_tokens=num_tokens, check_mrope=check_mrope)
    if any(facts.get("mrope_section") is not None for facts in metadata.component_facts.values()):
        native_positions = positions.to(dtype=torch.int64)
        if native_positions.ndim == 1:
            native_positions = native_positions.expand(3, -1)
        # Native MRoPE buffers are [3, capacity] views sliced to this step's T.
        # The standard dynamic capture contract requires canonical [3, T] strides.
        seq = replace(seq, positions=native_positions.clone(memory_format=torch.contiguous_format))
    return seq


def mamba_state_shapes(metadata: ModelMetadata, *, tp: int, conv_layout: str = "DS",
                       min_pages: bool = False) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Project global declarations before a wrapper or cache pool exists."""
    return _mamba_state_shapes(metadata.contract, tp=tp, conv_layout=conv_layout, min_pages=min_pages)


def _mamba_state_shapes(contract: ModelContract, *, tp: int, conv_layout: str = "DS",
                        min_pages: bool = False) -> tuple[tuple[int, ...], tuple[int, ...]]:
    projections = tuple(provider.gdn_cache_projection(contract, ref.module_path, tp=tp, conv_layout=conv_layout)
                        for ref, provider in contract_providers(contract) if provider.gdn_cache_projection is not None)
    if not projections:
        raise BindingError("V2 mamba cache query requires a declared gdn.core StateRef")
    shapes = {(item.conv_shape, item.ssm_shape) for item in projections}
    if len(shapes) != 1:
        raise BindingError("V2 GDN StateRefs project to different cache shapes; vLLM's model cache query requires one geometry")
    if min_pages:
        return _native("isoexec.ops.gdn").GDN_CPR_MIN_STATE_SHAPES
    return next(iter(shapes))


def mamba_state_dtypes(metadata: ModelMetadata) -> tuple[torch.dtype, torch.dtype]:
    """Read declared state dtypes without constructing native resources."""
    return _mamba_state_dtypes(metadata.contract)


def _mamba_state_dtypes(contract: ModelContract) -> tuple[torch.dtype, torch.dtype]:
    projections = tuple(provider.gdn_cache_projection(contract, ref.module_path, tp=1)
                        for ref, provider in contract_providers(contract) if provider.gdn_cache_projection is not None)
    if not projections:
        raise BindingError("V2 mamba cache query requires a declared gdn.core StateRef")
    dtypes = {(item.conv_dtype, item.ssm_dtype) for item in projections}
    if len(dtypes) != 1:
        raise BindingError("V2 GDN StateRefs declare different cache dtypes; vLLM's model cache query requires one pair")
    conv, ssm = next(iter(dtypes))
    return torch_dtype(conv), torch_dtype(ssm)


def attach_engine_head(prepared: PreparedStage) -> None:
    """Complete sampler-owned head slots and gather before the authored trim."""
    heads = tuple((path, module) for path, module in prepared.module.named_modules() if isinstance(module, LMHead))
    if not heads:
        return
    if len(heads) != 1:
        raise BindingError("V2 final stage requires one terminal LMHead")
    path, head = heads[0]
    head.slots.lm_head_slice = engine_resolution("logprobs.lm_head_slice", SLICE_IMPL,
                                               lm_head_slice_sampled_rows, provider=PROVIDER)
    group = None if prepared.placement.tp.size == 1 else prepared.placement.tp.group
    bound = head.slots.resolved()["head"]

    def global_head(hidden, weight):
        # Each rank retains its local weight. Reconstruction precedes trimming,
        # so padding on the final rank cannot shift vocabulary column ownership.
        return gather_vocab(bound.fn(hidden, weight), group).to(torch.float32)

    head.slots.head = replace(bound, fn=global_head)
    family = head._op_table.bind("logprobs.log_softmax", site=f"{path}.log_softmax")
    head.slots.log_softmax = (family if head._op_table.mode == "reference" else
                             replace(family, fn=log_softmax_rowinv_full, provider=PROVIDER))


class VLLMResources(nn.Module):
    """Own only native cache layers and their static-context registrations."""

    def __init__(self, vllm_config: Any) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.layers = nn.ModuleList()
        self.attention = PagedAttentionBinding()
        self.recurrent = CprStatePoolBinding()
        self.names: dict[str, str] = {}
        self._owned_context: dict[str, nn.Module] = {}
        self.closed = False

    def close(self) -> None:
        """Remove this owner's registrations, preserving unrelated models."""
        context = self.vllm_config.compilation_config.static_forward_context
        for name, layer in self._owned_context.items():
            if context.get(name) is layer:
                del context[name]
        self._owned_context.clear()
        self.closed = True

    def metadata(self) -> Any:
        if self.closed:
            raise BindingError("vLLM V2 native resources have been closed")
        metadata = _native("vllm.forward_context").get_forward_context().attn_metadata
        if isinstance(metadata, list):
            if len(metadata) != 1:
                raise BindingError("V2 stage expects one engine metadata group")
            metadata = metadata[0]
        if isinstance(metadata, Mapping):
            for name in self.names.values():
                if metadata.get(name) is not None:
                    return metadata[name]
            if metadata:
                # A stateless stage still receives global request metadata.
                return next(iter(metadata.values()))
            return None
        return metadata

    def bind(self, prepared: PreparedStage, *, prefix: str = "", conv_layout: str = "DS",
             min_pages: bool = False) -> None:
        """Realize local StateRefs using original FQNs and their op facts."""
        if self.closed or self.names:
            raise BindingError("vLLM V2 resources are closed or already bound")
        contract, tp = prepared.module.plan.contract, prepared.placement.tp.size
        context = self.vllm_config.compilation_config.static_forward_context
        attempted: set[str] = set()
        try:
            for ref, provider in contract_providers(contract):
                module = prepared.module.get_submodule(ref.module_path)
                name = f"{prefix}.{ref.module_path}.{provider.resource_suffix}".lstrip(".")
                if name in context:
                    raise BindingError(f"V2 cache resource {name!r} already exists in the static forward context")
                attempted.add(name)
                layer, bound = provider.realize(StateResourceContext(
                    contract, ref, module, self.vllm_config, name, tp, conv_layout, min_pages,
                    self.attention, self.recurrent, _native, PROVIDER))
                self.layers.append(layer)
                self.names[ref.module_path] = name
                bind_stateful_op(prepared.module, ref, bound)
            self._owned_context.update({name: context[name] for name in attempted if name in context})
            attach_engine_head(prepared)
        except BaseException:
            self._owned_context.update({name: context[name] for name in attempted if name in context})
            self.close()
            raise


def _source_config(vllm_config: Any):
    from isoexec.model.v2.source import ModelSource

    settings = (vllm_config.additional_config or {}).get("isoexec") or {}
    source = ModelSource.from_dict(settings.get("model_source"))
    raw = settings.get("raw_model_config")
    if not isinstance(raw, Mapping) or any(not isinstance(key, str) for key in raw):
        raise BindingError("vLLM V2 requires additional_config.isoexec.raw_model_config as a JSON mapping")
    return source, dict(raw)


def metadata_for_config(vllm_config: Any) -> PreInstanceFacts:
    """Share immutable global facts among this process's native class queries."""
    source, raw = _source_config(vllm_config)
    return preinstance_facts(source, raw, max_tokens=int(vllm_config.scheduler_config.max_num_batched_tokens))


def _conv_layout() -> str:
    utils = _native("vllm.model_executor.layers.mamba.mamba_utils")
    return "DS" if utils.is_conv_state_dim_first() else "SD"


def _min_pages() -> bool:
    return bool(_native("isoexec.ops.gdn").gdn_cpr_min_pages())


def native_placement(vllm_config: Any):
    """Use live native groups, retaining existing IsoExec shard/communication semantics."""
    from isoexec.runtimes.parallel import placement_from_spec
    from isoexec.runtimes.vllm.wrapper import engine_ep_rank_refusal, run_config_from_vllm
    from isoexec.runtimes.vllm.sequence_parallel import requested
    from isoexec.schema import Axis

    run = run_config_from_vllm(vllm_config)
    spec = run.placement
    settings = (vllm_config.additional_config or {}).get("isoexec") or {}
    policy = settings.get("placement_policy") or {}
    if policy:
        if set(policy) != {"leaves", "leaf_dtype"}:
            raise BindingError("V2 placement_policy requires leaves and leaf_dtype")
        spec = replace(spec, leaves=policy["leaves"], leaf_dtype=policy["leaf_dtype"])
    one = Axis(1, 0, None)
    tp, pp, ep, dp, etp = one, one, one, one, one
    groups = None
    if spec.tp > 1 or spec.ep > 1:
        groups = _native("vllm.distributed").get_tp_group()
        if int(groups.world_size) != spec.tp:
            raise BindingError("vLLM TP process group disagrees with V2 placement")
        tp = Axis(spec.tp, int(groups.rank_in_group), groups.device_group)
        etp = tp
    pp_size = int(vllm_config.parallel_config.pipeline_parallel_size)
    if pp_size > 1:
        pp_group = _native("vllm.distributed").get_pp_group()
        if int(pp_group.world_size) != pp_size:
            raise BindingError("vLLM PP process group disagrees with V2 placement")
        pp = Axis(pp_size, int(pp_group.rank_in_group), pp_group.device_group)
    if spec.ep > 1:
        distributed = _native("vllm.distributed")
        dp_group, ep_group = distributed.get_dp_group(), distributed.get_ep_group()
        reason = engine_ep_rank_refusal(spec.ep, int(dp_group.world_size), tp.size,
                                        int(dp_group.rank_in_group), tp.rank,
                                        int(ep_group.world_size), int(ep_group.rank_in_group))
        if reason:
            raise BindingError(reason)
        ep = Axis(spec.ep, int(ep_group.rank_in_group), ep_group.device_group)
        dp = Axis(int(dp_group.world_size), int(dp_group.rank_in_group), dp_group.device_group)
        etp = one
    elif int(vllm_config.parallel_config.data_parallel_size) > 1:
        dp_size = int(vllm_config.parallel_config.data_parallel_size)
        dp_group = _native("vllm.distributed").get_dp_group()
        if int(dp_group.world_size) != dp_size:
            raise BindingError("vLLM DP process group disagrees with V2 placement")
        dp = Axis(dp_size, int(dp_group.rank_in_group), dp_group.device_group)
        spec = replace(spec, dp=dp_size)
    return placement_from_spec(spec, tp=tp, ep=ep, dp=dp, pp=pp, etp=etp, cp=one,
                               host_groups=groups, sp=requested(vllm_config))


def _weight_transfer_refusal(transfer: Any) -> str | None:
    if transfer is None:
        return None
    backend = transfer.get("backend") if isinstance(transfer, Mapping) else getattr(transfer, "backend", None)
    if backend not in ("ipc", "nccl", "skyrl_ipc", "skyrl_nccl"):
        return (
            "V2 canonical weight updates require an IPC or NCCL receive engine; "
            f"weight_transfer_config.backend={backend!r} is unsupported"
        )
    return None


def _expert_capture_refusal(ep: int, mode: str) -> str | None:
    # The existing expert dispatcher exchanges data-dependent counts and reads
    # them on the CPU before variable-split all_to_all_single. A captured graph
    # cannot freeze those counts for later requests. Keep EP active in eager.
    if ep > 1 and mode != "NONE":
        return "IsoExec expert parallelism requires explicit cudagraph_mode='NONE' for variable-split expert dispatch"
    return None


def validate_native_config(vllm_config: Any, metadata: ModelMetadata) -> None:
    """Check resolved native fields without routing authored models through V1 schemas."""
    parallel, model = vllm_config.parallel_config, vllm_config.model_config
    cache, compilation = vllm_config.cache_config, vllm_config.compilation_config
    reasons = []
    from isoexec.runtimes.vllm.wrapper import owned_engine_ep

    ep = owned_engine_ep(vllm_config)
    expert_capture = _expert_capture_refusal(ep, compilation.cudagraph_mode.name)
    if expert_capture is not None:
        reasons.append(expert_capture)
    if ep > 1:
        if not any(facts.get("kind") == "moe" for facts in metadata.component_facts.values()):
            reasons.append("owned expert parallelism requires declared MoE components")
        if ep != parallel.data_parallel_size * parallel.tensor_parallel_size:
            reasons.append("owned expert parallelism must equal native data_parallel_size x tensor_parallel_size")
        if not model.is_moe:
            reasons.append("native MoE classification must coordinate every DP worker for owned expert dispatch")
    transfer_refusal = _weight_transfer_refusal(getattr(vllm_config, "weight_transfer_config", None))
    if transfer_refusal is not None:
        reasons.append(transfer_refusal)
    if vllm_config.use_v2_model_runner:
        reasons.append("IsoExec's contracted raw-logprob producer currently uses vLLM Model Runner V1")
    if model.logprobs_mode != "raw_logprobs":
        reasons.append("contracted engine scoring requires logprobs_mode='raw_logprobs'")
    if not model.disable_cascade_attn:
        reasons.append("the paged attention binding requires cascade attention to be disabled")
    if model.dtype != torch.bfloat16 or str(cache.cache_dtype) not in ("auto", "bfloat16"):
        reasons.append("the native cache bindings currently require bf16 model/cache tensors")
    if getattr(cache, "kv_cache_dtype_skip_layers", None):
        reasons.append("native per-layer KV quantization overrides are outside the bf16 cache contract")
    if getattr(cache, "sliding_window", None) is not None and any(
        provider.paged_attention for _ref, provider in contract_providers(metadata.contract)
    ):
        reasons.append("the declared paged attention providers retain full history; a native sliding-window cache changes that contract")
    if model.quantization is not None:
        reasons.append("native quantization must not replace the authored component precision bindings")
    if (parallel.decode_context_parallel_size, parallel.prefill_context_parallel_size) != (1, 1):
        reasons.append("the native CUSTOM paged cache provider does not support engine context parallelism")
    if parallel.world_size != parallel.tensor_parallel_size * parallel.pipeline_parallel_size:
        reasons.append("the native worker world must equal tensor_parallel_size x pipeline_parallel_size")
    if parallel.enable_expert_parallel or parallel.enable_eplb or parallel.enable_dbo:
        reasons.append("native expert dispatch/load balancing and dual-batch overlap bypass IsoExec's placement semantics")
    if vllm_config.lora_config is not None or vllm_config.kv_transfer_config is not None:
        reasons.append("native LoRA and external KV transfer require separate component/cache bindings")
    if vllm_config.speculative_config is not None:
        reasons.append("the V2 text adapter currently requires speculative decoding and MTP to be disabled")
    if int(compilation.mode) != 0:
        reasons.append("native compilation must not rewrite the resolved operation bindings; use CompilationMode.NONE")
    from isoexec.runtimes.vllm.sequence_parallel import requested

    if requested(vllm_config) != bool(compilation.pass_config.enable_sp):
        reasons.append("native SP padding and the authored stage SP placement must be enabled together")
    if vllm_config.structured_outputs_config.backend != "auto":
        reasons.append("a pinned structured-output backend can mutate the contracted raw scoring rows")
    has_gdn = any(provider.gdn_cache_projection is not None for _ref, provider in contract_providers(metadata.contract))
    if has_gdn:
        from isoexec.runtimes.vllm.gdn_engine_patch import assert_engine_args_compatible

        try:
            assert_engine_args_compatible({"enable_prefix_caching": cache.enable_prefix_caching,
                                           "enable_chunked_prefill": vllm_config.scheduler_config.enable_chunked_prefill,
                                           "speculative_config": None},
                                          capturing=compilation.cudagraph_mode.name != "NONE")
        except (ValueError, RuntimeError) as exc:
            reasons.append(str(exc))
        if cache.enable_prefix_caching and cache.mamba_cache_mode != "align":
            reasons.append("GDN prefix caching requires the native aligned state lattice")
    if reasons:
        raise BindingError("vLLM V2 deployment is unsupported:\n  - " + "\n  - ".join(reasons))


def _build_runtime(vllm_config: Any):
    if not torch.cuda.is_available():
        raise BindingError("vLLM V2 production construction requires a selected CUDA worker device")
    get_pp_indices = _native("vllm.distributed.utils").get_pp_indices
    from isoexec.model.v2.partition import partition
    from isoexec.model.v2.prepare import materialize_stage, prepare_model
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.model.v2.text import text_inputs
    from isoexec.model.v2.profiles import capture_profiles
    from isoexec.runtimes.precision import pin_fp32_ieee
    from isoexec.runtimes.trainer_installs import install_trainer_kernels
    from isoexec.runtimes.vllm.compat import check_vllm_compat
    from isoexec.runtimes.vllm.vllm_plugin import alloc_sleepable
    set_buffer_allocator = _native("isoexec.ops.moe").set_buffer_allocator

    check_vllm_compat()
    source, raw = _source_config(vllm_config)
    model = source.build_meta(raw).eval()
    device = torch.device("cuda", torch.cuda.current_device())
    examples = text_inputs(model, device=device, max_tokens=int(vllm_config.scheduler_config.max_num_batched_tokens),
                           profile="engine")
    # Native worker initialization sets TF32 policy before our later kernel
    # installer. Resolve the complete IEEE policy before export reads cuDNN.
    pin_fp32_ieee()
    preparation, profiles = capture_profiles(source, raw, model, examples, training=False)
    captured = profiles[False]
    validate_native_config(vllm_config, preparation.metadata)
    set_buffer_allocator(alloc_sleepable)
    install_trainer_kernels()
    placement = native_placement(vllm_config)
    spans = tuple(get_pp_indices(preparation.metadata.layer_count, rank, placement.pp.size)
                  for rank in range(placement.pp.size))
    if any(start == stop for start, stop in spans):
        raise BindingError("vLLM's V1 runner requires at least one logical layer per PP stage")
    stage = partition(captured, spans).stages[placement.pp.rank]
    prepared = materialize_stage(stage, preparation, placement, device=device,
                                 checkpoint=((vllm_config.additional_config or {}).get("isoexec") or {}).get(
                                     "checkpoint_path", vllm_config.model_config.model))
    return RuntimeStage(prepared)


class _PreparedStageWeightUpdate:
    """Apply one complete stream of full tensors to this rank's prepared stage."""

    def __init__(self, prepared: PreparedStage) -> None:
        self.prepared = prepared
        self.full_specs = prepared.preparation.sharding.plan(prepared.placement)
        self.local_bindings: dict[str, Any] = {}
        for binding in prepared.bindings:
            if binding.canonical_name in self.local_bindings:
                # Keep one tensor binding to avoid repeated copying for shared parameters.
                continue
            elif binding.kind == "parameter" or binding.synced:
                self.local_bindings[binding.canonical_name] = binding
        self.required_local_names = set(prepared.specs)
        self.received_names: set[str] = set()

    def apply(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        received = list(weights)
        names = [name for name, _ in received]
        # vLLM doesn't guarantee weight-name uniqueness. NCCL may split repeated names
        # across load_weights() calls depending on how vLLM chunks the stream.
        duplicate_names = set(names) & self.received_names
        if len(names) != len(set(names)) or duplicate_names:
            raise Refusal("weight_sync.coverage: duplicate weight name")
        unknown = set(names) - set(self.full_specs)
        if unknown:
            raise Refusal(f"weight_sync.coverage: unknown weight names {sorted(unknown)[:4]}")

        parameters = dict(self.prepared.module.named_parameters(remove_duplicate=False))
        buffers = dict(self.prepared.module.named_buffers(remove_duplicate=False))
        for name, tensor in received:
            spec = self.full_specs[name]
            if tuple(tensor.shape) != spec.full_shape or tensor.dtype != torch_dtype(spec.dtype):
                raise Refusal(
                    f"weight_sync: {name}: received shape/dtype {tuple(tensor.shape)}/{tensor.dtype} "
                    f"!= declared {spec.full_shape}/{torch_dtype(spec.dtype)}"
                )
            if name not in self.local_bindings:
                continue

            binding = self.local_bindings[name]
            local_name = binding.local_name
            local = spec.slice(tensor).contiguous()
            dest = parameters.get(local_name) if binding.kind == "parameter" else buffers.get(local_name)
            if dest is None:
                raise Refusal(f"weight_sync.destination: {local_name!r} is missing")
            if tuple(dest.shape) != tuple(local.shape) or dest.dtype != local.dtype:
                raise Refusal(
                    f"weight_sync.destination: {local_name}: local shape/dtype "
                    f"{tuple(dest.shape)}/{dest.dtype} != "
                    f"{tuple(local.shape)}/{local.dtype}"
                )
            with torch.no_grad():
                dest.copy_(local)

        self.received_names.update(names)
        return set(names)

    def finish(self) -> dict[str, int]:
        missing = self.required_local_names - self.received_names
        if missing:
            raise Refusal(f"weight_sync.coverage: missing required weight names {sorted(missing)[:4]}")
        return {
            "received": len(self.received_names),
            "updated": len(self.received_names.intersection(self.local_bindings)),
        }


class V2VLLMWrapper(nn.Module):
    """Run each generated stage once and expose its original head to the sampler."""

    supports_pp = True
    supports_mrope = True
    model_api_version = 2
    ARCH = ARCH_DENSE

    def __init__(self, *, vllm_config: Any, prefix: str = "", runtime: Any = None,
                 resources: VLLMResources | None = None) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.runtime = _build_runtime(vllm_config) if runtime is None else runtime
        self.stage = self.runtime.module
        self.resources = VLLMResources(vllm_config) if resources is None else resources
        self.placement = self.runtime.prepared.placement
        self.is_first_stage = self.placement.pp.rank == 0
        self.is_last_stage = self.placement.pp.rank == self.placement.pp.size - 1
        self._materialized = self.runtime.prepared.receipt is not None
        self.load_report = self.runtime.prepared.receipt
        self._engagement_checked = False
        self._checked_without_logprobs = False
        self._weight_session: V2WeightUpdate | None = None
        self._weight_authority: UpdateAuthority | None = None
        self._weight_context: AbstractContextManager[LocalStoragePreparation] | None = None
        self._native_update_prepared = False
        self._prepared_stage_update: _PreparedStageWeightUpdate | None = None
        self._prepared_stage_update_failed = False
        try:
            if resources is None:
                has_gdn = any(provider.gdn_cache_projection is not None
                              for _ref, provider in contract_providers(self.runtime.plan.contract))
                self.resources.bind(self.runtime.prepared, prefix=prefix,
                                    conv_layout=_conv_layout() if has_gdn else "DS",
                                    min_pages=_min_pages() if has_gdn else False)
            self._check_boundary_schema()
            self.runtime.admit()
            if self.runtime.prepared.preparation.identity is not None:
                from isoexec.checks.topology import execution_topology
                from isoexec.model.v2.checks import attach_checks
                from isoexec.runtimes.vllm.engagement import install as install_engagement
                from isoexec.runtimes.vllm.scoring_temperature import install as install_temperature

                settings = (vllm_config.additional_config or {}).get("isoexec") or {}
                temperature = float(settings.get("score_temperature", 1.0))
                attach_checks(self, self.runtime, self.runtime.prepared.preparation, self.placement,
                              execution_topology("vllm", placement=self.placement, vllm_config=vllm_config),
                              score_temperature=temperature)
                install_temperature(self, temperature)
                install_engagement()
            self._native_pointer_layout = self._pointer_layout()
            self._native_pointer_owners = tuple(self.runtime.prepared.module.parameters()) + tuple(self.runtime.prepared.module.buffers())
            self._native_pointer_storages = tuple(value.untyped_storage() for value in self._native_pointer_owners)
        except BaseException:
            self.resources.close()
            raise

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: Any):
        return _mamba_state_shapes(metadata_for_config(vllm_config).contract,
                                   tp=int(vllm_config.parallel_config.tensor_parallel_size),
                                   conv_layout=_conv_layout(), min_pages=_min_pages())

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: Any):
        return _mamba_state_dtypes(metadata_for_config(vllm_config).contract)

    @property
    def logical_model(self):
        return self.stage

    def emitted_parameter_names(self) -> tuple[str, ...]:
        from isoexec.model.v2.emission import emitted_parameter_names

        return emitted_parameter_names(self.runtime.prepared)

    @property
    def engagement_source(self):
        return self.stage

    def _synchronization(self) -> StageSynchronization:
        """Native update RPCs require an identity-bound synchronization owner."""
        from isoexec.model.v2.sync_state import StageSynchronization

        binding = getattr(self.runtime.prepared, "synchronization", None)
        if not isinstance(binding, StageSynchronization):
            raise Refusal("weight_sync: V2 native host has no identity-bound synchronization controller")
        return binding

    @property
    def weight_sync_identity(self) -> str:
        return self._synchronization().identity

    def _require_resources_and_sync_ready(self) -> None:
        if self.resources.closed:
            raise BindingError("vLLM V2 native resources have been closed")
        binding = getattr(self.runtime.prepared, "synchronization", None)
        if binding is not None:
            # A controlled local audit may bypass the stage admission gate.
            # External native execution never inherits that permission.
            binding.require_ready()

    def require_execution_ready(self) -> None:
        """Gate the native runner before replay, as well as ordinary stage calls."""
        self._require_resources_and_sync_ready()
        self.runtime.require_full_admission()

    @contextmanager
    def admitted_execution(self) -> Iterator[None]:
        """Avoid repeating storage proof while retaining a fresh gate for every runner call."""
        self._require_resources_and_sync_ready()
        parallel = getattr(self.vllm_config, "parallel_config", None)
        reviewed_dispatch = False
        if parallel is not None:
            backend = parallel.distributed_executor_backend
            reviewed_dispatch = backend in ("uni", "mp")
            if backend == "ray":
                reviewed_dispatch = bool(_native("vllm.envs").VLLM_USE_RAY_V2_EXECUTOR_BACKEND)
        if parallel is None or parallel.use_ubatching or not reviewed_dispatch:
            # Concurrent or unreviewed dispatch could otherwise borrow one instance-local grant.
            self.runtime.require_full_admission()
            yield
        else:
            # For supported configs, build execution-scoped grant and enable admission fast paths.
            with self.runtime.admitted_execution():
                yield

    def _pointer_layout(self) -> tuple[tuple[Any, ...], ...]:
        module = self.runtime.prepared.module
        return tuple((kind, name, id(value), value.data_ptr(), tuple(value.shape), value.dtype,
                      value.device, tuple(value.stride()))
                     for kind, values in (("parameter", module.named_parameters(remove_duplicate=False)),
                                          ("buffer", module.named_buffers(remove_duplicate=False)))
                     for name, value in values)

    def _require_native_pointer_layout(self) -> None:
        if self._pointer_layout() != self._native_pointer_layout:
            raise Refusal("weight_sync.destination: this owner's tensor pointers or layouts changed; "
                          "retire its native CUDA graphs and rebuild before any weight copy")

    def start_weight_update(self) -> None:
        """Start an unquantized BF16 update from full tensors."""
        model = self.vllm_config.model_config
        if model.dtype != torch.bfloat16 or model.quantization is not None:
            raise Refusal("weight_sync: in-place loading requires an unquantized BF16 model")
        if self._prepared_stage_update is not None:
            raise Refusal("weight_sync.session: weight update is already active")

        self._prepared_stage_update_failed = False
        self._prepared_stage_update = _PreparedStageWeightUpdate(self.runtime.prepared)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Copy one chunk of full tensors into existing local storage."""
        update = self._require_weight_update()
        try:
            return update.apply(weights)
        except BaseException:
            self.fail_weight_update()
            raise

    def finish_weight_update(self) -> dict[str, int]:
        """Require every locally held weight and close this update round."""
        update = self._require_weight_update()
        try:
            result = update.finish()
        except BaseException:
            self.fail_weight_update()
            raise
        self._prepared_stage_update = None
        return result

    def fail_weight_update(self) -> None:
        """Discard this round; a new start may provide a complete replacement."""
        # TODO(jiangjiawei1103): Make SkyRL keep generation paused or asleep after any partial
        # start/receive/finish failure because tensors already copied here cannot be rolled back.
        self._prepared_stage_update = None
        self._prepared_stage_update_failed = True

    def _require_weight_update(self) -> _PreparedStageWeightUpdate:
        if self._prepared_stage_update_failed:
            raise Refusal("weight_sync.session: weight update failed; start a new update")
        update = self._prepared_stage_update
        if update is None:
            raise Refusal("weight_sync.session: weight update is not active")
        return update

    def _start_weight_update(self) -> None:
        """Quiescence is native-owned; revoke this owner before reading a header."""
        from isoexec.model.v2.sync_state import SyncPhase

        if self.resources.closed:
            raise BindingError("vLLM V2 native resources have been closed")
        binding = self._synchronization()
        if self._native_update_prepared:
            if binding.phase is not SyncPhase.UPDATING or self._weight_authority is not None:
                raise BindingError("V2 prepared native update no longer has an unused pending owner")
            self._native_update_prepared = False
            return  # The transport joins the pre-sleep owner exactly once.
        try:
            self._require_native_pointer_layout()
            if binding.phase is SyncPhase.READY:
                self.require_execution_ready()
            binding.begin_pending()
        except BaseException as exc:
            binding.fail(str(exc))
            raise
        self._weight_session = None
        self._weight_authority = None

    def _prepare_weight_update(self) -> None:
        """Gate native/direct execution before sleep discards any allocations."""
        if self._native_update_prepared:
            raise BindingError("V2 native update is already prepared")
        self._start_weight_update()
        self._native_update_prepared = True

    def _begin_weight_update(self, *, version: str, source_identity: object,
                             layout: str, destination: object) -> V2WeightUpdate:
        from isoexec.sync.v2_receiver import V2WeightUpdate

        if not isinstance(source_identity, str) or not source_identity:
            raise Refusal("weight_sync.identity: V2 update requires a canonical source_identity")
        binding = self._synchronization()
        authority = binding.begin_update(version, source_identity)
        self._require_native_pointer_layout()
        self._weight_authority = authority
        context = self.runtime.distributed_update(authority)
        try:
            context.__enter__()
            self._weight_context = context
            self._weight_session = V2WeightUpdate(self.runtime.prepared, version=version,
                                                 source_identity=source_identity, layout=layout,
                                                 destination=destination)
        except BaseException as exc:
            self._fail_weight_update(str(exc))
            raise
        return self._weight_session

    def _finish_weight_update(self, expected_digest: str) -> dict[str, Any]:
        if self._weight_session is None or self._weight_authority is None or self._weight_context is None:
            raise Refusal("weight_sync.session: V2 update has not started")
        try:
            receipt = self._weight_session.finish(expected_digest)
            context, self._weight_context = self._weight_context, None
            context.__exit__(None, None, None)
            self._require_native_pointer_layout()
            self._weight_session.check_applied_storage()
            receipt = self._weight_session.receipt()
            self._synchronization().mark_applied(self._weight_authority, receipt)
            return receipt
        except BaseException as exc:
            self._fail_weight_update(str(exc))
            raise

    def _verify_after_wake(self) -> dict[str, Any]:
        from isoexec import api

        binding = self._synchronization()
        if self._weight_session is None:
            # Initial complete checkpoint construction has no trainer receipt.
            self.require_execution_ready()
            return {"model_api_version": 2, "phase": "READY", "audited": False,
                    "reason": "initial checkpoint, no trainer weight update yet"}
        try:
            receipt = self._weight_session.verify_after_wake()
            self._require_native_pointer_layout()
            from isoexec.model.v2.sync_state import SyncPhase

            if binding.phase is SyncPhase.READY:
                self.require_execution_ready()
                return binding.verify_after_wake(receipt)
            verified = binding.verify_after_wake(receipt)

            def publish() -> None:
                api.record_weights(self, digest=verified["applied_sha256"], version=verified["weight_version"])

            completed = binding.complete(verified["weight_version"], publish=publish)
            self.require_execution_ready()
            return completed
        except BaseException as exc:
            self._fail_weight_update(str(exc))
            raise

    def _fail_weight_update(self, reason: str) -> None:
        """A failed partial update stays blocked; this does not restore old bytes."""
        self._native_update_prepared = False
        context, self._weight_context = self._weight_context, None
        try:
            if context is not None:
                error = Refusal(reason)
                context.__exit__(type(error), error, error.__traceback__)
        finally:
            self._synchronization().fail(reason)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Satisfy the native base protocol using an unambiguous held embedding."""
        from isoexec.nn import Embedding
        from isoexec.model.v2.input_policy import _normalize_token_ids

        if self.resources.closed:
            raise BindingError("vLLM V2 native resources have been closed")
        self.runtime.require_admission()
        embeddings = tuple(module for module in self.stage.modules() if isinstance(module, Embedding))
        if not self.is_first_stage or len(embeddings) != 1:
            raise BindingError("standalone native token embedding requires one held Embedding on the first V2 stage; "
                               "run the authored forward dataflow for other embedding compositions")
        ids = _normalize_token_ids({"input_ids": input_ids})["input_ids"]
        return embeddings[0](ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_input_ids(input_ids)

    def _check_boundary_schema(self) -> None:
        sources = self.runtime.prepared.module.meta.get("isoexec_metadata_sources", {})
        token_symbols = {symbol for symbol, source in sources.items()
                         if source.root == "input_ids" and not source.path and source.dimension == 0}

        def token_major(name: str, value: Any) -> None:
            dimension = value.shape[0] if isinstance(value, torch.Tensor) and value.ndim >= 1 else None
            if (not isinstance(value, torch.Tensor) or value.ndim < 1
                    or not isinstance(dimension, torch.SymInt)
                    or dimension.node.expr not in token_symbols):
                raise BindingError(f"V2 native value {name!r} must retain exactly the root input_ids token dimension; "
                                   "vLLM transports and selects one leading row per scheduled token")

        for boundary in self.runtime.activation_inputs:
            if (boundary.kind != "tensor" or boundary.shape is None or not boundary.shape
                    or boundary.dtype is None or any(not isinstance(size, int) for size in boundary.shape[1:])):
                raise BindingError(f"V2 PP input {boundary.name!r} cannot be allocated by vLLM; provide a token-major Tensor boundary with fixed trailing dimensions")
            node = next(node for node in self.runtime.prepared.module.graph.nodes if node.name == boundary.name)
            token_major(boundary.name, node.meta.get("val"))
        if self.is_last_stage:
            if len(self.runtime.module.head_inputs) != 1:
                raise BindingError("vLLM slices the final hidden Tensor before compute_logits; V2 requires one terminal LMHead Tensor input")
            node = next(node for node in self.runtime.head_program.graph.nodes if node.op == "placeholder")
            token_major(node.name, node.meta.get("val"))
        else:
            for boundary in self.runtime.activation_outputs:
                if boundary.kind != "tensor":
                    raise BindingError(f"V2 PP output {boundary.name!r} is not a Tensor; native IntermediateTensors cannot transport it")
                node = next(node for node in self.runtime.prepared.module.graph.nodes if node.name == boundary.name)
                token_major(boundary.name, node.meta.get("val"))

    def get_mrope_input_positions(self, input_tokens, mm_features=None, **kwargs):
        if mm_features:
            raise BindingError("vLLM V2 text input provider does not accept multimodal features")
        return torch.arange(len(input_tokens), dtype=torch.int64).unsqueeze(0).repeat(3, 1), 0

    def make_empty_intermediate_tensors(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        IntermediateTensors = _native("vllm.sequence").IntermediateTensors

        del dtype  # Each graph boundary declares its own dtype; the native carrier is not a cast policy.
        tensors = {}
        if not self.is_first_stage:
            tensors[TOKEN_IDS_KEY] = torch.zeros((batch_size,), dtype=torch.int64, device=device)
        for value in self.runtime.activation_inputs:
            assert value.shape is not None
            shape = tuple(batch_size if isinstance(size, str) else size for size in value.shape)
            tensors[value.name] = torch.zeros(shape, dtype=value.dtype, device=device)
        return IntermediateTensors(tensors)

    def forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        IntermediateTensors = _native("vllm.sequence").IntermediateTensors
        from isoexec.model.v2.text import text_roots
        from isoexec.runtimes.vllm.bindings import metadata_facts

        if inputs_embeds is not None:
            raise BindingError("vLLM V2's text input provider requires input_ids; authored embedding dataflow owns their projection")
        if positions is None:
            raise BindingError("vLLM V2 forward requires native token positions")
        if self.is_first_stage == (intermediate_tensors is not None):
            raise BindingError("vLLM V2 PP input must come from token IDs on the first stage and IntermediateTensors on subsequent stages")
        activations = None if intermediate_tensors is None else intermediate_tensors.tensors
        if activations is not None:
            activations = dict(activations)
            input_ids = activations.pop(TOKEN_IDS_KEY, None)
            if input_ids is None:
                raise BindingError("vLLM V2 PP payload is missing canonical root token IDs")
        if not isinstance(input_ids, torch.Tensor):
            raise BindingError("vLLM V2 text execution requires token IDs on every stage")
        tokens = positions.shape[-1]
        native_metadata = self.resources.metadata()
        query_start, max_query, max_seq, _actual = metadata_facts(native_metadata)
        if native_metadata is None:
            # vLLM's metadata-free profile/dummy path represents one T-token
            # pseudo-request (cu=[0,T], max_q=T). Its KV extent is also T;
            # live request metadata retains its native lengths/upper bounds.
            max_seq = tokens
        capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
        if query_start is not None and max_query is None:
            if capturing:
                raise BindingError("native metadata must supply max_query_len during CUDA capture")
            # Some native recurrent metadata omits host query lengths. Derive
            # the true packed maximum once here, rather than guessing per layer.
            if query_start.ndim != 1 or query_start.numel() < 2:
                raise BindingError("native query_start_loc must contain packed request boundaries")
            max_query = max(1, int(torch.diff(query_start).max().item()))
        if query_start is not None and max_seq is None:
            # The context contract permits a KV upper bound. A recurrent cache
            # need not expose total past lengths through its per-step metadata.
            max_seq = int(self.vllm_config.model_config.max_model_len)
        seq = _text_sequence_context(self.runtime.prepared.preparation.metadata, input_ids, positions,
                                     query_start_loc=query_start, max_query_len=max_query,
                                     max_seq_len=max_seq, num_tokens=tokens, check_mrope=not capturing)
        roots = text_roots(input_ids, seq)
        if self.is_last_stage:
            values = self.runtime.forward_body(roots, activations)
            if len(values) != 1 or not isinstance(values[0], torch.Tensor):
                raise BindingError("vLLM V2 final body must return its single terminal head Tensor input")
            return values[0]
        result = self.runtime.run(roots, activations)
        if not isinstance(result, tuple) or len(result) != len(self.runtime.activation_outputs):
            raise BindingError("vLLM V2 stage output does not match its PP boundary schema")
        payload = {value.name: tensor for value, tensor in zip(self.runtime.activation_outputs, result, strict=True)}
        payload[TOKEN_IDS_KEY] = roots["input_ids"]
        return IntermediateTensors(payload)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.resources.closed:
            raise BindingError("vLLM V2 native resources have been closed")
        if not self.is_last_stage:
            raise BindingError("compute_logits requires the V2 stage owning the terminal LMHead")
        return self.runtime.compute_logits(hidden_states)

    def close(self) -> None:
        if self._weight_context is not None:
            self._fail_weight_update("native owner closed during a weight update")
        self.runtime.invalidate()
        self.resources.close()


class V2VLLMHybridWrapper(V2VLLMWrapper):
    is_hybrid = True
    ARCH = ARCH_HYBRID

    @classmethod
    def get_mamba_state_copy_func(cls):
        calculator = _native("vllm.model_executor.layers.mamba.mamba_utils").MambaStateCopyFuncCalculator
        return calculator.gated_delta_net_state_copy_func()


__all__ = ["ARCH_DENSE", "ARCH_HYBRID", "V2VLLMWrapper", "V2VLLMHybridWrapper", "VLLMResources",
           "attach_engine_head", "metadata_for_config", "mamba_state_shapes", "mamba_state_dtypes", "native_placement",
           "register_v2", "register_v2_classes", "validate_native_config"]


def register_v2_classes() -> tuple[str, str]:
    """Register classes in drivers and fresh workers without importing CUDA kernels."""
    registry = _native("vllm.model_executor.models.registry").ModelRegistry
    registry.register_model(ARCH_DENSE, V2VLLMWrapper)
    registry.register_model(ARCH_HYBRID, V2VLLMHybridWrapper)
    configs = _native("vllm.model_executor.models.config")
    configs.MODELS_CONFIG_MAP.setdefault(ARCH_HYBRID, configs.HybridAttentionMambaModelConfig)
    return ARCH_DENSE, ARCH_HYBRID


def register_v2(
    source: ModelSource, raw_config: Mapping[str, Any], *, checkpoint: str,
    engine_kwargs: Mapping[str, Any] | None = None, placement: Placement | None = None,
    enable_prefix_caching: bool = False, enable_chunked_prefill: bool = False,
    cudagraph_mode: str | None = None, score_temperature: float = 1.0,
    checks: bool = True, engine_sp: bool | None = None,
) -> dict[str, Any]:
    """Return native engine kwargs carrying only JSON source/configuration data.

    RuntimeStage admission always validates local storage, OP slots, and layouts.
    ``checks`` is retained for the later peer compatibility/weight-version layer;
    it cannot disable that local execution admission.
    """
    import json
    import math
    import os
    from copy import deepcopy
    from isoexec.model.v2.source import ModelSource
    from isoexec.runtimes.vllm.registration import register_plugin
    from isoexec.runtimes.trainer_installs import apply_trainer_env

    if not isinstance(source, ModelSource):
        raise TypeError("vLLM V2 registration requires an explicit ModelSource")
    if not isinstance(raw_config, Mapping) or any(not isinstance(key, str) for key in raw_config):
        raise ValueError("vLLM V2 raw_config must be a JSON mapping with string keys")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("vLLM V2 checkpoint must name a local checkpoint or Hugging Face repository")
    if not math.isfinite(score_temperature) or score_temperature <= 0:
        raise ValueError("score_temperature must be finite and positive")
    for name, value in (("checks", checks), ("enable_prefix_caching", enable_prefix_caching),
                        ("enable_chunked_prefill", enable_chunked_prefill)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be a bool")
    raw = deepcopy(dict(raw_config))
    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("vLLM V2 raw_config must contain JSON-compatible source data") from exc
    kwargs = deepcopy(dict(engine_kwargs or {}))
    transfer_refusal = _weight_transfer_refusal(kwargs.get("weight_transfer_config"))
    if transfer_refusal is not None:
        raise ValueError(transfer_refusal)
    if kwargs.get("dtype", "auto") not in ("auto", "bfloat16", torch.bfloat16):
        raise ValueError("native V2 cache providers currently require dtype='bfloat16'")
    if kwargs.get("enable_prompt_embeds", False):
        raise ValueError("V2's text input provider requires token IDs; native prompt embeddings need a separate root provider")
    from pathlib import Path
    from isoexec.model.v2.weights import local_checkpoint_path

    path = Path(checkpoint).expanduser()
    if path.exists():
        path = local_checkpoint_path(path)
        checkpoint = str(path)
    config_path = str(path.parent) if path.is_file() else checkpoint
    selected_model = kwargs.get("model", checkpoint)
    selected_path = Path(selected_model).expanduser()
    selected_model = str(local_checkpoint_path(selected_path)) if selected_path.exists() else selected_model
    if selected_model not in (checkpoint, config_path):
        raise ValueError("engine_kwargs.model differs from the V2 checkpoint")
    kwargs["model"] = config_path
    if checkpoint != config_path and not kwargs.get("served_model_name"):
        # The HTTP client still names the selected weight artifact; native HF
        # config/tokenizer loading uses its metadata directory.
        kwargs["served_model_name"] = [checkpoint]
    additional = dict(kwargs.get("additional_config") or {})
    settings = dict(additional.get("isoexec") or {})
    settings["checkpoint_path"] = checkpoint
    if placement is not None:
        from isoexec.schema import Placement

        if not isinstance(placement, Placement) or placement.side != "engine":
            raise ValueError("vLLM V2 placement must be an engine Placement")
        for name, value in (("tensor_parallel_size", placement.tp.size),
                            ("pipeline_parallel_size", placement.pp.size),
                            ("data_parallel_size", placement.dp.size)):
            if name in kwargs and kwargs[name] != value:
                raise ValueError(f"engine_kwargs.{name} differs from the V2 placement")
            kwargs[name] = value
        settings["engine_ep"] = placement.ep.size
        settings["placement_policy"] = {"leaves": placement.leaves, "leaf_dtype": placement.leaf_dtype}
        if placement.etp.size != (placement.tp.size if placement.ep.size == 1 else 1):
            raise ValueError("native vLLM groups provide ETP=TP without EP and whole experts with ETP=1 under EP")
        if engine_sp is not None and engine_sp != placement.sp:
            raise ValueError("engine_sp differs from the V2 placement")
        engine_sp = placement.sp
    if engine_sp is None:
        engine_sp = settings.get("engine_sp", False)
    if type(engine_sp) is not bool:
        raise ValueError("engine_sp must be a bool")
    if engine_sp and int(kwargs.get("tensor_parallel_size", 1)) < 2:
        raise ValueError("engine SP requires tensor_parallel_size >= 2")
    settings.update(model_source=source.to_dict(), raw_model_config=raw,
                    score_temperature=float(score_temperature), checks=checks, engine_sp=engine_sp)
    additional["isoexec"] = settings
    kwargs["additional_config"] = additional
    kwargs["enable_expert_parallel"] = False
    mode = "FULL_DECODE_ONLY" if cudagraph_mode is None else cudagraph_mode
    if mode not in ("NONE", "FULL", "FULL_DECODE_ONLY"):
        raise ValueError("cudagraph_mode must be NONE, FULL, or FULL_DECODE_ONLY")
    expert_capture = _expert_capture_refusal(int(settings.get("engine_ep", 1)), mode)
    if expert_capture is not None:
        raise ValueError(expert_capture)
    max_tokens = int(kwargs.get("max_num_batched_tokens") or 4096)
    hybrid = preinstance_facts(source, raw, max_tokens=max_tokens).has_gdn
    overrides = dict(kwargs.get("hf_overrides") or {})
    overrides["architectures"] = [ARCH_HYBRID if hybrid else ARCH_DENSE]
    kwargs.update(hf_overrides=overrides, load_format="isoexec", attention_backend="CUSTOM",
                  logprobs_mode="raw_logprobs", enable_prefix_caching=enable_prefix_caching,
                  enable_chunked_prefill=enable_chunked_prefill, enforce_eager=mode == "NONE",
                  dtype="bfloat16", disable_cascade_attn=True)
    from isoexec.runtimes.vllm.registration import compilation_config_values

    compilation = compilation_config_values(kwargs.get("compilation_config"))
    passes = dict(compilation.get("pass_config") or {})
    if passes.get("enable_sp") and not engine_sp:
        raise ValueError("native SP padding needs the V2 engine_sp placement")
    passes.update(enable_sp=engine_sp, fuse_gemm_comms=False)
    if engine_sp:
        passes["sp_min_token_num"] = 1
    compilation.update(mode=0, cudagraph_mode=mode, pass_config=passes,
                       cudagraph_num_of_warmups=max(1, compilation.get("cudagraph_num_of_warmups", 0)))
    kwargs["compilation_config"] = compilation
    if hybrid:
        kwargs["mamba_ssm_cache_dtype"] = "float32"
        if enable_prefix_caching:
            kwargs["mamba_cache_mode"] = "align"
    # Native configuration consults these flags before it constructs workers.
    # The defaults initialize no CUDA state and preserve explicit deployment values.
    apply_trainer_env(None)
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    register_plugin()
    return kwargs
