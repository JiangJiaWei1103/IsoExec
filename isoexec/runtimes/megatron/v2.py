"""Megatron's stage-module ABI around an admitted authored V2 dataflow.

Native imports are lazy: graph and storage preparation need no Megatron install.
The native schedule still owns PP communication, backward and accumulation.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch import nn

from isoexec.model.v2.graph import PipelineError
from isoexec.model.v2.metadata import ModelMetadata
from isoexec.model.v2.partition import BoundaryValue, StagePlan
from isoexec.model.v2.text import text_roots
from isoexec.nn.head import LMHead
from isoexec.ops.attention.facts import GQAOpFacts, MLAOpFacts
from isoexec.ops.gdn.facts import GDNOpFacts
from isoexec.runtimes.megatron.checkpoint import HostTopology, param_attributes
from isoexec.runtimes.megatron.mesh import has_expert_tensors, validate_expert_mesh, validate_native_groups
from isoexec.runtimes.positions import positions_from_cu_seqlens
from isoexec.schema import SequenceContext, ShardError

if TYPE_CHECKING:
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.sync.parameter_sync import ParameterSync


def _native(module: str, name: str) -> Any:
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as exc:
        raise RuntimeError(f"Megatron V2 requires the installed native API {module}.{name}") from exc


def _native_expert_tensor_degree(metadata: ModelMetadata, topo: HostTopology) -> int:
    """Read native groups; the offline carrier uses explicitly supplied topology.

    ``expt_tp_size`` describes the internal expert shard plan. A dense model has
    no expert tensors, so its native carrier uses the separate native ETP field.
    """
    module = "megatron.core.parallel_state"
    if _native(module, "model_parallel_is_initialized")():
        degree = int(_native(module, "get_expert_tensor_parallel_world_size")())
    else:
        degree = topo.expt_tp_size if has_expert_tensors(metadata.inventory) else topo.etp_size
    validate_expert_mesh(metadata.inventory, tp=topo.tp_size, ep=topo.ep_size, etp=degree)
    return degree


def make_transformer_config(
    metadata: ModelMetadata, topo: HostTopology, *, carrier_dtype: torch.dtype = torch.bfloat16,
    head_path: str | None = None,
    deterministic_mode: bool = False,
) -> Any:
    """Construct the real native scheduler/DDP carrier from authored declarations.

    Native schedules, DDP and gradient finalization also consume the pinned
    transport, loss and feature controls checked by check_pins(). No native
    TransformerLayer is built. Attention/FFN fields satisfy the real constructor
    and describe component facts where those components exist; they do not
    replace authored component geometry. The pinned SDK CPU gate exercises the
    constructor, layer assignment and variable-shape schedule interface.
    """
    if carrier_dtype not in (torch.bfloat16, torch.float32):
        raise ShardError(f"Megatron V2 pipeline dtype must be BF16 or FP32, got {carrier_dtype}")
    if type(deterministic_mode) is not bool:
        raise ShardError("native deterministic_mode must be a bool")
    heads = [facts for path, facts in metadata.component_facts.items()
             if facts.get("kind") == "lm_head" and (head_path is None or path == head_path)]
    if len(heads) != 1:
        raise ShardError("Megatron V2 requires one declared terminal LMHead")
    hidden = int(heads[0]["hidden"])
    # Stateless authored models still need constructor-only attention fields.
    # The topology supplies a valid carrier granule; these never construct an OP.
    nheads, groups, channels = topo.tp_size, topo.tp_size, hidden
    for facts in metadata.contract.op_facts.values():
        if isinstance(facts, GQAOpFacts):
            nheads, groups, channels = facts.num_q_heads, facts.num_kv_heads, facts.head_dim
            break
        if isinstance(facts, GDNOpFacts):
            nheads, groups, channels = facts.num_value_heads, facts.num_key_heads, facts.value_head_dim
            break
        if isinstance(facts, MLAOpFacts):
            nheads = groups = facts.num_q_heads
            channels = facts.qk_rope_head_dim
            break
    # A carrier must not reject a component placement that replicates head units
    # below TP. Its attention constructor fields are not the execution geometry.
    if nheads % topo.tp_size:
        nheads = groups = topo.tp_size
    ffn = next((int(facts["intermediate"]) for facts in metadata.component_facts.values()
                if facts.get("kind") in ("mlp", "moe")), 4 * hidden)
    experts = next((facts for facts in metadata.component_facts.values()
                    if facts.get("kind") == "moe"), None)
    native_etp = _native_expert_tensor_degree(metadata, topo)
    cls = _native("megatron.core.transformer.transformer_config", "TransformerConfig")
    config = cls(
        num_layers=metadata.layer_count, hidden_size=hidden,
        num_attention_heads=nheads, num_query_groups=groups, kv_channels=channels,
        ffn_hidden_size=ffn,
        num_moe_experts=None if experts is None else int(experts["num_experts"]),
        moe_ffn_hidden_size=None if experts is None else int(experts["intermediate"]),
        moe_token_dispatcher_type="alltoall", normalization="RMSNorm",
        add_bias_linear=False, gated_linear_unit=True, bias_activation_fusion=False,
        tensor_model_parallel_size=topo.tp_size, pipeline_model_parallel_size=topo.pp_size,
        expert_model_parallel_size=topo.ep_size, expert_tensor_parallel_size=native_etp,
        context_parallel_size=topo.cp_size,
        deterministic_mode=deterministic_mode,
        virtual_pipeline_model_parallel_size=None, pipeline_model_parallel_layout=None,
        qk_layernorm=False, defer_embedding_wgrad_compute=False,
        distribute_saved_activations=False, sequence_parallel=False,
        variable_seq_lengths=True, moe_router_enable_expert_bias=False,
        gradient_accumulation_fusion=False, bf16=carrier_dtype == torch.bfloat16,
        params_dtype=carrier_dtype, pipeline_dtype=carrier_dtype,
        deallocate_pipeline_outputs=True, recompute_granularity=None,
        calculate_per_token_loss=False, hidden_dropout=0.0, attention_dropout=0.0,
        fp8=None, fp4=None, mtp_num_layers=None, overlap_moe_expert_parallel_comm=False,
        perform_initialization=False, use_cpu_initialization=False,
    )
    _native("isoexec.runtimes.megatron.host", "check_pins")(config, carrier_dtype=carrier_dtype)
    return config


def pipeline_assignments(config: Any, pp_size: int) -> tuple[tuple[int, int], ...]:
    """Use the native logical-layer assignment for every rank, before graph cutting."""
    if config.pipeline_model_parallel_size != pp_size:
        raise ShardError("Megatron carrier and placement disagree about PP size")
    if config.virtual_pipeline_model_parallel_size is not None or config.pipeline_model_parallel_layout is not None:
        raise ShardError("Megatron V2 supports native contiguous PP assignments without VPP or custom layouts")
    if config.num_layers % pp_size:
        raise ShardError(f"Native Megatron default PP assignment requires num_layers={config.num_layers} "
                         f"divisible by pp_size={pp_size}; this V2 adapter does not expose unequal first/last "
                         "stage counts or custom layouts. Choose a dividing PP degree (including PP=1).")
    count = _native("megatron.core.transformer.transformer_block", "get_num_layers_to_build")
    offset = _native("megatron.core.transformer.transformer_layer", "get_transformer_layer_offset")
    spans = tuple((int(offset(config, vp_stage=None, pp_rank=rank)),
                   int(count(config, vp_stage=None, pp_rank=rank))) for rank in range(pp_size))
    result = tuple((start, start + length) for start, length in spans)
    if any(start != (0 if rank == 0 else result[rank - 1][1]) for rank, (start, _) in enumerate(result)):
        raise ShardError(f"Native Megatron PP assignments are not a contiguous cover: {result}")
    if not result or result[-1][1] != config.num_layers:
        raise ShardError(f"Native Megatron PP assignments do not cover {config.num_layers} layers: {result}")
    return result


def _boundary_error(plan: StagePlan, values: tuple[BoundaryValue, ...], direction: str) -> PipelineError:
    return PipelineError(
        "PP_BOUNDARY_UNSUPPORTED", phase="megatron-admission", model="authored V2 model",
        location=f"stage {plan.index} {direction}",
        reason=("Megatron's decoder schedule transports one floating [tokens, batch=1, hidden] tensor; "
                "its feature envelope requires matching token dimensions, carrier dtype and static trailing dimensions. "
                f"This cut exposes {[(value.name, value.kind, value.shape, value.dtype) for value in values]}"),
        action="Choose a native layer assignment whose activation values fit the named feature-envelope constraints.",
        context={"stage": plan.index, "values": tuple(value.name for value in values)},
    )


def validate_pipeline_boundary(plan: StagePlan, *, pre_process: bool, post_process: bool,
                               dtype: torch.dtype, incoming: tuple[BoundaryValue, ...] | None = None,
                               outgoing: tuple[BoundaryValue, ...] | None = None) -> None:
    """Admit a feature envelope for same-token, same-dtype floating boundary values.

    The decoder schedule exchanges one 3-D wire tensor. Concatenating flattened
    feature dimensions preserves each value and its autograd path. Native shape
    exchange supplies the actual envelope width; config.hidden_size is not used
    to infer or unpack that width.
    """
    incoming = tuple(value for value in plan.inputs if value.source == "activation") if incoming is None else incoming
    outgoing = plan.outputs if outgoing is None else outgoing
    for direction, values, required in (("input", incoming, not pre_process),
                                        ("output", outgoing, not post_process)):
        if not required:
            if direction == "input" and values:
                raise _boundary_error(plan, values, direction)
            continue
        if not values:
            raise _boundary_error(plan, values, direction)
        tokens = values[0].shape[0] if values[0].shape else None
        for value in values:
            shape = value.shape
            if (value.kind != "tensor" or shape is None or not shape or value.dtype is None
                    or value.dtype != dtype or not value.dtype.is_floating_point or shape[0] != tokens
                    or value.device != values[0].device
                    or any(type(dim) is not int or dim < 1 for dim in shape[1:])):
                raise _boundary_error(plan, values, direction)


def _features(value: BoundaryValue) -> tuple[int, ...]:
    assert value.shape is not None
    return tuple(int(dim) for dim in value.shape[1:])


def pack_pipeline(values: tuple[torch.Tensor, ...], specs: tuple[BoundaryValue, ...],
                  tokens: int, dtype: torch.dtype) -> torch.Tensor:
    """Convert live values to Megatron's one-tensor PP wire representation."""
    if len(values) != len(specs):
        raise ShardError("Megatron V2 stage returned a different number of values than its PP schema")
    flattened: list[torch.Tensor] = []
    for value, spec in zip(values, specs, strict=True):
        if tuple(value.shape) != (tokens, *_features(spec)) or value.dtype != dtype:
            raise ShardError(f"Megatron V2 PP output {spec.name} shape/dtype differs from its boundary schema")
        flattened.append(value.reshape(tokens, math.prod(_features(spec))))
    wire = flattened[0] if len(flattened) == 1 else torch.cat(flattened, dim=1)
    return wire.unsqueeze(1)


def unpack_pipeline(wire: torch.Tensor, specs: tuple[BoundaryValue, ...],
                    tokens: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Recover named activations as graph-preserving views of the native wire."""
    widths = tuple(math.prod(_features(spec)) for spec in specs)
    if tuple(wire.shape) != (tokens, 1, sum(widths)) or wire.dtype != dtype:
        raise ShardError(f"Megatron V2 PP input must be [{tokens},1,{sum(widths)}] {dtype}, "
                         f"got {tuple(wire.shape)} {wire.dtype}")
    pieces = wire[:, 0, :].split(widths, dim=1)
    return {spec.name: piece.reshape(tokens, *_features(spec)) for spec, piece in zip(specs, pieces, strict=True)}


@dataclass(frozen=True)
class _NativeABI:
    model_type: object
    viewless: Callable[..., torch.Tensor]
    checkpoint: Callable[..., Any]


def _native_abi() -> _NativeABI:
    return _NativeABI(_native("megatron.core.enums", "ModelType").encoder_or_decoder,
                      _native("megatron.core.utils", "make_viewless_tensor"),
                      _native("megatron.core.tensor_parallel.random", "checkpoint"))


def _require_cross_stage_training(plan: StagePlan, *, runtime: RuntimeStage, training: bool,
                                  parameter_sync: ParameterSync | None = None,
                                  constructing: bool = False) -> None:
    if training and plan.cross_stage_parameters:
        if parameter_sync is not None:
            if parameter_sync.runtime is not runtime or runtime.plan is not plan:
                raise ShardError("Canonical PP gradient binding belongs to a different prepared stage")
            if not constructing:
                parameter_sync.require_ready()
            return
        details = "; ".join(f"{name}: parameter is consumed by PP stages {stages}"
                            for name, stages in plan.cross_stage_parameters)
        raise ShardError(f"{details}; Phase 5 training does not implement cross-stage gradient/replica "
                         "synchronization. Phase 6 synchronization is required")


class V2MegatronModel(nn.Module):
    """One authored stage speaking the native scheduler/DDP/optimizer ABI."""

    model_api_version = 2

    def __init__(self, config: Any, runtime: RuntimeStage, *, topo: HostTopology,
                 pg_collection: Any = None, recompute: bool = False, recompute_span: int = 1,
                 parameter_sync: ParameterSync | None = None,
                 native_installer: Callable[[V2MegatronModel], None] | None = None) -> None:
        super().__init__()
        _require_cross_stage_training(runtime.plan, runtime=runtime, training=runtime.module.training,
                                      parameter_sync=parameter_sync, constructing=True)
        self.training = runtime.module.training
        if recompute_span != 1:
            raise ShardError("V2 recompute checkpoints the complete authored stage; recompute_span must be 1")
        if runtime.prepared.placement.side != "trainer":
            raise ShardError("Megatron V2 needs a trainer placement")
        if (config.virtual_pipeline_model_parallel_size is not None
                or config.pipeline_model_parallel_layout is not None
                or not config.variable_seq_lengths or config.sequence_parallel):
            raise ShardError("Megatron V2 requires variable native PP shapes, no VPP/custom layout, "
                             "and IsoExec-owned SP seams")
        for name, degree in (("tensor_model_parallel_size", topo.tp_size),
                             ("pipeline_model_parallel_size", topo.pp_size),
                             ("expert_model_parallel_size", topo.ep_size),
                             ("context_parallel_size", topo.cp_size)):
            if getattr(config, name) != degree:
                raise ShardError(f"Megatron V2 carrier {name} differs from prepared topology degree {degree}")
        validate_expert_mesh(runtime.prepared.preparation.metadata.inventory, tp=topo.tp_size,
                             ep=topo.ep_size, etp=int(config.expert_tensor_parallel_size))
        # Expert DP rank is supplied by the native host and is not a Placement axis.
        actual = HostTopology.from_placement(runtime.prepared.placement, expt_dp_rank=topo.expt_dp_rank)
        if actual != topo:
            raise ShardError("Megatron V2 topology differs from the prepared placement")
        validate_native_groups(runtime.prepared.preparation.metadata.inventory,
                               runtime.prepared.placement, pg_collection)
        self.config, self.topo, self.pg_collection = config, topo, pg_collection
        # Authored root values are used on every stage, including metadata shape
        # recipes and token-conditioned components. The framework packs them all.
        self.config.requires_packed_root_inputs = True
        self.pre_process = topo.pp_rank == 0
        self.post_process = topo.pp_rank == topo.pp_size - 1
        self.vp_stage = None
        self.hidden_size = int(config.hidden_size)
        self.recompute = bool(recompute)
        self.input_tensor: torch.Tensor | None = None
        self.last_aux: dict[str, torch.Tensor] = {}
        self.aux_loss_injector: Callable[[torch.Tensor, dict[str, torch.Tensor], Any], torch.Tensor] | None = None
        self.mtp_embed_replica = None
        self.share_embeddings_and_output_weights = False
        validate_pipeline_boundary(runtime.plan, pre_process=self.pre_process, post_process=self.post_process,
                                   dtype=config.pipeline_dtype, incoming=runtime.activation_inputs,
                                   outgoing=runtime.activation_outputs)
        for direction, values, layouts in (("input", runtime.activation_inputs, runtime.activation_input_sequence_sharded),
                                           ("output", runtime.activation_outputs, runtime.activation_output_sequence_sharded)):
            if len(layouts) != len(values) or (layouts and any(layout != layouts[0] for layout in layouts)):
                raise _boundary_error(runtime.plan, values, direction)
        self._abi = _native_abi()
        self.model_type = self._abi.model_type
        self._runtime = runtime
        self._parameter_sync = parameter_sync
        self._native_installer = native_installer
        self._parked_native_gradients: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        self._native_training_resident = True
        # Exactly one registered child owns the authored local storage.
        self.stage = runtime.module
        # Existing native replicated-gradient finalization reads the logical
        # owner's placement; retain the same resolved object at that boundary.
        object.__setattr__(self.stage, "placement", runtime.prepared.placement)
        self.table = {}
        self.param_attributes: dict[str, dict[str, object]] = {}
        self._tp_gradient_parameters = runtime.training_tp_gradient_parameters
        by_name = {binding.local_name: binding for binding in runtime.prepared.bindings}
        for name, parameter in self.stage.named_parameters():
            binding = by_name[name]
            logical = runtime.prepared.preparation.metadata.inventory[binding.canonical_name]
            owner = name.rpartition(".")[0]
            facts = runtime.prepared.preparation.metadata.component_facts.get(owner, {})
            attrs = param_attributes(logical, topo, is_embedding_or_output=facts.get("kind") in ("embed", "lm_head"))
            spec = runtime.prepared.specs[binding.canonical_name]
            if logical.shard.kind == "expert" and topo.expt_tp_size > 1:
                attrs["tensor_model_parallel"] = spec.dim is not None
                attrs["partition_dim"] = -1 if spec.dim is None else spec.dim
                attrs["partition_stride"] = spec.stride
            # Resolved adjoints own SUM. A detached component's declaration
            # cannot override a complete-only authored use of its parameter.
            attrs["reduce_grad_over_tp"] = name in self._tp_gradient_parameters
            for attr, value in attrs.items():
                setattr(parameter, attr, value)
            self.table[f"stage.{name}"] = logical
            self.param_attributes[f"stage.{name}"] = attrs
        self._head: LMHead | None = None
        if self.post_process:
            heads = [module for module in self.stage.modules() if isinstance(module, LMHead)]
            if len(heads) != 1:
                raise ShardError("Megatron V2 final stage must own the original terminal LMHead exactly once")
            # Avoid registering the same head a second time.
            object.__setattr__(self, "_head", heads[0])

    @property
    def unified(self) -> nn.Module:
        return self.stage

    @property
    def logical_model(self) -> nn.Module:
        return self.stage

    def emitted_parameter_names(self) -> tuple[str, ...]:
        from isoexec.model.v2.emission import emitted_parameter_names

        return emitted_parameter_names(self.runtime.prepared)

    @property
    def runtime(self) -> RuntimeStage:
        return self._runtime

    @property
    def parameter_sync(self) -> ParameterSync | None:
        return self._parameter_sync

    @property
    def canonical_weight_transfer(self) -> Any:
        from isoexec.sync.v2 import CanonicalTransfer

        transfer = getattr(self, "_canonical_weight_transfer", None)
        if transfer is None:
            transfer = CanonicalTransfer(prepared=self.runtime.prepared,
                                         load_handler=None,
                                         ready_handler=self.require_weight_ready)
            self._canonical_weight_transfer = transfer
        return transfer

    def require_execution_ready(self) -> None:
        self.require_training_resources()
        self.runtime.require_execution_ready()

    def require_training_resources(self) -> None:
        training = self.training or self.stage.training
        if training and self.runtime.training_tp_gradient_parameters != self._tp_gradient_parameters:
            raise ShardError("V2 training TP gradient policy changed after native finalizer construction")
        if training and not self._native_training_resident:
            raise ShardError("V2 native training gradients/optimizer are offloaded; restore them before execution")
        if self._parameter_sync is not None:
            if training:
                self._parameter_sync.require_ready()
            else:
                self._parameter_sync.require_installed()

    def train(self, mode: bool = True):
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and mode and runtime.training_tp_gradient_parameters != self._tp_gradient_parameters:
            raise ShardError("V2 training TP gradient policy changed after native finalizer construction")
        if runtime is not None and len(runtime._profiles) > 1:
            runtime.prepare_mode(mode)
        result = super().train(mode)
        if runtime is not None and len(runtime._profiles) > 1:
            runtime.activate_mode(mode)
        return result

    def require_weight_ready(self) -> None:
        if self._parameter_sync is not None:
            self._parameter_sync.require_installed()
        self.runtime.require_source_ready()

    def set_is_first_microbatch(self) -> None:
        """No native TE quantization cache exists under this carrier's FP8/FP4 pins."""
        if (self.config.fp8 is not None or self.config.fp4 is not None
                or getattr(self.config, "use_kitchen", False) or getattr(self.config, "quant_recipe", None) is not None):
            raise ShardError("Megatron V2 does not implement native TE quantization cache updates")

    def set_input_tensor(self, input_tensor: Any) -> None:
        values = input_tensor if isinstance(input_tensor, (list, tuple)) else [input_tensor]
        if len(values) != 1 or (values[0] is not None and not isinstance(values[0], torch.Tensor)):
            raise ShardError("Megatron V2 set_input_tensor expects one Tensor (None on the first stage)")
        self.input_tensor = values[0]

    def shared_embedding_or_output_weight(self) -> None:
        # Cross-PP canonical replica/gradient ownership is installed in Phase 6.
        return None

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple[Any, ...] = (),
                          metadata: Any = None) -> dict[str, Any]:
        raise ShardError("V2 native distributed checkpoint export/restore is not implemented; "
                         "disable framework checkpoint saving and use canonical weight synchronization")

    def compute_logprobs(self, logits_fp32: torch.Tensor, targets: torch.Tensor,
                         temperature: float = 1.0) -> torch.Tensor:
        self._runtime.require_admission()
        if self._head is None:
            raise ShardError("Megatron V2 logprobs require the final stage's original LMHead")
        return self._head.log_probs(logits_fp32, targets, temperature)

    def compute_full_logprobs_for_check(self, logits_fp32: torch.Tensor,
                                       temperature: float | torch.Tensor = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        self._runtime.require_admission()
        if not self.post_process:
            raise ShardError("Megatron V2 full logprobs are a final-stage operation")
        from isoexec.runtimes.trainer_installs import compute_full_logprobs_for_check

        return compute_full_logprobs_for_check(logits_fp32, temperature)

    def compute_full_logprobs_for_check_shard(self, logits_fp32: torch.Tensor,
                                             temperature: float | torch.Tensor = 1.0
                                             ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        self._runtime.require_admission()
        if not self.post_process:
            raise ShardError("Megatron V2 full logprobs are a final-stage operation")
        tp = self._runtime.prepared.placement.tp
        width = int(logits_fp32.shape[-1])
        if tp.size == 1:
            rows, scalar = self.compute_full_logprobs_for_check(logits_fp32, temperature)
            return rows, scalar, (0, width)
        from isoexec.runtimes.trainer_installs import compute_full_logprobs_for_check_shard

        if self._head is None:
            raise ShardError("Megatron V2 full logprobs require the original LMHead")
        start = tp.rank * (self._head.padded_vocab // tp.size)
        stop = start + width
        rows, scalar = compute_full_logprobs_for_check_shard(
            logits_fp32, temperature, vocab_start_index=start, vocab_end_index=stop, group=tp.group,
        )
        return rows, scalar, (start, stop)

    def _sequence_context(self, input_ids: torch.Tensor, packed_seq_params: Any) -> tuple[SequenceContext, int]:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ShardError(f"Megatron V2 expects packed [1,T] token IDs, got {tuple(input_ids.shape)}")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ShardError(f"Megatron V2 token IDs must be int32/int64, got {input_ids.dtype}")
        ids = input_ids[0].to(dtype=torch.int64)
        if getattr(packed_seq_params, "qkv_format", None) != "thd":
            raise ShardError("Megatron V2 requires PackedSeqParams(qkv_format='thd')")
        cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
        if cu is None:
            cu = getattr(packed_seq_params, "cu_seqlens_q", None)
        if not isinstance(cu, torch.Tensor) or cu.ndim != 1 or cu.numel() < 2:
            raise ShardError("Megatron V2 packed inputs need one-dimensional cu_seqlens_q(_padded)")
        # Keep the device and host boundary tensors distinct even on CPU, as in
        # the shared trainer capture profile's alias contract.
        cu_cpu = cu.detach().to(device="cpu", dtype=torch.int32, copy=True)
        boundaries = [int(value) for value in cu_cpu.tolist()]
        lengths = [stop - start for start, stop in zip(boundaries, boundaries[1:])]
        if boundaries[0] != 0 or any(length < 1 for length in lengths):
            raise ShardError("Megatron V2 packed sequence boundaries must start at zero and increase")
        cu = cu.to(device=ids.device, dtype=torch.int32)
        cp = self._runtime.prepared.placement.cp
        if cp.size > 1:
            from isoexec.ops.collectives.cp_gather import build_layout, register_layout

            layout = build_layout(boundaries, cp.size, cp.rank, ids.device)
            register_layout(cu, layout)
            positions, tokens = layout.positions, layout.local
        else:
            positions, tokens = positions_from_cu_seqlens(cu), boundaries[-1]
        facts = self._runtime.prepared.preparation.metadata.component_facts
        if any(values.get("mrope_section") is not None for values in facts.values()):
            # Text tokens use the same coordinate on each declared MRoPE axis.
            positions = positions.repeat(3, 1)
        if ids.numel() != tokens:
            raise ShardError(f"Megatron V2 packed boundaries describe {tokens} local tokens, got {ids.numel()}")
        return SequenceContext(positions, cu, max(lengths), max(lengths), input_ids=ids, cu_seqlens_cpu=cu_cpu), tokens

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None, decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None, inference_context: Any = None,
        packed_seq_params: Any = None, extra_block_kwargs: dict[str, Any] | None = None,
        runtime_gather_output: bool | None = None, *, inference_params: Any = None,
        loss_mask: torch.Tensor | None = None, fp32_output: bool | None = None,
    ) -> torch.Tensor:
        self.require_training_resources()
        _require_cross_stage_training(self._runtime.plan, runtime=self._runtime,
                                      training=self.training or self.stage.training,
                                      parameter_sync=self._parameter_sync)
        if self._parameter_sync is not None:
            if self.training or self.stage.training:
                self._parameter_sync.require_ready()
            else:
                self._parameter_sync.require_installed()
        if labels is not None or loss_mask is not None:
            raise ShardError("Megatron V2 loss composition belongs to the trainer's native loss callback")
        if inference_context is not None or inference_params is not None:
            raise ShardError("Megatron V2 is a trainer adapter; engine inference has its own adapter")
        if attention_mask is not None or decoder_input is not None or extra_block_kwargs:
            raise ShardError("Megatron V2 accepts packed THD root inputs without decoder_input or extra model kwargs")
        del position_ids, runtime_gather_output
        seq, tokens = self._sequence_context(input_ids, packed_seq_params)
        assert seq.input_ids is not None
        ids = seq.input_ids
        placement = self._runtime.prepared.placement
        if placement.sp and tokens % placement.tp.size:
            raise ShardError(f"Megatron V2 SP requires local packed tokens {tokens} divisible by TP={placement.tp.size}")
        activations: dict[str, torch.Tensor] = {}
        if self.pre_process:
            if self.input_tensor is not None:
                raise ShardError("Megatron V2 first stage cannot replace the author's root embedding with PP input")
        else:
            value = self.input_tensor
            if value is None:
                raise ShardError("Megatron V2 set_input_tensor was not called before the non-first stage")
            stream = (tokens // placement.tp.size if self._runtime.activation_input_sequence_sharded[0] else tokens)
            activations = unpack_pipeline(value, self._runtime.activation_inputs, stream, self.config.pipeline_dtype)

        def run(*values: torch.Tensor) -> Any:
            rebound = dict(zip(activations, values, strict=True))
            # Components may populate per-forward rotary caches on their local
            # context. Recompute starts from the same pristine input metadata.
            result, aux = self._runtime.run(text_roots(ids, seq), rebound, return_aux=True)
            if not self._runtime.plan.aux_outputs:
                return result
            primary = result if isinstance(result, tuple) else (result,)
            return (*primary, *(aux[name] for name, _ in self._runtime.plan.aux_outputs))

        self.last_aux = {}
        if self.recompute and torch.is_grad_enabled():
            values = tuple(activations.values())
            if not any(value.requires_grad for value in values):
                # Reentrant checkpoint needs a grad-bearing input even when the
                # first stage starts from integer IDs. This scalar is not model
                # data; it only activates the checkpoint backward protocol.
                anchor = torch.empty((), dtype=self.config.pipeline_dtype, device=input_ids.device, requires_grad=True)

                def anchored(_anchor: torch.Tensor, *values: torch.Tensor) -> Any:
                    return run(*values)

                result = self._abi.checkpoint(anchored, False, anchor, *values)
            else:
                result = self._abi.checkpoint(run, False, *values)
        else:
            result = run(*activations.values())
        if self._runtime.plan.aux_outputs:
            count = len(self._runtime.plan.aux_outputs)
            self.last_aux = dict(zip((name for name, _ in self._runtime.plan.aux_outputs), result[-count:], strict=True))
            result = result[:-count]
            if self.post_process:
                result = result[0]
        if not self.post_process:
            if not isinstance(result, tuple) or any(not isinstance(value, torch.Tensor) for value in result):
                raise ShardError("Megatron V2 stage returned values outside its admitted floating PP envelope")
            stream = (tokens // placement.tp.size if self._runtime.activation_output_sequence_sharded[0] else tokens)
            output = pack_pipeline(result, self._runtime.activation_outputs, stream, self.config.pipeline_dtype)
        else:
            if not isinstance(result, torch.Tensor) or result.ndim != 2 or result.shape[0] != tokens:
                raise ShardError("Megatron V2 terminal LMHead must return [local tokens, local vocabulary] logits")
            output = (result if fp32_output is False else result.float()).unsqueeze(0)
        # Attach outside the checkpointed region: recompute rebuilds the score
        # outputs, while the native aux autograd edge is installed exactly once.
        if self.aux_loss_injector is not None and torch.is_grad_enabled():
            auxiliary, self.last_aux = self.last_aux, {}
            output = self.aux_loss_injector(output, auxiliary, packed_seq_params)
        return self._abi.viewless(output, requires_grad=True, keep_graph=True)


def build_host(runtime: RuntimeStage, config: Any, *, topo: HostTopology, pg_collection: Any = None,
               recompute: bool = False, recompute_span: int = 1,
               parameter_sync: ParameterSync | None = None,
               native_installer: Callable[[V2MegatronModel], None] | None = None) -> V2MegatronModel:
    """Admit the generated local graph, then expose it to native scheduling."""
    model = V2MegatronModel(config, runtime, topo=topo, pg_collection=pg_collection,
                           recompute=recompute, recompute_span=recompute_span, parameter_sync=parameter_sync,
                           native_installer=native_installer)
    if native_installer is None and (parameter_sync is None or parameter_sync.ready):
        runtime.admit()
    return model


def prepare_parameter_sync(runtime: RuntimeStage, pg_collection: Any = None) -> ParameterSync:
    from .shared_parameter_sync import ParameterSync

    return ParameterSync.prepare(runtime, pg_collection)


def install_parameter_sync(model: V2MegatronModel, ddp: Any, optimizer: Any) -> None:
    from .shared_parameter_sync import install_parameter_sync as install_native

    binding = model.parameter_sync
    if binding is None:
        return
    install_native(binding, model, ddp, optimizer)


def wrap_ddp_and_optimizer(model: V2MegatronModel, *, ddp_config: Any = None, optimizer_config: Any = None,
                           pg_collection: Any = None, use_gloo_process_groups: bool = False) -> tuple[Any, Any]:
    """Transfer storage ownership at a quiescent boundary, then admit native buffers.

    Native DDP needs dense non-view parameters and may replace their storage.
    Packing relinquishes its aliases before that transition. The existing native
    wrapper still owns DDP, optimizer construction and gradient finalization.
    """
    wrap = _native("isoexec.runtimes.megatron.host", "wrap_ddp_and_optimizer")
    from isoexec.storage import release_packing_to_storage_owner

    sync = model.runtime.prepared.synchronization
    transition = sync.local_update() if sync is not None else model.runtime.storage_update()
    with transition as preparation:
        release_packing_to_storage_owner(model.logical_model)
        if model.parameter_sync is not None:
            model.parameter_sync.mark_optimizer_replicas()
        # Native DDP allocates its parameter and gradient buffers before copying
        # each original parameter into the new parameter buffer. CPU optimizer
        # offload must not require three complete model images on the GPU during
        # this initialization. Keep Parameter identities/metadata, and let DDP
        # copy the CPU values into its CUDA buffers at this quiescent boundary.
        staged_parameters = []
        if (getattr(optimizer_config, "optimizer_cpu_offload", False)
                and getattr(ddp_config, "use_distributed_optimizer", True)):
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.device.type == "cuda":
                    staged_parameters.append((parameter, parameter.device))
                    parameter.data = parameter.detach().to(device="cpu", copy=True)
            if staged_parameters:
                torch.cuda.empty_cache()
        result = wrap(model, ddp_config=ddp_config, optimizer_config=optimizer_config,
                      pg_collection=pg_collection, use_gloo_process_groups=use_gloo_process_groups)
        if any(parameter.device != device for parameter, device in staged_parameters):
            raise ShardError("Native DDP did not restore every staged parameter to its original CUDA device")
        # The shared native factory already attached/admitted synchronization
        # and installed its single finalizer before execution can be admitted.
        from isoexec.model.v2.prepare import LocalStoragePreparation
        from isoexec.model.v2.sync_state import UpdateAuthority
        from .optimizer_copy import native_execution_groups
        from .optimizer_sync import _prepare_commits

        if sync is None:
            assert isinstance(preparation, LocalStoragePreparation)
            prepare = preparation.prepare
        else:
            assert isinstance(preparation, UpdateAuthority)
            prepare = lambda: sync.prepare_local_commit(preparation)
        _prepare_commits((prepare,), (model,), native_execution_groups((result[0],)))
    if model._native_installer is not None:
        installer = model._native_installer
        installer(model)
        model._native_installer = None
    return result


__all__ = ["V2MegatronModel", "make_transformer_config", "pipeline_assignments", "validate_pipeline_boundary",
           "pack_pipeline", "unpack_pipeline", "build_host", "wrap_ddp_and_optimizer",
           "prepare_parameter_sync", "install_parameter_sync"]
