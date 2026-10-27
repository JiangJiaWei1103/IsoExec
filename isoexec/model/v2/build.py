"""Public V2 construction before framework-specific scheduling takes ownership."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import inspect
from typing import Any

import torch
from torch import nn

from isoexec.ops.table import OpTable
from isoexec.schema import Placement, SequenceContext

from .input_policy import _normalize_token_ids
from .partition import partition
from .prepare import materialize_stage
from .runtime import RuntimeStage
from .source import ModelSource
from .profiles import capture_profiles
from .text import CaptureInputs, text_inputs, text_roots


class EagerV2Model(nn.Module):
    """Expose the complete graph inputs over one admitted program."""

    model_api_version = 2

    def __init__(self, runtime: RuntimeStage, signature: inspect.Signature) -> None:
        super().__init__()
        self.runtime = runtime
        self.stage = runtime.module
        self.training = self.stage.training
        self.signature = signature

    @property
    def logical_model(self) -> nn.Module:
        return self.stage

    def emitted_parameter_names(self) -> tuple[str, ...]:
        from .emission import emitted_parameter_names

        return emitted_parameter_names(self.runtime.prepared)

    def require_execution_ready(self) -> None:
        self.runtime.require_execution_ready()

    def train(self, mode: bool = True):
        runtime = getattr(self, "runtime", None)
        if runtime is not None and len(runtime._profiles) > 1:
            runtime.prepare_mode(mode)
        result = super().train(mode)
        if runtime is not None and len(runtime._profiles) > 1:
            runtime.activate_mode(mode)
        return result

    @property
    def canonical_weight_transfer(self):
        from isoexec.sync.v2 import CanonicalTransfer

        return CanonicalTransfer(self.runtime.prepared, load_handler=self.load_weights,
                                 ready_handler=self.require_execution_ready)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], *, strict: bool = True,
                     layout: str = "local") -> int:
        from .weights import _destinations

        if not strict or layout not in ("local", "full"):
            raise ValueError("V2 eager reload requires a complete strict local/full canonical stream")
        prepared = self.runtime.prepared
        sync = prepared.synchronization
        if sync is None:
            raise ValueError("V2 eager reload requires installed storage synchronization")
        live = _destinations(prepared.module, prepared.specs, prepared.bindings)
        seen: set[str] = set()
        with sync.local_update(), torch.no_grad():
            for name, tensor in weights:
                if name in seen or name not in live:
                    raise ValueError(f"V2 eager reload received duplicate/unknown canonical tensor {name}")
                expected = prepared.specs[name]
                shape = expected.local_shape if layout == "local" else expected.full_shape
                if tuple(tensor.shape) != shape or tensor.dtype != live[name].dtype:
                    raise ValueError(f"{name}: V2 eager reload shape/dtype differs from its canonical specification")
                value = tensor if layout == "local" else expected.slice(tensor)
                live[name].copy_(value)
                seen.add(name)
            if seen != set(live):
                raise ValueError(f"V2 eager reload is incomplete: {sorted(set(live) - seen)}")
        return len(seen)

    @property
    def last_aux(self) -> dict[str, torch.Tensor]:
        return self.runtime.last_aux

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        roots = _normalize_token_ids(bound.arguments)
        if "input_ids" in roots and isinstance(roots.get("seq"), SequenceContext) and type(roots["seq"].max_kv) is int:
            roots.update(text_roots(roots["input_ids"], roots["seq"]))
        return self.runtime.run(roots)


@torch.inference_mode(False)
def build_source(
    source: ModelSource,
    *,
    raw_config: Mapping[str, object],
    checkpoint: str,
    host: str,
    placement: Placement,
    device: torch.device,
    carrier_dtype: torch.dtype,
    examples: CaptureInputs | None = None,
    score_temperature: float = 1.0,
    **options: Any,
) -> nn.Module:
    """Construct author dataflow, native assignments and local stage storage."""
    allowed = {"op_table", "training", "max_tokens", "topo", "pg_collection", "recompute",
               "recompute_span", "micro_batch_size", "pre_process", "post_process", "vp_stage",
               "checks", "precision_variant", "scoring", "freeze_mtp", "deterministic_mode"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"V2 {host} construction does not accept options {sorted(unknown)}")
    if host not in ("eager", "megatron") or placement.side != "trainer":
        raise ValueError("V2 build constructs eager or Megatron trainer stages; vLLM uses register()")
    if not checkpoint:
        raise ValueError("V2 construction requires an HF/local safetensors checkpoint")
    if options.get("freeze_mtp", True) is not True:
        raise ValueError("The V2 text adapter requires an authored MTP-off profile")
    from isoexec.models.precision import DEFAULT_VARIANT

    if options.get("precision_variant", DEFAULT_VARIANT) not in ("", DEFAULT_VARIANT):
        raise ValueError("V2 components currently expose the default bound precision; another variant needs its own OP contract")
    if options.get("scoring", "contracted") != "contracted":
        raise ValueError("V2 native adapters currently expose contracted scoring")
    training = options.get("training", True)
    if type(training) is not bool:
        raise ValueError("V2 training must be a bool")
    model = source.build_meta(raw_config).train(training)
    inputs = examples or text_inputs(model, device=device, max_tokens=int(options.get("max_tokens", 4096)),
                                     profile="trainer")
    preparation, profiles = capture_profiles(source, raw_config, model, inputs, training=training)
    captured = profiles[training]
    signature = captured.program.meta["isoexec_input_signature"]
    assert isinstance(signature, inspect.Signature)
    table = options.get("op_table")
    if table is not None and not isinstance(table, OpTable):
        raise TypeError("V2 op_table must be an OpTable")
    if table is None:
        from isoexec.runtimes.trainer_installs import install_trainer_kernels

        install_trainer_kernels(deterministic_attention_backward=options.get("deterministic_mode", False))
    topology = None
    config = None
    if host == "megatron":
        from isoexec.runtimes.megatron.checkpoint import HostTopology
        from isoexec.runtimes.megatron.v2 import make_transformer_config, pipeline_assignments

        topology = options.get("topo") or HostTopology.from_placement(placement)
        if not isinstance(topology, HostTopology):
            raise TypeError("V2 Megatron topo must be HostTopology")
        head_path = next(str(node.target) for node in captured.program.graph.nodes if node.name == captured.head)
        config = make_transformer_config(preparation.metadata, topology, carrier_dtype=carrier_dtype,
                                         head_path=head_path, deterministic_mode=options.get("deterministic_mode", False))
        config.micro_batch_size = int(options.get("micro_batch_size", 1))
        assignments = pipeline_assignments(config, placement.pp.size)
    else:
        if placement.pp.size != 1:
            raise ValueError("V2 eager construction has one local stage; use the Megatron PP scheduler")
        assignments = ((0, preparation.metadata.layer_count),)
    stage = partition(captured, assignments)[placement.pp.rank]
    prepared = materialize_stage(stage, preparation, placement, device=device, checkpoint=checkpoint,
                                 op_table=table)
    runtime = RuntimeStage(prepared)
    other_mode = not training
    other = partition(profiles[other_mode], assignments)[placement.pp.rank]
    runtime.add_profile(other, training=other_mode)
    if bool(options.get("checks", True)):
        # Component bindings are checked locally here. Complete peer coverage,
        # precision/source digests and weight-version acknowledgement are added
        # by the separate synchronization integration.
        from isoexec.checks.execution import check_inputs, records_from_tree
        from isoexec.core.registry_build import build_registry

        check_inputs(records_from_tree(runtime.module), build_registry())
    if host == "eager":
        result = EagerV2Model(runtime, signature)
        runtime.admit()
        if bool(options.get("checks", True)):
            from .checks import attach_checks

            attach_checks(result, runtime, preparation, placement, score_temperature=score_temperature)
        else:
            from .sync_state import StageSynchronization

            assert preparation.identity is not None
            runtime.install_synchronization(StageSynchronization(runtime, preparation.identity))
        return result
    from isoexec.runtimes.megatron.v2 import V2MegatronModel, build_host, prepare_parameter_sync

    assert topology is not None
    for name, expected in (("pre_process", placement.pp.rank == 0),
                           ("post_process", placement.pp.rank == placement.pp.size - 1)):
        if options.get(name) is not None and options[name] is not expected:
            raise ValueError(f"V2 {name} must agree with the native pipeline rank")
    if options.get("vp_stage") is not None:
        raise ValueError("V2 virtual pipeline chunks require a native chunk-assignment map")
    groups = options.get("pg_collection", placement.host_groups)
    parameter_sync = (prepare_parameter_sync(runtime, groups) if training and any(
        record.kind == "parameter" and len(record.consumer_stages) > 1
        for record in runtime.plan.emission_plans) else None)

    def install_checks(native_model: V2MegatronModel) -> None:
        if bool(options.get("checks", True)):
            from .checks import attach_checks

            attach_checks(native_model, runtime, preparation, placement, topology, score_temperature=score_temperature)
        else:
            from .sync_state import StageSynchronization

            assert preparation.identity is not None
            runtime.install_synchronization(StageSynchronization(
                runtime, preparation.identity, training_validator=native_model.require_training_resources))
        runtime.admit()

    result = build_host(runtime, config, topo=topology,
                      pg_collection=groups, parameter_sync=parameter_sync,
                      native_installer=install_checks if training else None,
                      recompute=bool(options.get("recompute", False)),
                      recompute_span=int(options.get("recompute_span", 1)))
    if not training:
        install_checks(result)
    return result


__all__ = ["EagerV2Model", "build_source"]
