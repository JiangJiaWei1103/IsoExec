"""Attest authored dataflow and actual bindings without a V1 ModelConfig."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch.utils import _pytree as pytree

from isoexec.checks import Refusal
from isoexec.checks.engagement import baseline
from isoexec.checks.execution import (
    PLACEMENT_SCOPED, Record, _declared, _digest, _numerical_identity, check_inputs, execution_digest, per_op_digests,
    per_op_precision_digests, per_site_digests, records_from_tree,
)
from isoexec.checks.handshake import CheckState, _complete_execution, attach
from isoexec.checks.toolchain import require_native_rmsnorm_toolchain, toolchain_fingerprint
from isoexec.checks.topology import Topology, execution_topology
from isoexec.core.registry_build import build_registry
from isoexec.core.registry import Registry
from isoexec.models.precision import ActQuant, ForwardPrecision, WeightStore
from isoexec.nn.component import Component
from isoexec.schema import Placement

from .prepare import ModelPreparation
from .runtime import RuntimeStage
from .sync_state import StageSynchronization


def _dtype(value: torch.dtype) -> str:
    return {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(value, str(value))


def _local_execution(runtime: RuntimeStage, registry: Registry) -> tuple[list[Record], dict[str, ForwardPrecision], tuple[str, ...]]:
    """Expand bound component records over authored call occurrences.

    Native movements are validated as placement-scoped records. They cannot
    manufacture authored-site coverage or change the logical numerical digest.
    """
    physical = records_from_tree(runtime.module)
    records: list[Record] = []
    precision: dict[str, ForwardPrecision] = {}
    sites: list[str] = []
    covered: set[str] = set()
    for node in runtime.prepared.module.graph.nodes:
        site = node.meta.get("isoexec_authored_site")
        if node.op != "call_module" or not isinstance(site, str):
            continue
        sites.append(site)
        path = str(node.target)
        outputs = [value for value in pytree.tree_leaves(node.meta.get("val")) if isinstance(value, torch.Tensor)]
        if not outputs:
            raise Refusal(f"{site}: captured component output dtype is unavailable")
        # The primary tensor retains the component's boundary precision.
        # Each auxiliary tensor also has its own executable metadata check.
        output = outputs[0]
        for record in physical:
            if record.site != path and not record.site.startswith(path + "."):
                continue
            covered.add(record.site)
            logical_site = site + record.site[len(path):]
            records.append(replace(record, site=logical_site))
            if record.op in PLACEMENT_SCOPED:
                continue
            module = runtime.module.get_submodule(record.site)
            weights = sorted({_dtype(value.dtype) for value in module.parameters()})
            # These are resolved implementation inputs and held tensor dtypes,
            # not a fabricated precision policy derived from a model family.
            inputs = record.inputs or {}
            act = ActQuant(inputs.get("act_quant", "none"))
            gemm = (_digest(_numerical_identity(record, _declared(registry, record), registry))
                    if record.op == "mm" else "none")
            precision[f"{logical_site}/{record.op}"] = ForwardPrecision(
                weights=WeightStore(",".join(weights) if weights else "none"),
                act_quant=act, gemm_impl=gemm, boundary_out_dtype=_dtype(output.dtype),
            )
    for record in physical:
        if record.site in covered:
            continue
        if record.op not in PLACEMENT_SCOPED:
            raise Refusal(f"{record.site}: numerical binding is outside the authored V2 call census")
        records.append(record)
    return records, precision, tuple(sites)


def attach_checks(model: Any, runtime: RuntimeStage, preparation: ModelPreparation,
                  placement: Placement, topology: Any = None, *, score_temperature: float = 1.0) -> CheckState:
    """Install peer checks only after native resource/DDP storage is final.

    RuntimeStage validates the supported component/layout capabilities. V1's
    historical topology receipts do not qualify a new V2 graph: GPU evidence is
    recorded separately by the qualification runner, never invented here.
    """
    if preparation is not runtime.prepared.preparation or placement is not runtime.prepared.placement:
        raise Refusal("V2 checks must describe the actual prepared runtime owner")
    if preparation.identity is None or preparation.identity_document is None:
        raise Refusal("V2 checks require worker-local authored source/dataflow identity")
    load = runtime.prepared.receipt
    if load is None or load.checkpoint_sha256 is None:
        raise Refusal("V2 checks require a complete immutable checkpoint fingerprint")
    host = topology.host if isinstance(topology, Topology) else "megatron" if topology is not None else "eager"
    actual = execution_topology(host, placement=placement,
                                vllm_config=getattr(model, "vllm_config", None))
    if isinstance(topology, Topology) and topology != actual:
        raise Refusal("V2 checks topology differs from the live native placement")
    registry = build_registry()
    records, precision, sites = _local_execution(runtime, registry)
    check_inputs(records, registry)
    require_native_rmsnorm_toolchain(records)
    expected = tuple(preparation.identity_document["authored_sites"])
    config = replace(preparation.metadata.config,
                     digest=_digest({"source": preparation.identity, "checkpoint": load.checkpoint_sha256}),
                     execution_sites=expected)
    complete, full_precision, coverage = _complete_execution(
        runtime.module, config, records, precision, placement, actual, execution_sites=sites,
    )
    state = CheckState(
        host=host, config=preparation.metadata.config.digest,
        source_identity=preparation.identity,
        initial_checkpoint_identity=load.checkpoint_sha256,
        definition_identity=dict(preparation.definition_identity or {}),
        execution=execution_digest(complete, full_precision, registry),
        toolchain=toolchain_fingerprint(host=host), topology=actual,
        scoring="contracted", score_temperature=score_temperature,
        precision={"variant": "resolved_v2", "gemm_impl": sorted({fp.gemm_impl for fp in precision.values()})},
        per_op=per_op_digests(complete, registry),
        per_op_precision=per_op_precision_digests(full_precision),
        per_site=per_site_digests(complete, registry), engagement_floor=baseline(records),
        reached=frozenset(record.op for record in records), coverage=coverage,
    )
    validator = getattr(model, "require_training_resources", None)
    runtime.install_synchronization(StageSynchronization(runtime, preparation.identity,
                                                        training_validator=validator))
    attach(model, state)
    for module in runtime.module.modules():
        if isinstance(module, Component):
            module.slots.freeze()
    return state


__all__ = ["attach_checks"]
