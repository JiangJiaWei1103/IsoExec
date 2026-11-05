"""Exchange and verify runtime compatibility and weight-state records."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping

from isoexec.checks import Refusal
from isoexec.checks.toolchain import check_toolchain
from isoexec.checks.topology import Topology
from isoexec.checks.weights import is_newer

# Version 7 compares site-specific, versioned bindings and complete pipeline coverage.
# Version 8 drops the toolchain "wheels" field.
SCHEMA_VERSION = "8"
# A complete initial checkpoint has not committed a producer-run weight epoch.
INITIAL_WEIGHT_VERSION = "0"

# The attribute :func:`attach` writes. One name, so a host that forgot to attach fails loudly at
# the handshake rather than handshaking with defaults.
STATE_ATTR = "_isoexec_checks"


@dataclass
class CheckState:
    """Track the resolved model, execution settings, and applied weight version."""

    host: str
    config: str
    execution: str
    toolchain: dict
    topology: Topology
    scoring: str
    score_temperature: float = 1.0
    precision: dict = field(default_factory=dict)
    weights: str | None = None
    weight_version: str = INITIAL_WEIGHT_VERSION
    # Record install-time counters so probes cannot count as real model engagement.
    engagement_floor: dict = field(default_factory=dict)
    # The receipt of the last engagement check, so a gate can print what it judged.
    engagement: dict = field(default_factory=dict)
    # Whole-model numerical and precision breakdowns, including every PP stage.
    per_op: dict = field(default_factory=dict)
    per_op_precision: dict = field(default_factory=dict)
    per_site: dict = field(default_factory=dict)
    # Check engagement only for operators this model configuration can actually reach.
    reached: frozenset = frozenset()
    # Host-owned live capture census, read only when a receipt is requested.
    capture_facts: Callable[[], dict] | None = None
    peer_handshake: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    # V2 attests author source/dataflow independently of component declarations.
    source_identity: str | None = None
    initial_checkpoint_identity: str | None = None
    definition_identity: dict | None = None


# Keep the installed model accessible to receiver callbacks in the same worker.
_PROCESS_MODEL: list = []


def attach(model: Any, state: CheckState) -> CheckState:
    """Record ``state`` on ``model``, and record ``model`` as this process's model."""
    setattr(model, STATE_ATTR, state)
    del _PROCESS_MODEL[:]
    _PROCESS_MODEL.append(model)
    return state


def process_model() -> Any:
    """The model `attach` last recorded, or `None` if this process installed none."""
    return _PROCESS_MODEL[0] if _PROCESS_MODEL else None


def _complete_execution(model, config, records, precision, placement, topology, *, execution_sites=None):
    """Collect every PP stage before producing a whole-model execution digest.

    Only records (plain data) cross the communicator. Local engagement remains
    local; a remote stage's counters cannot witness this rank's execution.
    """
    from isoexec.checks.execution import _digest
    from isoexec.nn.inspect import verify_placed

    local = {
        "rank": 0,
        "config": config.digest,
        "sites": sorted(verify_placed(model) if execution_sites is None else execution_sites),
        "records": records,
        "precision": dict(precision),
    }
    parts = [local]
    if topology.pp > 1:
        import torch.distributed as dist

        axis = getattr(placement, "pp", None)
        if axis is None or axis.group is None or axis.size != topology.pp:
            raise Refusal("digests.execution.coverage: pipeline execution requires the live PP process group")
        if (
            not dist.is_initialized()
            or dist.get_world_size(axis.group) != axis.size
            or dist.get_rank(axis.group) != axis.rank
        ):
            raise Refusal("digests.execution.coverage: PP process-group size/rank disagrees with placement")
        local["rank"] = axis.rank
        parts = [None] * axis.size
        dist.all_gather_object(parts, local, group=axis.group)
        if sorted(part["rank"] for part in parts) != list(range(axis.size)):
            raise Refusal("digests.execution.coverage: pipeline census did not include every stage exactly once")
    sites = set()
    complete_records = []
    complete_precision = {}
    for part in parts:
        if part["config"] != config.digest:
            raise Refusal("digests.execution.coverage: pipeline stages describe different model configurations")
        repeated = sites.intersection(part["sites"])
        if repeated:
            raise Refusal(
                f"digests.execution.coverage: component sites occur on multiple pipeline stages: {sorted(repeated)}"
            )
        sites.update(part["sites"])
        complete_records.extend(part["records"])
        for op, value in part["precision"].items():
            if op in complete_precision and complete_precision[op] != value:
                raise Refusal(f"digests.execution.coverage: pipeline stages disagree about precision for {op}")
            complete_precision[op] = value
    expected = set(config.execution_sites)
    if sites != expected:
        raise Refusal(
            f"digests.execution.coverage: component sites differ from the pre-placement model "
            f"(missing={sorted(expected - sites)}, unexpected={sorted(sites - expected)})"
        )
    coverage = {"complete": True, "stages": topology.pp, "sites": len(sites), "digest": _digest(sorted(sites))}
    return complete_records, complete_precision, coverage


def state_for(
    *,
    host: str,
    precision: Mapping[str, Any],
    scoring: str,
    model: Any = None,
    config: Any = None,
    score_temperature: float = 1.0,
    registry: Any = None,
    placement: Any = None,
    mpu: Any = None,
    vllm_config: Any = None,
    server_args: Any = None,
    nccl_channels: Mapping[str, int] | None = None,
    arch: str | None = None,
    precision_variant: str = "",
    qualifying_topology: bool = False,
    reached: "Collection[str] | None" = None,
) -> CheckState:
    """Validate actual bindings and record complete model execution before admission."""
    from isoexec.core.registry_build import build_registry
    from isoexec.checks.execution import (
        check_inputs,
        execution_digest,
        per_op_digests,
        per_op_precision_digests,
        per_site_digests,
    )
    from isoexec.checks.toolchain import toolchain_fingerprint
    from isoexec.checks.topology import check_topology, execution_topology

    registry = build_registry() if registry is None else registry
    from isoexec.checks.config import ConfigSnapshot
    from isoexec.checks.execution import records_from_tree
    from isoexec.checks.toolchain import require_native_rmsnorm_toolchain

    if model is None:
        raise Refusal("state_for.model: a placed model is required")
    if not isinstance(config, ConfigSnapshot):
        raise Refusal("state_for.config: supply the ConfigSnapshot taken before placement")
    records = records_from_tree(model)
    check_inputs(records, registry)
    require_native_rmsnorm_toolchain(records)
    topology = check_topology(
        execution_topology(
            host,
            arch=arch,
            placement=placement,
            mpu=mpu,
            vllm_config=vllm_config,
            server_args=server_args,
        ),
        qualifying=qualifying_topology,
    )
    complete_records, complete_precision, coverage = _complete_execution(
        model, config, records, precision, placement, topology
    )
    from isoexec.checks.engagement import baseline

    state = CheckState(
        host=host,
        config=config.digest,
        execution=execution_digest(complete_records, complete_precision, registry),
        toolchain=toolchain_fingerprint(host=host, server_args=server_args, nccl_channels=nccl_channels),
        topology=topology,
        scoring=scoring,
        score_temperature=score_temperature,
        precision={
            "variant": precision_variant,
            "gemm_impl": sorted({fp.gemm_impl for fp in precision.values()}),
        },
        per_op=per_op_digests(complete_records, registry),
        per_op_precision=per_op_precision_digests(complete_precision),
        per_site=per_site_digests(complete_records, registry),
        engagement_floor=baseline(records),
        # Check only the operators reachable from this pipeline stage.
        reached=frozenset(record.op for record in records) if reached is None else frozenset(reached),
        coverage=coverage,
    )
    from isoexec.nn.component import Component
    from isoexec.nn.inspect import executed_modules

    for _, component in executed_modules(model):
        if isinstance(component, Component):
            component.slots.freeze()
    return state


def state_of(model: Any) -> CheckState:
    """The model's :class:`CheckState`, or a refusal naming what did not happen."""
    state = getattr(model, STATE_ATTR, None)
    if state is None:
        raise Refusal(
            f"handshake: {type(model).__name__} carries no {STATE_ATTR!r}; the host never ran attach() at "
            f"the end of install, so this process cannot say what it bound"
        )
    return state


def check_engagement(model: Any, source: Any, *, side: str, logprobs_requested: bool = True) -> dict:
    """Verify kernel engagement after the first real forward and retain the result.

    ``source`` is the local record list read from the placed component tree.
    """
    from isoexec.checks.engagement import check_engagement as _check

    state = state_of(model)
    reached = state.reached
    if not logprobs_requested:
        # Generation without returned logprobs never enters the log-softmax path.
        # Its first logprobs request must run this check again with the full set.
        reached = set(reached) - {"logprobs.log_softmax"}
    state.engagement = _check(
        source,
        side=side,
        since=state.engagement_floor,
        degrees={k: v for k, v in state.topology.as_dict().items() if isinstance(v, int)},
        reached=reached,
    )
    return state.engagement


def record_weights(model: Any, *, digest: str, version: str) -> CheckState:
    """Record the digest and version of the sync this process just emitted or applied."""
    state = state_of(model)
    state.weights = digest
    state.weight_version = version
    return state


def handshake(model: Any) -> dict:
    """The message this process sends, including the digest of its scoring declaration."""
    import hashlib
    import json
    import math

    from isoexec.ops.logprobs import TEMPERATURE_FUSION_POLICY

    state = state_of(model)
    if not math.isfinite(state.score_temperature) or state.score_temperature <= 0:
        raise Refusal("score_temperature: must be finite and positive")
    scoring_digest = hashlib.sha256(
        json.dumps(
            {
                "owner": state.scoring,
                "temperature": float(state.score_temperature),
                "temperature_policy": TEMPERATURE_FUSION_POLICY,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    message = {
        "schema_version": SCHEMA_VERSION,
        "digests": {
            "config": state.config,
            "execution": state.execution,
            "scoring": scoring_digest,
            "weights": state.weights,
        },
        "per_op": dict(state.per_op),
        "per_op_precision": dict(state.per_op_precision),
        "per_site": dict(state.per_site),
        "coverage": dict(state.coverage),
        "toolchain": dict(state.toolchain),
        "topology": state.topology.as_dict(),
        "scoring": state.scoring,
        "score_temperature": state.score_temperature,
        "weight_version": state.weight_version,
    }
    if state.capture_facts is not None:
        message["capture"] = state.capture_facts()
    if state.source_identity is not None:
        message["model_api_version"] = 2
        message["source_identity"] = state.source_identity
        message["initial_checkpoint_identity"] = state.initial_checkpoint_identity
        if state.definition_identity is not None:
            message["definition_identity"] = copy.deepcopy(state.definition_identity)
    return message


def _peer_field(peer: Mapping[str, Any], *path: str) -> Any:
    node: Any = peer
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            raise Refusal(
                f"{'.'.join(path)}: the peer's handshake message has no such field "
                f"(it sent {sorted(node) if isinstance(node, Mapping) else type(node).__name__})"
            )
        node = node[key]
    return node


def _execution_detail(ours: Mapping[str, Any], peer: Mapping[str, Any]) -> str:
    """The two-sentence diagnosis that rides beside every execution refusal: which ops, and where."""
    from isoexec.checks.execution import diff_per_op, diff_per_site

    return "; ".join(
        (
            diff_per_op(dict(ours.get("per_op") or {}), dict(peer.get("per_op") or {})),
            diff_per_site(dict(ours.get("per_site") or {}), dict(peer.get("per_site") or {})),
        )
    )


def _check_execution(ours: Mapping[str, Any], peer: Mapping[str, Any]) -> dict:
    """Compare complete execution; a missing op never selects a weaker rule."""
    detail = _execution_detail(ours, peer)
    for message in (ours, peer):
        pp = _peer_field(message, "topology", "pp")
        if pp > 1:
            coverage = _peer_field(message, "coverage")
            if coverage.get("complete") is not True or coverage.get("stages") != pp:
                raise Refusal("digests.execution.coverage: pipeline message lacks a complete stage census")
    for key in ("per_op", "per_op_precision", "per_site"):
        mine, theirs = dict(ours[key]), dict(_peer_field(peer, key) or {})
        if mine != theirs:
            raise Refusal(f"digests.execution.{key}: complete model coverage or numerical identity differs -- {detail}")
    mine, theirs = ours["digests"]["execution"], _peer_field(peer, "digests", "execution")
    if mine != theirs:
        raise Refusal(f"digests.execution: local={mine} peer={theirs} -- {detail}")
    return {
        "rule": "whole",
        "per_op": {"compared": len(ours["per_op"]), "here_only": [], "peer_only": []},
        "precision": {"compared": len(ours["per_op_precision"]), "here_only": [], "peer_only": []},
    }


def check(model: Any, peer: Mapping[str, Any] | None) -> dict:
    """Verify a peer record and raise Refusal on the first mismatch."""
    if peer is None:
        raise Refusal(
            "handshake: no handshake message from the peer; a peer that stamped nothing is a peer "
            "running unchecked code, which is not the same as a peer that agreed"
        )
    ours = handshake(model)
    state_of(model).peer_handshake = copy.deepcopy(dict(peer))
    peer_schema = _peer_field(peer, "schema_version")
    if peer_schema != ours["schema_version"]:
        raise Refusal(f"schema_version: local={ours['schema_version']!r} peer={peer_schema!r}")
    if ours.get("model_api_version") == 2 or peer.get("model_api_version") == 2:
        if (ours.get("model_api_version") != 2 or peer.get("model_api_version") != 2
                or ours.get("source_identity") != _peer_field(peer, "source_identity")):
            raise Refusal("source_identity: V2 authored source/dataflow identity differs or is missing")
        if ours.get("initial_checkpoint_identity") != _peer_field(peer, "initial_checkpoint_identity"):
            raise Refusal("initial_checkpoint_identity: V2 initial checkpoint artifacts differ")
        if ours.get("definition_identity") != peer.get("definition_identity"):
            raise Refusal("definition_identity: V2 package/graph/component/dependency provenance differs")
    peer_config = _peer_field(peer, "digests", "config")
    if ours["digests"]["config"] != peer_config:
        # Never an intersection: a pipeline stage holds a subset of the ROWS and the whole of the
        # model's identity, because the config document is snapshotted before any slicing.
        raise Refusal(f"digests.config: local={ours['digests']['config']} peer={peer_config}")
    execution = _check_execution(ours, peer)
    check_toolchain(ours["toolchain"], _peer_field(peer, "toolchain"))
    peer_scoring = _peer_field(peer, "scoring")
    if peer_scoring != ours["scoring"]:
        raise Refusal(f"scoring: local={ours['scoring']!r} peer={peer_scoring!r}")
    peer_temperature = _peer_field(peer, "score_temperature")
    if peer_temperature != ours["score_temperature"]:
        raise Refusal(f"score_temperature: local={ours['score_temperature']!r} peer={peer_temperature!r}")
    if _peer_field(peer, "digests", "scoring") != ours["digests"]["scoring"]:
        raise Refusal("digests.scoring: peer scoring declaration differs")
    peer_version = str(_peer_field(peer, "weight_version"))
    mine_version = str(ours["weight_version"])
    if (mine_version != INITIAL_WEIGHT_VERSION and peer_version != mine_version
            and is_newer(mine_version, peer_version)):
        raise Refusal(
            f"weight_version: local={mine_version!r} peer={peer_version!r}; the peer is behind, so it is "
            f"scoring with weights this process has already moved past"
        )
    return {
        "peer_topology": _peer_field(peer, "topology"),
        "digests": dict(ours["digests"]),
        "execution": execution,
        "scoring": ours["scoring"],
        "weight_version": mine_version,
    }


def compare(local: Any, peer: Any) -> dict:
    """Compare both models in both directions, including their weight versions."""
    local_msg, peer_msg = handshake(local), handshake(peer)
    here = check(local, peer_msg)
    there = check(peer, local_msg)
    local_state, peer_state = state_of(local), state_of(peer)
    return {
        "PASS": True,
        "hosts": [local_state.host, peer_state.host],
        # Record the comparison rule and uncovered operations for each direction.
        "execution": [here["execution"], there["execution"]],
        "digests": {
            "config": local_msg["digests"]["config"],
            "execution": local_msg["digests"]["execution"],
            "weights": [local_msg["digests"]["weights"], peer_msg["digests"]["weights"]],
        },
        "topology": [local_msg["topology"], peer_msg["topology"]],
        "scoring": local_msg["scoring"],
        "weight_version": [local_msg["weight_version"], peer_msg["weight_version"]],
        "precision": [local_state.precision, peer_state.precision],
        "engagement": {local_state.host: local_state.engagement, peer_state.host: peer_state.engagement},
        "capture": {local_state.host: local_msg.get("capture"), peer_state.host: peer_msg.get("capture")},
        "toolchain": {
            key: local_msg["toolchain"].get(key) for key in ("torch", "triton", "cuda", "nccl", "arch")
        },
        "native_overrides": local_msg["toolchain"].get("native_overrides"),
    }


__all__ = [
    "SCHEMA_VERSION",
    "STATE_ATTR",
    "CheckState",
    "attach",
    "check",
    "check_engagement",
    "compare",
    "handshake",
    "process_model",
    "record_weights",
    "state_for",
    "state_of",
]
