"""Exchange and verify runtime compatibility and weight-state records."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping

from . import Refusal
from .toolchain import check_toolchain
from .topology import Topology
from .weights import is_newer

#: The handshake's own wire version. ONE bump per change of what the message MEANS, and this one
#: carries two: the config digest of a ported folder is now the component tree's document rather
#: than the config object's JSON (so it rotates, per folder, as each folder ports), and :func:`check`
#: gained the pipeline-stage intersection rule (so "the execution digests differ" no longer means
#: what it meant). Without the bump a "5" peer and a "6" peer would both report well-formed digests
#: and disagree, and the refusal would name ``digests.config`` -- which reads as "you built a
#: different model" when the truth is that the two processes are running different vocabularies.
SCHEMA_VERSION = "6"

#: The attribute :func:`attach` writes. One name, so a host that forgot to attach fails loudly at
#: the handshake rather than handshaking with defaults.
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
    weight_version: str = "0"
    #: Record install-time counters so probes cannot count as real model engagement.
    engagement_floor: dict = field(default_factory=dict)
    #: The receipt of the last engagement check, so a gate can print what it judged.
    engagement: dict = field(default_factory=dict)
    #: ``{op_id: 64 hex}`` of the execution view, so a digest mismatch can NAME its ops. A full
    #: digest rather than a short one: under a pipeline deployment the two peers hold different
    #: subsets of sites, so this map compared on the ops both sides run is the evidence itself.
    per_op: dict = field(default_factory=dict)
    #: ``{op_id: 64 hex}`` of the PRECISION block, entry by entry. ``digests.execution`` hashes the
    #: ops and the precision together, so a pipeline pair -- which cannot compare that one number --
    #: needs this breakdown or half of the execution comparison silently stops happening.
    per_op_precision: dict = field(default_factory=dict)
    #: ``{site: 12 hex}`` of the same view, so a mismatch resolves to WHERE as well as which op.
    #: One entry (``"*"``) while an ``OpTable`` is the source; a site per placed component once the
    #: records come off the tree, which is why it stays short -- the engine wrappers refuse a
    #: metadata message longer than their ``truncate_size``.
    per_site: dict = field(default_factory=dict)
    #: Check engagement only for operators this model configuration can actually reach.
    reached: frozenset = frozenset()
    #: Host-owned live capture census, read only when a receipt is requested.
    capture_facts: Callable[[], dict] | None = None
    peer_handshake: dict = field(default_factory=dict)


#: Keep the installed model accessible to receiver callbacks in the same worker.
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


class _Source:
    """The one thing a host installs FROM, in the two shapes a host can have it in.

    ``records`` is what the execution fold reads -- an ``OpTable`` for the five folders that still
    build one, a ``Record`` list walked off the placed component tree for the folders that compose
    ``isoexec.nn``. ``config`` is the config digest that source implies, and ``reached`` the ops this
    process can actually call, which is the filter check 6 applies before demanding a serve.
    """

    __slots__ = ("config", "reached", "records")

    def __init__(self, records: Any, config: str, reached: frozenset) -> None:
        self.records, self.config, self.reached = records, config, reached


def _source(*, cfg: Any, table: Any, model: Any, config: Any) -> _Source:
    """Resolve the two install forms, and refuse everything between them.

    THE TABLE FORM -- ``cfg=`` and ``table=`` -- is the incumbent and moves in no respect: the same
    ``OpTable`` folds to the same records, the same ``ModelConfig`` hashes to the same digest, and
    ``schema.region_ids_used(cfg)`` is still the reached set.

    THE TREE FORM -- ``model=`` (placed) and ``config=`` (a :class:`~isoexec.checks.config.
    ConfigSnapshot` taken before placement) -- reads the composition off the model itself.
    ``records_from_tree`` is where the two install-time refusals land: a slot still waiting on a verb
    somebody owes, and a slot filled by a bare callable (``provider="test"``). Both are refused HERE,
    where the host is still installing, rather than at the seam with the peer waiting on the other
    side of it.

    ``reached`` comes from the records rather than from the config: the tree names the ops THIS
    stage resolved, which is what the ``region_ids_used`` fold was approximating from the config, and
    under a pipeline deployment it is the more honest answer of the two.

    A pair is never mixed. A folder is the model definition every host shares, so both peers of a
    handshake read the same ``models/`` directory and therefore install through the same form; the
    two paths coexist without ever meeting, and a call that names both is a mistake rather than a
    deployment.
    """
    from .config import ConfigSnapshot, config_digest
    from .execution import records_from_tree

    tree = model is not None or config is not None
    tabular = cfg is not None or table is not None
    if tree and tabular:
        raise Refusal(
            "state_for: a host installs from a config and an OpTable, or from a placed model and the "
            "config snapshot taken before it was placed -- this call named both "
            f"(cfg={cfg is not None}, table={table is not None}, model={model is not None}, "
            f"config={config is not None}), and the two describe different compositions"
        )
    if tree:
        if model is None:
            raise Refusal(
                "state_for.model: a config snapshot was supplied with no model; the snapshot is the config "
                "half of the tree form and the placed model is the execution half"
            )
        if not isinstance(config, ConfigSnapshot):
            raise Refusal(
                f"state_for.config: the tree form takes the ConfigSnapshot that config_snapshot(model) "
                f"returned, not {type(config).__name__}. The type is the guarantee: a snapshot is taken "
                f"before nn.place() could prune the tree, and a bare digest cannot say that it was"
            )
        records = records_from_tree(model)
        return _Source(records, config.digest, frozenset(record.op for record in records))
    if cfg is None or table is None:
        raise Refusal(
            f"state_for: the table form needs both cfg= and table= (cfg={cfg is not None}, "
            f"table={table is not None}); a host that stated one of them stated half a composition"
        )
    from ..schema import region_ids_used

    return _Source(table, config_digest(cfg), frozenset(region_ids_used(cfg)))


def state_for(
    *,
    host: str,
    precision: Mapping[str, Any],
    scoring: str,
    cfg: Any = None,
    table: Any = None,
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
    """Describe the process after validating its local execution settings.

    Two forms, exactly one per call (:func:`_source`): ``cfg=`` + ``table=`` for a host that
    assembled an ``OpTable``, or ``model=`` + ``config=`` for a host that placed a component tree.
    Everything after the source is common: the same fold, the same digests, the same topology check
    and the same engagement floor, because the two forms differ in where the composition was READ
    and in nothing about what is compared.
    """
    from ..core.registry_build import build_registry
    from .execution import (
        check_inputs,
        execution_digest,
        per_op_digests,
        per_op_precision_digests,
        per_site_digests,
    )
    from .toolchain import toolchain_fingerprint
    from .topology import check_topology, resolved_topology

    registry = build_registry() if registry is None else registry
    source = _source(cfg=cfg, table=table, model=model, config=config)
    check_inputs(source.records, registry)
    topology = check_topology(
        resolved_topology(
            host,
            arch=arch,
            placement=placement,
            mpu=mpu,
            vllm_config=vllm_config,
            server_args=server_args,
        ),
        qualifying=qualifying_topology,
    )
    from .engagement import baseline

    return CheckState(
        host=host,
        config=source.config,
        execution=execution_digest(source.records, precision, registry),
        toolchain=toolchain_fingerprint(host=host, server_args=server_args, nccl_channels=nccl_channels),
        topology=topology,
        scoring=scoring,
        score_temperature=score_temperature,
        precision={
            "variant": precision_variant,
            "gemm_impl": sorted({fp.gemm_impl for fp in precision.values()}),
        },
        per_op=per_op_digests(source.records, registry),
        per_op_precision=per_op_precision_digests(precision),
        per_site=per_site_digests(source.records, registry),
        engagement_floor=baseline(source.records),
        # Check only the operators reachable from this pipeline stage.
        reached=source.reached if reached is None else frozenset(reached),
    )


def state_of(model: Any) -> CheckState:
    """The model's :class:`CheckState`, or a refusal naming what did not happen."""
    state = getattr(model, STATE_ATTR, None)
    if state is None:
        raise Refusal(
            f"handshake: {type(model).__name__} carries no {STATE_ATTR!r}; the host never ran attach() at "
            f"the end of install, so this process cannot say what it bound"
        )
    return state


def check_engagement(model: Any, source: Any, *, side: str, scores_requested: bool = True) -> dict:
    """Verify kernel engagement after the first real forward and retain the result.

    ``source`` is the composition this process installed -- the host's ``OpTable``, or the record
    list walked off its placed component tree. Either states the ``(op, impl)`` pairs the census is
    keyed on, which is all this check reads out of it.
    """
    from .engagement import check_engagement as _check

    state = state_of(model)
    reached = state.reached
    if not scores_requested:
        # Generation without returned scores never enters the log-softmax path.
        # Its first scored request must run this check again with the full set.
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
    scoring_digest = hashlib.sha256(json.dumps(
        {"owner": state.scoring, "temperature": float(state.score_temperature),
         "temperature_policy": TEMPERATURE_FUSION_POLICY},
        sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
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
        "toolchain": dict(state.toolchain),
        "topology": state.topology.as_dict(),
        "scoring": state.scoring,
        "score_temperature": state.score_temperature,
        "weight_version": state.weight_version,
    }
    if state.capture_facts is not None:
        message["capture"] = state.capture_facts()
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
    from .execution import diff_per_op, diff_per_site

    return "; ".join(
        (
            diff_per_op(dict(ours.get("per_op") or {}), dict(peer.get("per_op") or {})),
            diff_per_site(dict(ours.get("per_site") or {}), dict(peer.get("per_site") or {})),
        )
    )


def _entrywise(field: str, mine: Mapping[str, str], theirs: Mapping[str, str], detail: str) -> dict:
    """Compare two digest maps on the ops BOTH sides hold, and report the asymmetry.

    The pipeline-stage rule. A stage holds only its own rows, so its records cover a subset of the
    ops and a subset of the sites, and the whole-model ``digests.execution`` of two stages cannot be
    equal however perfectly they agree. What CAN be compared is every op both of them run, one entry
    at a time -- which is why ``per_op`` is a full 64-hex digest and not a short one: here it stops
    being the diagnosis beside the evidence and becomes the evidence.

    An EMPTY intersection refuses. Two peers that share no op have compared nothing, and a check
    that passes because it found nothing to look at is the same failure as a peer that stamped
    nothing at all -- it reports agreement it never established. The ops only one side holds are
    NOT a refusal (that is what a pipeline stage IS) and are returned, so the receipt records which
    half of the model this comparison did not cover.
    """
    both = sorted(set(mine) & set(theirs))
    if not both:
        raise Refusal(
            f"{field}: the two peers hold no operator in common ({len(mine)} here, {len(theirs)} there) "
            f"-- a comparison over an empty intersection establishes nothing, which is the same failure "
            f"as a peer that stamped nothing. {detail}"
        )
    differing = [op for op in both if mine[op] != theirs[op]]
    if differing:
        raise Refusal(
            f"{field}: {len(differing)} of the {len(both)} operators both stages run disagree "
            f"({differing}) -- {detail}"
        )
    return {
        "compared": len(both),
        "here_only": sorted(set(mine) - set(theirs)),
        "peer_only": sorted(set(theirs) - set(mine)),
    }


def _check_execution(ours: Mapping[str, Any], peer: Mapping[str, Any]) -> dict:
    """Compare the execution half, by whichever of the two rules the two peers' coverage allows.

    WHOLE-MODEL. When both sides report the same op set -- every non-pipeline deployment, and every
    incumbent one -- ``digests.execution`` is compared by equality, byte for byte as it always was.
    That one number covers the ops AND the precision block together, which is exactly why it is the
    preferred rule: one comparison, nothing selected, nothing left out.

    INTERSECTION. When the op sets differ, that single number cannot be equal and comparing it would
    refuse every pipeline pair in the fleet. So the two halves it hashes are compared entry by entry
    instead, on the ops both sides hold: ``per_op`` for the composition and ``per_op_precision`` for
    the precision, under the same rule, because a precision difference at an op both stages run is a
    numerical difference whether or not the stages cover the same model.

    The rule is chosen by the COVERAGE and never by a flag. A peer cannot ask for the weaker
    comparison: it either reports the same ops this process does, and gets the whole-model equality,
    or it does not, and then every op both of them run is compared and the asymmetry is recorded.
    """
    detail = _execution_detail(ours, peer)
    mine_ops, peer_ops = dict(ours["per_op"]), dict(_peer_field(peer, "per_op") or {})
    mine_fp, peer_fp = dict(ours["per_op_precision"]), dict(_peer_field(peer, "per_op_precision") or {})
    if set(mine_ops) == set(peer_ops) and set(mine_fp) == set(peer_fp):
        mine, theirs = ours["digests"]["execution"], _peer_field(peer, "digests", "execution")
        if mine != theirs:
            raise Refusal(f"digests.execution: local={mine} peer={theirs} -- {detail}")
        return {
            "rule": "whole",
            "per_op": {"compared": len(mine_ops), "here_only": [], "peer_only": []},
            "precision": {"compared": len(mine_fp), "here_only": [], "peer_only": []},
        }
    return {
        "rule": "intersection",
        "per_op": _entrywise("digests.execution.per_op", mine_ops, peer_ops, detail),
        "precision": _entrywise("digests.execution.precision", mine_fp, peer_fp, detail),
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
    if peer_version != mine_version and is_newer(mine_version, peer_version):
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
        # Which rule each direction compared under, and -- when the two sides hold different stretches
        # of a pipelined model -- the ops the comparison did not cover. A receipt that said only PASS
        # would read the same for a pair that compared everything and a pair that compared a third.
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
            key: local_msg["toolchain"].get(key) for key in ("torch", "triton", "cuda", "nccl", "wheels", "arch")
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
