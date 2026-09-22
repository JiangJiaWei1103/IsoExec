"""The message the two sides exchange, and the comparison that judges it (checks 1, 2, 3, 7).

One JSON document, one comparison function, no ledger, no verdict file, no phases. It rides the
host framework's weight-sync init structure; a framework with no such field needs one field added,
and that -- not :func:`check` -- is the integration's only mandatory change.

    {"schema_version": "4",
     "digests": {"config": "...", "execution": "...", "weights": "..." | null},
     "toolchain": {"torch": ..., "triton": ..., "cuda": ..., "nccl": ..., "wheels": ...,
                   "arch": ..., "engine_switches": {...}},
     "topology": {"host": "vllm", "arch": "sm90", "tp": 4, "ep": 8, "etp": 1, "pp": 1, "cp": 1, "dp": 1},
     "scoring": "contracted" | "framework_owned",
     "weight_version": "run-7:1234"}

:func:`check` refuses on the FIRST field that disagrees, in a fixed order, and the refusal names the
field. The order runs cheapest-to-diagnose first: a config mismatch explains an execution mismatch,
and an execution mismatch explains everything downstream, so reporting the outermost disagreement
first is what makes the message a diagnosis.

``topology`` is NOT compared for equality: a trainer at TP=4/EP=8 and an engine at TP=8/EP=1 are a
legitimate pair. Each side admits its OWN topology locally (``checks.topology.check_topology``) and
the sender additionally asserts that its destination placement matches the peer's declared block,
which is a different comparison and lives at the weight-sync site.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping

from . import Refusal
from .toolchain import check_toolchain
from .topology import Topology
from .weights import is_newer

SCHEMA_VERSION = "4"

#: The attribute :func:`attach` writes. One name, so a host that forgot to attach fails loudly at
#: the handshake rather than handshaking with defaults.
STATE_ATTR = "_isoexec_checks"


@dataclass
class CheckState:
    """Everything a process knows about its own composition, filled in as it is resolved.

    ``config`` and ``topology`` are known at build; ``execution`` and ``precision`` only after
    ``shard()`` and every host-specific rebind, which is why :func:`attach` runs at the END of
    install and not at construction. ``weights`` and ``weight_version`` are updated by each sync.
    """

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
    #: ``{"op:impl": served}`` at install (``checks.engagement.baseline``). Check 6 asks that every
    #: censused binding served MORE than this, not merely more than zero: kernels that probe
    #: themselves at install (the cuBLASLt shape census) would otherwise pass without running once.
    engagement_floor: dict = field(default_factory=dict)
    #: The receipt of the last engagement check, so a gate can print what it judged.
    engagement: dict = field(default_factory=dict)
    #: ``{op_id: 12 hex}`` of the execution view, so a digest mismatch can NAME its ops.
    per_op: dict = field(default_factory=dict)
    #: ``schema.region_ids_used(cfg)`` -- the op ids some stage of THIS config resolves. A host's op
    #: table is the whole FAMILY's op set, so a dense model carries ``moe.expert_mlp`` and never
    #: calls it; check 6 asks for serves only from the ops this config reaches.
    reached: frozenset = frozenset()
    #: Host-owned live capture census, read only when a receipt is requested.
    capture_facts: Callable[[], dict] | None = None
    peer_handshake: dict = field(default_factory=dict)


#: The model this process installed. A weight-sync RECEIVER runs in the engine's worker process with
#: no reference to the model object -- it is handed an ``init_info`` and nothing else -- so the one
#: model a process built has to be findable by name. Set by :func:`attach`, which every host calls
#: exactly once at the end of install; a second install in the same process replaces it, which is
#: what a rebuilt engine actually did.
_PROCESS_MODEL: list = []


def attach(model: Any, state: CheckState) -> CheckState:
    """Record ``state`` on ``model``, and record ``model`` as this process's model."""
    setattr(model, STATE_ATTR, state)
    del _PROCESS_MODEL[:]
    _PROCESS_MODEL.append(model)
    return state


def process_model() -> Any:
    """The model :func:`attach` last recorded, or ``None`` if this process installed none.

    ``None`` is not a pass anywhere: a caller that needs a model refuses on it. It exists so a
    framework process that legitimately built no IsoExec model (a bridge-path worker, a CPU test)
    can tell the difference between "no model here" and "a model that will not say what it bound".
    """
    return _PROCESS_MODEL[0] if _PROCESS_MODEL else None


def state_for(
    *,
    host: str,
    cfg: Any,
    table: Any,
    precision: Mapping[str, Any],
    scoring: str,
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
    """Everything this process can state about itself, with the local judgements MADE.

    Three of the eight checks are local and are run HERE rather than deferred to the handshake,
    because a process that cannot state a legal composition must not get as far as comparing one:
    :func:`~.execution.check_pins` (every declared pin set, and set legally),
    :func:`~.topology.check_topology` (the resolved degrees are inside the domain the gates proved),
    and the digests themselves, which refuse an unregistered impl. The peer comparison
    (:func:`check`) then judges only what needs two sides.

    ``table`` must be the RESOLVED table -- after ``shard()`` and after every host-specific rebind --
    which is why every caller is at the end of install and none is at construction.
    """
    from ..core.registry_build import build_registry
    from .config import config_digest
    from .execution import check_pins, execution_digest, per_op_digests
    from .toolchain import toolchain_fingerprint
    from .topology import check_topology, resolved_topology

    registry = build_registry() if registry is None else registry
    check_pins(table, registry)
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
    from ..schema import region_ids_used
    from .engagement import baseline

    return CheckState(
        host=host,
        config=config_digest(cfg),
        execution=execution_digest(table, precision, registry),
        toolchain=toolchain_fingerprint(host=host, server_args=server_args, nccl_channels=nccl_channels),
        topology=topology,
        scoring=scoring,
        score_temperature=score_temperature,
        precision={
            "variant": precision_variant,
            "gemm_impl": sorted({fp.gemm_impl for fp in precision.values()}),
        },
        per_op=per_op_digests(table, registry),
        engagement_floor=baseline(table),
        # A pipeline STAGE reaches only the op ids whose sites it holds (the host passes them); a
        # whole model reaches the config's census. Check 6 must not ask a head stage for the
        # embedding lookup it never runs.
        reached=frozenset(region_ids_used(cfg)) if reached is None else frozenset(reached),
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


def check_engagement(model: Any, table: Any, *, side: str, scores_requested: bool = True) -> dict:
    """Run check 6 against the floor this model recorded at install, and keep the receipt.

    Called once, after the FIRST REAL forward -- not after the first call of a forward function. On
    an engine that is the first non-dummy batch (vLLM profiles with a dummy run before any request),
    and it is one step later than the naive latch would fire, because the sampler that drives
    ``logprobs.log_softmax`` runs AFTER the model forward returns.
    """
    from .engagement import check_engagement as _check

    state = state_of(model)
    reached = state.reached
    if not scores_requested:
        # Generation without returned scores never enters the log-softmax path.
        # Its first scored request must run this check again with the full set.
        reached = set(reached) - {"logprobs.log_softmax"}
    state.engagement = _check(
        table,
        side=side,
        since=state.engagement_floor,
        degrees={k: v for k, v in state.topology.as_dict().items() if isinstance(v, int)},
        reached=reached,
    )
    return state.engagement


def record_weights(model: Any, *, digest: str, version: str) -> CheckState:
    """Record the digest and version of the sync this process just emitted or applied.

    The two sides keep the same two fields, filled at the two ends of one movement: the sender after
    it has streamed the payload, the receiver after :func:`~.weights.verify` accepted it. That is
    what makes ``weight_version`` in the next handshake mean "the weights I am scoring with".
    """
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


def check(model: Any, peer: Mapping[str, Any] | None) -> dict:
    """Judge a peer's message against ours; returns the receipt, raises :class:`Refusal` on the first
    disagreeing field.

    ``peer is None`` is a refusal, not a pass. A peer that stamped nothing is a peer running code
    that predates the check, and "the other side said nothing" has already been mistaken for "the
    other side agreed" once in this repository's history.
    """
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
    for name in ("config", "execution"):
        theirs = _peer_field(peer, "digests", name)
        mine = ours["digests"][name]
        if mine == theirs:
            continue
        detail = ""
        if name == "execution":
            from .execution import diff_per_op

            detail = " -- " + diff_per_op(ours.get("per_op") or {}, dict(peer.get("per_op") or {}))
        raise Refusal(f"digests.{name}: local={mine} peer={theirs}{detail}")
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
        "scoring": ours["scoring"],
        "weight_version": mine_version,
    }


def compare(local: Any, peer: Any) -> dict:
    """Judge two in-process models against each other and return the receipt both gates print.

    BOTH DIRECTIONS. ``check`` is symmetric on every field but one -- ``weight_version``, where the
    question "is the peer behind me" has a different answer from each side -- so running it once
    would leave one of the two askable questions unasked. In a gate the two models are the engine
    wrapper and the eager oracle in one process, which is the tightest form the comparison takes:
    same interpreter, same environment, so a disagreement can only be composition.
    """
    local_msg, peer_msg = handshake(local), handshake(peer)
    check(local, peer_msg)
    check(peer, local_msg)
    local_state, peer_state = state_of(local), state_of(peer)
    return {
        "PASS": True,
        "hosts": [local_state.host, peer_state.host],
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
