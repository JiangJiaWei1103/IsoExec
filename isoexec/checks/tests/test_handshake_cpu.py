"""Check handshake comparisons and field-specific mismatch diagnostics."""

from __future__ import annotations

import json

import pytest

from isoexec.checks import Refusal
from isoexec.checks.handshake import (
    SCHEMA_VERSION,
    CheckState,
    attach,
    check,
    handshake,
    state_of,
)
from isoexec.checks.toolchain import toolchain_fingerprint
from isoexec.checks.topology import Topology


class _Model:
    pass


def _state(**over) -> CheckState:
    base = {
        "host": "megatron",
        "config": "c" * 64,
        "execution": "e" * 64,
        "toolchain": toolchain_fingerprint(host="megatron"),
        "topology": Topology("megatron", "sm90", 4, 8, 1, 1, 1, 2),
        "scoring": "contracted",
        "weight_version": "run-7:12",
        "per_op": {"mm": "a" * 64, "moe.expert_mlp": "b" * 64},
        "per_op_precision": {"mm": "1" * 64, "moe.expert_mlp": "2" * 64},
        "per_site": {"*": "cccccccccccc"},
    }
    base.update(over)
    return CheckState(**base)


def _model(**over) -> _Model:
    model = _Model()
    attach(model, _state(**over))
    return model


def test_a_model_that_never_attached_refuses_rather_than_handshaking_with_defaults():
    with pytest.raises(Refusal, match="carries no '_isoexec_checks'"):
        state_of(_Model())


def test_the_message_has_the_shape_the_design_declares_and_is_byte_stable():
    message = handshake(_model())
    assert message["schema_version"] == SCHEMA_VERSION
    assert set(message) == {
        "schema_version",
        "digests",
        "per_op",
        "per_op_precision",
        "per_site",
        "coverage",
        "toolchain",
        "topology",
        "scoring",
        "score_temperature",
        "weight_version",
    }
    assert set(message["digests"]) == {"config", "execution", "scoring", "weights"}
    assert message["topology"]["ep"] == 8
    assert json.dumps(message, sort_keys=True) == json.dumps(handshake(_model()), sort_keys=True)


def test_a_matching_pair_passes():
    receipt = check(_model(), handshake(_model()))
    assert receipt["scoring"] == "contracted"


def test_unpublished_first_sync_retry_does_not_label_initial_checkpoint_ahead_of_source():
    from isoexec.checks.weights import is_newer
    fields = dict(source_identity="authored-graph", initial_checkpoint_identity="same-checkpoint")
    receiver = _model(weight_version="0", **fields)
    # The first complete stream records its source version before local completion.
    # A local publication failure keeps the receiver at the initial checkpoint epoch.
    source = _model(weight_version="producer:1", **fields)
    assert check(receiver, handshake(source))["weight_version"] == "0"
    assert is_newer("producer:2", "0") and not is_newer("producer:1", "producer:1")
    mismatched = handshake(source)
    mismatched["initial_checkpoint_identity"] = "another-checkpoint"
    with pytest.raises(Refusal, match="initial_checkpoint_identity"):
        check(receiver, mismatched)
    committed = _model(weight_version="producer:2", **fields)
    with pytest.raises(Refusal, match="peer is behind"):
        check(committed, handshake(source))


def test_a_peer_that_stamped_nothing_refuses():
    with pytest.raises(Refusal, match="no handshake message from the peer"):
        check(_model(), None)


def test_a_peer_missing_a_field_refuses_naming_it():
    peer = handshake(_model())
    del peer["digests"]["execution"]
    with pytest.raises(Refusal, match=r"digests\.execution: the peer's handshake message has no such field"):
        check(_model(), peer)


@pytest.mark.parametrize(
    ("mutate", "field"),
    [
        (lambda m: m.__setitem__("schema_version", "3"), "schema_version"),
        (lambda m: m["digests"].__setitem__("config", "x" * 64), "digests.config"),
        (lambda m: m["digests"].__setitem__("execution", "x" * 64), "digests.execution"),
        (lambda m: m["toolchain"].__setitem__("triton", "0.0.0"), "toolchain.triton"),
        (
            lambda m: m["toolchain"]["engine_switches"].__setitem__("ISOEXEC_PIK_LEAVES", "4"),
            "toolchain.engine_switches.ISOEXEC_PIK_LEAVES",
        ),
        (lambda m: m.__setitem__("scoring", "framework_owned"), "scoring"),
        (lambda m: m.__setitem__("weight_version", "run-7:11"), "weight_version"),
    ],
)
def test_tampering_one_field_refuses_naming_that_field(mutate, field):
    peer = handshake(_model())
    mutate(peer)
    with pytest.raises(Refusal) as excinfo:
        check(_model(), peer)
    assert str(excinfo.value).startswith(field + ":"), str(excinfo.value)


def test_a_peer_that_is_AHEAD_on_weights_is_not_a_refusal():
    """The engine may already hold a newer sync than the trainer stamped; only a regression refuses."""
    peer = handshake(_model(weight_version="run-7:13"))
    check(_model(), peer)


def test_topology_is_carried_but_not_compared():
    """A trainer at TP=4/EP=8 and an engine at TP=8/EP=1 are a legitimate pair."""
    peer = handshake(_model(topology=Topology("vllm", "sm90", 8, 1, 1, 1, 1, 1)))
    receipt = check(_model(), peer)
    assert receipt["peer_topology"]["host"] == "vllm"


def test_a_digest_mismatch_names_the_ops_it_is_about():
    """A whole-model execution mismatch must identify the differing operations."""
    local, peer = _model(), _model()
    peer_msg = handshake(peer)
    peer_msg["digests"] = {**peer_msg["digests"], "execution": "f" * 64}
    peer_msg["per_op"] = {**peer_msg["per_op"], "moe.expert_mlp": "d" * 64}
    peer_msg["per_site"] = {"*": "dddddddddddd", "engine_prefill": "eeeeeeeeeeee"}
    with pytest.raises(Refusal) as excinfo:
        check(local, peer_msg)
    text = str(excinfo.value)
    assert text.startswith("digests.execution")
    assert "differing: ['moe.expert_mlp']" in text
    # ...and WHERE, which is the half a pipeline peer needs: one site differs, one is only theirs.
    assert "differing sites: ['*']" in text
    assert "placed on the peer only: ['engine_prefill']" in text


# complete model coverage


def _stage(ops: dict, precision: dict | None = None, **over):
    """A peer holding only ``ops``. Its whole-model execution digest is its own and differs from
    every other stage's, which is the situation the rule exists for."""
    return _model(
        per_op=ops,
        per_op_precision={op: "f" * 64 for op in ops} if precision is None else precision,
        execution="stage:" + "+".join(sorted(ops)),
        **over,
    )


def test_two_stages_that_cover_the_same_ops_are_compared_by_the_whole_digest():
    """The condition is COVERAGE, not a flag: equal op sets take the equality path, and a peer
    cannot ask for the weaker rule."""
    ops = {"mm": "a" * 64, "moe.expert_mlp": "b" * 64}
    receipt = check(_stage(ops), handshake(_stage(ops)))
    assert receipt["execution"]["rule"] == "whole"
    assert receipt["execution"]["per_op"] == {"compared": 2, "here_only": [], "peer_only": []}


def test_missing_operator_at_pp_one_never_weakens_comparison():
    here = _stage({"mm": "a" * 64, "moe.expert_mlp": "b" * 64})
    peer = _stage({"mm": "a" * 64})
    with pytest.raises(Refusal, match="complete model coverage"):
        check(here, handshake(peer))


def test_identical_digest_does_not_hide_missing_operator():
    here = _stage({"mm": "a" * 64, "moe.expert_mlp": "b" * 64})
    message = handshake(here)
    del message["per_op"]["moe.expert_mlp"]
    with pytest.raises(Refusal, match="moe.expert_mlp"):
        check(here, message)


def test_precision_coverage_is_complete():
    here = _stage({"mm": "a" * 64})
    message = handshake(here)
    message["per_op_precision"] = {}
    with pytest.raises(Refusal, match="per_op_precision"):
        check(here, message)


def test_a_peer_that_reports_no_per_op_breakdown_refuses():
    """Under the stage rule the breakdown IS the evidence, so a peer that omitted it has stamped
    nothing to compare rather than agreed."""
    here = _stage({"mm": "a" * 64, "norms.rms.pre_attn": "b" * 64})
    peer_msg = handshake(_stage({"mm": "a" * 64}))
    peer_msg["per_op"] = {}
    with pytest.raises(Refusal, match=r"digests\.execution\.per_op: .*complete model coverage"):
        check(here, peer_msg)


def test_capture_receipt_reads_the_live_census_without_comparing_host_regimes():
    census = {"regime": "full", "captures": 8, "replay_preps": 0}
    model = _model(capture_facts=lambda: dict(census))
    before = handshake(model)
    census["replay_preps"] = 3
    after = handshake(model)
    assert before["capture"]["replay_preps"] == 0
    assert after["capture"]["replay_preps"] == 3
    assert before["digests"] == after["digests"]
    assert check(model, handshake(_model()))["scoring"] == "contracted"


def test_score_temperature_is_compared_and_changes_scoring_digest():
    local = _model()
    before = handshake(local)
    state_of(local).score_temperature = 0.7
    after = handshake(local)
    assert before["digests"]["scoring"] != after["digests"]["scoring"]
    assert before["digests"]["execution"] == after["digests"]["execution"]
    with pytest.raises(Refusal, match="score_temperature"):
        check(local, before)
    check(local, after)


def test_temperature_dispatch_policy_is_part_of_peer_agreement(monkeypatch):
    from isoexec.ops.logprobs.logprobs_sm90 import integration

    model = _model()
    peer = handshake(model)
    monkeypatch.setattr(integration, "TEMPERATURE_FUSION_POLICY", "different-rounding-schedule")
    with pytest.raises(Refusal, match="scoring"):
        check(model, peer)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_score_temperature_refuses(temperature):
    model = _model()
    state_of(model).score_temperature = temperature
    with pytest.raises(Refusal, match="score_temperature"):
        handshake(model)


def test_without_logprobs_still_requires_other_kernels(monkeypatch):
    from isoexec.checks import engagement as eng
    from isoexec.checks.handshake import check_engagement
    from isoexec.tests.incumbent.bindings import OpBinding, OpTable

    calls = {"mm": 1, "logprobs.log_softmax": 0}
    table = OpTable({
        "mm": OpBinding(lambda: None, "cublaslt_pinned"),
        "logprobs.log_softmax": OpBinding(lambda: None, "sm90_online_leaf8_v1"),
    })
    monkeypatch.setattr(eng, "CENSUS", {
        ("mm", "cublaslt_pinned"): lambda: {"served": calls["mm"]},
        ("logprobs.log_softmax", "sm90_online_leaf8_v1"): lambda: {"served": calls["logprobs.log_softmax"]},
    })
    model = _model(reached=frozenset(calls))
    from isoexec.tests.incumbent.checks import records_from_table
    table = records_from_table(table)
    result = check_engagement(model, table, side="engine", logprobs_requested=False)
    assert result["logprobs.log_softmax:sm90_online_leaf8_v1"]["owed"] is False
    with pytest.raises(Refusal, match="logprobs.log_softmax"):
        check_engagement(model, table, side="engine", logprobs_requested=True)
    calls["logprobs.log_softmax"] = 1
    check_engagement(model, table, side="engine", logprobs_requested=True)
    calls["mm"] = 0
    with pytest.raises(Refusal, match="engagement.mm"):
        check_engagement(model, table, side="engine", logprobs_requested=False)


def test_peer_execution_receipt_survives_message_reuse():
    local = _model()
    peer = handshake(_model(host="vllm"))
    check(local, peer)
    peer["digests"]["execution"] = "changed after the exchange"
    assert state_of(local).peer_handshake["digests"]["execution"] == "e" * 64
