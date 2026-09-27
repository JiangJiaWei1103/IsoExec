"""L0 (CPU) -- the handshake over a PLACED COMPONENT TREE: install, message, comparison, refusals.

``state_for`` validates the placed ``model`` against its pre-placement ``config`` snapshot.
A real model is constructed, placed, installed, stamped, and compared against a peer;
the legacy ``cfg``/``table`` call form is explicitly refused.

Two unified model folders are exercised. Qwen3.5-35B-A3B is a
hybrid GDN/attention mixture with an MTP row the document covers and the records do not, and
MiMo-7B is a dense softmax decoder. A rule that only worked on one of them would be a rule about
that one.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable as ReferenceOpTable

import pytest

from isoexec.checks import Refusal
from isoexec.checks.config import config_snapshot
from isoexec.checks.execution import SubstitutedImpl, UnfilledSlot
from isoexec.checks.handshake import (
    SCHEMA_VERSION,
    attach,
    check,
    compare,
    handshake,
    state_for,
)
from isoexec.nn import place

from . import _trees as T

#: ``eager`` on ``sm90`` at every degree 1 is an admitted envelope, and ``arch`` is stated rather
#: than detected so a CPU box does not have to have an opinion about the GPU it is not.
HOST = {"host": "eager", "arch": "sm90"}


def _install(model, snapshot, hf, folder, **over):
    """What a ported host does at the end of install: stamp the state on the model it placed."""
    kwargs = dict(
        **HOST,
        model=model,
        config=snapshot,
        precision=T.precision_of(hf, folder),
        scoring="contracted",
        placement=T.placement(),
        precision_variant="bf16_triton",
    )
    kwargs.update(over)
    return attach(model, state_for(**kwargs))


def _qwen_peers(*, real: bool = False):
    """``(trainer, engine)``, each installed: one model, two sides, the adapter's slots attached."""
    hf = T.qwen_hf(real=real)
    snapshot = config_snapshot(T.qwen_model(real=real))
    trainer, engine = T.placed_pair(T.qwen_model, real=real)
    _install(trainer, snapshot, hf, "qwen3_5_35b_a3b")
    _install(engine, snapshot, hf, "qwen3_5_35b_a3b", host="vllm")
    return trainer, engine


def _mimo_peers():
    hf = T.mimo_hf()
    snapshot = config_snapshot(T.mimo_model())
    trainer, engine = T.placed_pair(T.mimo_model)
    _install(trainer, snapshot, hf, "mimo_7b")
    _install(engine, snapshot, hf, "mimo_7b", host="vllm")
    return trainer, engine


# -- the message a ported folder produces ----------------------------------------------------------


@pytest.mark.parametrize("peers", [_qwen_peers, _mimo_peers], ids=["qwen3_5_35b", "mimo_7b"])
def test_a_ported_folder_produces_a_complete_handshake_message(peers):
    trainer, _ = peers()
    message = handshake(trainer)
    assert message["schema_version"] == SCHEMA_VERSION == "7"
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
    assert all(len(value) == 64 for value in (message["digests"]["config"], message["digests"]["execution"]))
    # The half a table could never state: a digest per SITE, so a mismatch resolves to where. A
    # table has exactly one entry there, ``"*"``; a tree has one per placed component.
    assert len(message["per_site"]) > 1 and len(message["per_op"]) > 0
    assert "lm.layers.0.mixer" in message["per_site"] and "*" not in message["per_site"]
    assert all(len(value) == 64 for value in message["per_op"].values())
    assert set(message["per_op_precision"]) and all(len(v) == 64 for v in message["per_op_precision"].values())


@pytest.mark.parametrize("peers", [_qwen_peers, _mimo_peers], ids=["qwen3_5_35b", "mimo_7b"])
def test_a_trainer_and_an_engine_for_the_same_model_compare_equal(peers):
    """The deliverable. Two sides of one model -- the engine's cache-bearing cores attached by its
    adapter rather than resolved at placement -- agree on the config, the composition and every
    per-op and per-site digest, and the comparison runs in both directions."""
    trainer, engine = peers()
    receipt = compare(trainer, engine)
    assert receipt["PASS"] and receipt["hosts"] == ["eager", "vllm"]
    assert handshake(trainer)["digests"] == handshake(engine)["digests"]
    per_site = handshake(trainer)["per_site"]
    assert per_site, "neither peer reported a per-site breakdown; the agreement is over nothing"
    assert per_site == handshake(engine)["per_site"]
    # Both sides cover the same ops, so the whole-model rule applies: ONE equality over the
    # execution digest, which is what every non-pipeline pair in the fleet gets.
    assert check(trainer, handshake(engine))["execution"]["rule"] == "whole"


def test_the_reached_set_is_the_ops_the_tree_RESOLVED():
    """A table is the whole family's op set and ``region_ids_used(cfg)`` narrowed it by folding the
    config. A tree does not need the fold: the records name the ops this stage actually resolved."""
    from isoexec.checks.execution import records_from_tree
    from isoexec.checks.handshake import state_of

    trainer, _ = _qwen_peers()
    assert state_of(trainer).reached == {record.op for record in records_from_tree(trainer)}
    assert "moe.expert_mlp" in state_of(trainer).reached


def test_the_engagement_floor_is_read_off_the_records():
    """Check 6 is keyed on ``(op, impl)`` pairs, and a record list states them as a table does."""
    from isoexec.checks import engagement as eng
    from isoexec.checks.execution import records_from_tree

    trainer, _ = _qwen_peers()
    pairs = eng.bound_impls(records_from_tree(trainer))
    assert ("gdn.core", "ref.gdn_recurrent") in pairs
    # No shipped census keys on a plain-torch reference impl, so the floor is empty and says so.
    assert eng.baseline(records_from_tree(trainer)) == {}


# -- installation refusals -----------------------------------------------------------------------


def test_legacy_table_install_is_not_a_production_api():
    with pytest.raises(TypeError, match="unexpected keyword argument 'cfg'"):
        state_for(**HOST, cfg=object(), table=object(), precision={}, scoring="contracted")


def test_a_snapshot_with_no_model_refuses():
    with pytest.raises(Refusal) as exc:
        state_for(
            **HOST,
            config=config_snapshot(T.qwen_model()),
            precision={},
            scoring="contracted",
            placement=T.placement(),
        )
    assert str(exc.value).startswith("state_for.model:")


def test_a_model_with_no_snapshot_refuses_and_says_what_the_type_is_for():
    """A bare hex string is refused on purpose: the TYPE is the guarantee that the document was
    captured before placement could prune the tree, and a string cannot carry it."""
    model = T.qwen_model()
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    with pytest.raises(Refusal) as exc:
        state_for(**HOST, model=model, config="0" * 64, precision={}, scoring="contracted", placement=T.placement())
    text = str(exc.value)
    assert text.startswith("state_for.config:") and "ConfigSnapshot taken before placement" in text

    with pytest.raises(Refusal, match=r"state_for\.config:"):
        state_for(**HOST, model=model, precision={}, scoring="contracted", placement=T.placement())


# -- the refusals a host meets AT INSTALL, where it can still do something about them ---------------


def test_a_substituted_op_refuses_at_install():
    """A slot filled with a bare callable records ``provider="test"``. The fold refuses it; this is where the visibility stops the host installing."""
    hf = T.qwen_hf()
    snapshot = config_snapshot(T.qwen_model())
    model = T.qwen_model()
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    model.lm.layers[3].mixer.slots.core = lambda *a, **k: None
    with pytest.raises(SubstitutedImpl) as exc:
        _install(model, snapshot, hf, "qwen3_5_35b_a3b")
    text = str(exc.value)
    assert text.startswith("digests.execution: lm.layers.3.mixer:")
    assert "'test'" in text and "a substitution is never a production composition" in text


def test_a_slot_still_owing_a_verb_refuses_at_install():
    """An engine model is not a composition until its adapter has attached the cache-bearing cores.
    A state stamped before that claims this peer runs an op it cannot call."""
    hf = T.qwen_hf()
    snapshot = config_snapshot(T.qwen_model())
    engine = T.qwen_model()
    place(engine, T.placement(side="engine"), op_table=ReferenceOpTable(mode="reference"))
    with pytest.raises(UnfilledSlot) as exc:
        _install(engine, snapshot, hf, "qwen3_5_35b_a3b", host="vllm")
    text = str(exc.value)
    assert text.startswith("digests.execution: lm.layers.0.mixer.")
    assert "is still unbound and" in text
    assert "attach_core" in text and "complete required runtime attachments" in text


def test_a_settled_slot_is_admitted_because_it_is_a_statement():
    """The other side of the same rule: a verb beginning "nothing does:" says the configuration
    leaves the slot empty for good, and the site simply runs one op fewer. At TP=1 the shared
    expert's own kernel owns its whole fc2 contraction, so ``shared_row_parallel`` is that case."""
    from isoexec.nn import verify_placed

    trainer, _ = _qwen_peers()
    verbs = [verb for slots in verify_placed(trainer).values() for verb in slots.values()]
    assert verbs and not any(verify_placed(trainer, required_only=True).values())


def test_missing_component_refuses_even_at_pp_one():
    model = T.qwen_model()
    snapshot = config_snapshot(model)
    del model.lm.final_norm
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    with pytest.raises(Refusal, match="component sites differ.*final_norm"):
        state_for(**HOST, model=model, config=snapshot, precision={}, scoring="contracted", placement=T.placement())


def test_pipeline_requires_a_live_complete_census():
    model = T.qwen_model()
    snapshot = config_snapshot(model)
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    with pytest.raises(Refusal, match="digests.execution.coverage"):
        state_for(host="megatron", arch="sm90", model=model, config=snapshot, precision={},
                  scoring="contracted", placement=T.placement(pp=2))


def test_successful_admission_freezes_the_bindings_it_certifies():
    from isoexec.nn._slots import SlotError

    trainer, _ = _qwen_peers()
    norm = trainer.lm.final_norm
    assert norm.slots.frozen
    with pytest.raises(SlotError, match="finalized"):
        norm.slots.norm = norm.slots.resolved()["norm"]
