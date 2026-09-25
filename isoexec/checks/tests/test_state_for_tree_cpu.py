"""L0 (CPU) -- the handshake over a PLACED COMPONENT TREE: install, message, comparison, refusals.

Step C's deliverable in one file. ``state_for`` takes two forms and exactly one per call: the
``cfg=``/``table=`` form the five incumbent folders still install through, and the
``model=``/``config=`` form a folder that composes ``isoexec.nn`` installs through. This file is the
second one, end to end -- a real model is constructed, placed, installed, stamped, and compared
against a peer -- because the only thing that can answer "does a ported folder produce a complete
handshake" is a ported folder.

The two experimental folders are both exercised. They are not the same case: Qwen3.5-35B-A3B is a
hybrid GDN/attention mixture with an MTP row the document covers and the records do not, and
MiMo-7B is a dense softmax decoder. A rule that only worked on one of them would be a rule about
that one.
"""

from __future__ import annotations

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
    assert message["schema_version"] == SCHEMA_VERSION == "6"
    assert set(message) == {
        "schema_version",
        "digests",
        "per_op",
        "per_op_precision",
        "per_site",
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


# -- the two install forms, and everything between them --------------------------------------------


def test_the_table_form_still_installs_unchanged():
    from isoexec.checks.handshake import state_of
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.models.qwen3_5_35b_a3b.config import precision_for
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    from isoexec.schema import region_ids_used

    cfg = tiny_configs()["tiny_moe"]
    model = type("M", (), {})()
    state = attach(
        model,
        state_for(
            **HOST,
            cfg=cfg,
            table=trainer_op_table(cfg),
            precision=precision_for(cfg, "bf16_triton"),
            scoring="contracted",
            placement=T.placement(),
        ),
    )
    from isoexec.checks.config import config_digest

    assert state.config == config_digest(cfg)
    assert set(state.per_site) == {"*"}
    reached = state_of(model).reached
    # Both sides fold the same `cfg`, so they shrink together; pin that the fold reached something.
    assert reached, "the state reached no regions; the equality would be over two empty sets"
    assert reached == frozenset(region_ids_used(cfg))


def test_naming_both_forms_refuses():
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs

    model = T.qwen_model()
    place(model, T.placement())
    with pytest.raises(Refusal) as exc:
        state_for(
            **HOST,
            cfg=tiny_configs()["tiny_moe"],
            model=model,
            precision={},
            scoring="contracted",
            placement=T.placement(),
        )
    assert str(exc.value).startswith("state_for: a host installs from a config and an OpTable")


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
    place(model, T.placement())
    with pytest.raises(Refusal) as exc:
        state_for(**HOST, model=model, config="0" * 64, precision={}, scoring="contracted", placement=T.placement())
    text = str(exc.value)
    assert text.startswith("state_for.config:") and "config_snapshot(model) returned, not str" in text

    with pytest.raises(Refusal, match=r"state_for\.config:"):
        state_for(**HOST, model=model, precision={}, scoring="contracted", placement=T.placement())


def test_half_a_table_form_refuses():
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs

    with pytest.raises(Refusal) as exc:
        state_for(
            **HOST, cfg=tiny_configs()["tiny_moe"], precision={}, scoring="contracted", placement=T.placement()
        )
    assert str(exc.value).startswith("state_for: the table form needs both cfg= and table=")


# -- the refusals a host meets AT INSTALL, where it can still do something about them ---------------


def test_a_substituted_op_refuses_at_install():
    """A slot filled with a bare callable records ``provider="test"``. Step B made that visible in
    the fold; this is where the visibility stops the host installing."""
    hf = T.qwen_hf()
    snapshot = config_snapshot(T.qwen_model())
    model = T.qwen_model()
    place(model, T.placement())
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
    place(engine, T.placement(side="engine"))
    with pytest.raises(UnfilledSlot) as exc:
        _install(engine, snapshot, hf, "qwen3_5_35b_a3b", host="vllm")
    text = str(exc.value)
    assert text.startswith("digests.execution: lm.layers.0.mixer.")
    assert "is still unbound and" in text
    assert "attach_core" in text and "a stage nobody has supplied" in text


def test_a_settled_slot_is_admitted_because_it_is_a_statement():
    """The other side of the same rule: a verb beginning "nothing does:" says the configuration
    leaves the slot empty for good, and the site simply runs one op fewer. At TP=1 the shared
    expert's own kernel owns its whole fc2 contraction, so ``shared_row_parallel`` is that case."""
    from isoexec.checks.execution import SETTLED_SLOT
    from isoexec.nn import verify_placed

    trainer, _ = _qwen_peers()
    verbs = [verb for slots in verify_placed(trainer).values() for verb in slots.values()]
    assert verbs and all(verb.startswith(SETTLED_SLOT) for verb in verbs)


# -- the pipeline-stage pair, built out of two real stages ------------------------------------------


def _stage(hf, keep: str):
    """One PP stage of the tiny Qwen model: the rows this stage holds, and no others.

    Slicing is the HOST's, which is why it happens after construction and before placement -- and
    why the config snapshot is taken on the whole model first. Both stages then stamp the same
    ``digests.config`` and differ only in what they execute, which is exactly the situation the
    intersection rule exists for.
    """
    from isoexec.models.qwen3_5_35b_experimental import Model, import_hf

    model = Model(import_hf(hf), device="meta")
    if keep == "first":
        del model.lm.layers[2:]
        del model.lm.final_norm
        del model.lm.head
    else:
        del model.lm.layers[:2]
        del model.lm.embed
    place(model, T.placement())
    return model


def _pp_pair():
    hf = T.qwen_hf()
    snapshot = config_snapshot(T.qwen_model())
    precision = T.precision_of(hf, "qwen3_5_35b_a3b")
    peers = []
    for keep in ("first", "last"):
        model = _stage(hf, keep)
        peers.append(
            attach(
                model,
                state_for(
                    host="megatron",
                    arch="sm90",
                    model=model,
                    config=snapshot,
                    precision=precision,
                    scoring="contracted",
                    placement=T.placement(pp=2),
                    precision_variant="bf16_triton",
                ),
            )
        )
        peers[-1] = model
    return peers


def test_two_pipeline_stages_agree_on_the_config_and_compare_on_the_intersection():
    """The whole rule, on two stages of one model.

    ``digests.config`` is EQUAL, because the snapshot was taken on the whole tree before either
    stage was sliced out of it -- two stages are the same model. ``digests.execution`` cannot be,
    because each stage folds only the ops it holds; so the per-op maps are compared on the ops both
    of them run, and the ops only one side holds are recorded rather than refused.
    """
    first, last = _pp_pair()
    assert handshake(first)["digests"]["config"] == handshake(last)["digests"]["config"]
    assert handshake(first)["digests"]["execution"] != handshake(last)["digests"]["execution"]

    receipt = check(first, handshake(last))
    assert receipt["execution"]["rule"] == "intersection"
    per_op = receipt["execution"]["per_op"]
    assert per_op["compared"] > 0
    assert per_op["here_only"] == ["embed.lookup"]
    assert "logprobs.head" in per_op["peer_only"] and "norms.rms.final" in per_op["peer_only"]
    # Precision is the other half of the execution digest and follows the same rule; both stages
    # were handed the whole model's precision map, so its intersection is the whole of it.
    assert receipt["execution"]["precision"]["here_only"] == []
    # ...and the comparison runs in both directions, which is what ``compare`` does at a seam.
    assert check(last, handshake(first))["execution"]["rule"] == "intersection"


def test_a_stage_that_disagrees_inside_the_intersection_refuses():
    """The rule narrows what is compared; it never weakens the comparison of what is."""
    first, last = _pp_pair()
    message = handshake(last)
    shared = sorted(set(message["per_op"]) & set(handshake(first)["per_op"]))
    message["per_op"] = {**message["per_op"], shared[0]: "f" * 64}
    with pytest.raises(Refusal) as exc:
        check(first, message)
    text = str(exc.value)
    assert text.startswith("digests.execution.per_op:")
    assert f"([{shared[0]!r}])" in text
