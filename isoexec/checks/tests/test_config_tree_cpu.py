"""L0 (CPU) -- check 1 from a component tree: what the model IS, hashed, and why it does not move.

The old config digest hashed the INPUT to construction. This one hashes what construction produced
-- every component's ``facts()``, every registered tensor's shape, held dtype and shard rule, the
ties and the synced buffers -- so a head count or an epsilon the constructor got wrong is a
difference two peers can see even when they read the same ``config.json``.

The claim that makes it usable is placement independence: the two peers of a handshake legitimately
run different placements, so a digest that moved with TP or PP would refuse every qualified pair.
:func:`test_the_digest_is_one_hex_across_tp_and_pp` is that claim, swept; the two tests after it are
the other half -- what DOES move the document, and therefore why the snapshot is taken before it.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable as ReferenceOpTable

import pytest

from isoexec.checks.config import (
    ConfigSnapshot,
    PlacedBeforeSnapshot,
    UnhashableFact,
    component_facts,
    config_document,
    config_snapshot,
    tree_config_digest,
)
from isoexec.nn import place

from . import _trees as T

#: ``(tp, pp)``, the sweep the placement-independence claim is made over.
DEGREES = [(tp, pp) for tp in (1, 2, 4, 8) for pp in (1, 2)]


def test_the_document_is_the_four_parts_and_nothing_else():
    doc = config_document(T.qwen_model())
    assert set(doc) == {"facts", "inventory", "ties", "buffers"}
    # Every component of the tree contributes its facts, keyed by the FQN named_modules() gives it.
    assert doc["facts"]["lm.layers.0.mixer"]["kind"] == "gdn"
    assert doc["facts"]["lm.layers.0.mlp"]["num_experts"] == 8
    assert doc["facts"]["lm.embed"]["vocab"] == 2048
    # An inventory row is the registration read back: FQN, full logical shape, held dtype, and the
    # ShardAxis spelled out field by field rather than as a repr.
    row = next(r for r in doc["inventory"] if r[0] == "lm.layers.0.mixer.k")
    assert row == ["lm.layers.0.mixer.k", [128, 256], "bf16", "col", 0, 1, 4, None, "none"]
    assert len(doc["inventory"]) == 209


def test_the_mtp_row_is_in_the_document_although_nothing_executes_it():
    """The one place this document deliberately covers more of the tree than the execution digest.

    Qwen3.5's MTP row is an unexecuted subtree: ``place`` skips it, ``resolved_ops`` reports no site
    for it, and it contributes nothing to ``digests.execution``. Its parameters are nonetheless
    loaded, sharded and synced, so a peer that built that row from a different hidden size is
    holding different weights under the same logical names -- which is a config difference, and
    belongs to the check that compares configs.
    """
    doc = config_document(T.qwen_model())
    assert [r[0] for r in doc["inventory"] if r[0].startswith("mtp.")]
    assert any(site.startswith("mtp.") for site in doc["facts"])
    # ...and the execution records do NOT name it, which is what makes the two coverages a choice.
    from isoexec.checks.execution import records_from_tree

    model = T.qwen_model()
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    records = records_from_tree(model)
    # The point is that the config document covers MORE of the tree than the execution records do.
    # An empty record list makes that trivially and misleadingly true.
    assert records, "the placed tree produced no execution records; the contrast has no subject"
    assert not any(record.site.startswith("mtp.") for record in records)


@pytest.mark.parametrize("tp,pp", DEGREES)
def test_the_digest_is_one_hex_across_tp_and_pp(tp, pp):
    """THE requirement, swept: the same model hashes to one value at every placement.

    Each leg hashes the tree a host at ``(tp, pp)`` builds -- which is where the handshake's value
    comes from, because the snapshot is taken before placement -- and then hashes it AGAIN with the
    placement actually applied, so the claim is not merely that this function ignores its argument.

    The applied leg is the decoder ROWS. ``place`` over a whole model at TP>1 is refused today by
    ``ops/reference.py``, whose plain-torch impls expose no keyword-only seam parameter for the
    shared expert's fc2 reduction or for the head's vocab-parallel log-softmax; that is the
    reference composition's gap and belongs to its owner. The rows are where the sharded geometry
    actually is -- every projection, every norm, every mixture -- so they are what the sweep places.
    """
    one_hex = {tree_config_digest(T.mimo_model())}
    model = T.mimo_model()
    place(model.lm.layers, T.placement(tp=tp, pp=pp), prefix="lm.layers", op_table=ReferenceOpTable(mode="reference"))
    one_hex.add(tree_config_digest(model))
    assert one_hex == {"6d1840c4b076b9aeedaca2cbe0a0247405a45a998c2056505a1798d7a49c890c"}


@pytest.mark.parametrize("tp,pp", DEGREES)
def test_the_hybrid_mixers_hash_the_same_at_every_degree_too(tp, pp):
    """The same sweep on the shipped Qwen3.5-35B-A3B geometry: 40 rows, GDN and softmax alike.

    The REAL ``config.json`` rather than the tiny synthetic one, because the tiny model has four GDN
    key heads and a GDN row has no gather seam -- TP=8 is refused there on geometry, and a sweep
    that stopped at TP=4 would not be a sweep over the degree the fleet runs.
    """
    base = tree_config_digest(T.qwen_model(real=True))
    model = T.qwen_model(real=True)
    for index, row in enumerate(model.lm.layers):
        place(row.mixer, T.placement(tp=tp, pp=pp), prefix=f"lm.layers.{index}.mixer", op_table=ReferenceOpTable(mode="reference"))
    assert tree_config_digest(model) == base == "481c0b48e2d9bf399b135f951cf04cd0e23a0a53f643d9b9ec74b2733ba042a1"


# -- what DOES move the document, which is what the snapshot is taken before ----------------------


def test_expert_pruning_moves_the_document():
    """``MoE.apply_placement`` unregisters the experts another EP rank owns, so a tree placed at
    EP=2 states half the expert rows. Two peers at different EP would then disagree about a config
    neither of them got wrong -- which is the whole reason the snapshot precedes placement."""
    whole = T.qwen_model()
    pruned = T.qwen_model()
    place(pruned, T.placement(ep=2), op_table=ReferenceOpTable(mode="reference"))
    assert tree_config_digest(pruned) != tree_config_digest(whole)
    assert len(config_document(pruned)["inventory"]) < len(config_document(whole)["inventory"])


def test_a_pipeline_slice_moves_the_document():
    """The second way membership shrinks, and the one with no witness on the tree: a stage that
    holds four rows and a stage that holds two are the same model, and nothing in the sliced tree
    records what was left out."""
    whole = T.qwen_model()
    stage = T.qwen_model()
    del stage.lm.layers[2:]
    assert tree_config_digest(stage) != tree_config_digest(whole)


def test_the_snapshot_refuses_a_tree_placement_has_already_reached():
    """The guard that makes "before placement" a check rather than a comment."""
    model = T.qwen_model()
    place(model, T.placement(), op_table=ReferenceOpTable(mode="reference"))
    with pytest.raises(PlacedBeforeSnapshot) as exc:
        config_snapshot(model)
    text = str(exc.value)
    assert text.startswith("digests.config:")
    assert "has already been placed" in text and "before nn.place()" in text


def test_the_snapshot_carries_the_digest_and_its_two_counts():
    snapshot = config_snapshot(T.qwen_model())
    assert isinstance(snapshot, ConfigSnapshot)
    assert snapshot.digest == tree_config_digest(T.qwen_model()) and len(snapshot.digest) == 64
    assert (snapshot.components, snapshot.tensors) == (28, 209)


# -- what the digest must NOTICE -------------------------------------------------------------------


def test_a_changed_fact_rotates_the_digest():
    """An epsilon has no checkpoint witness: no tensor changes when it does, and the old config
    hash could only see it because it hashed the config object. This one sees it on the model."""
    before = T.qwen_model()
    after = T.qwen_model()
    after.lm.layers[0].pre_attn_norm.eps = 1e-5
    assert tree_config_digest(after) != tree_config_digest(before)
    assert component_facts(after)["lm.layers.0.pre_attn_norm"]["eps"] == 1e-5


def test_a_changed_shard_rule_rotates_the_digest():
    """The rows carry the ``ShardAxis`` field by field, so a rule change is visible even when every
    shape and dtype is untouched."""
    from isoexec.schema import replicated

    before = config_document(T.qwen_model())
    after = T.qwen_model()
    after.lm.embed.tensor_axes = lambda: {"weight": replicated()}
    assert config_document(after) != before


def test_a_tie_is_in_the_document_and_rotates_the_digest():
    """A tie is ONE ``nn.Parameter`` under two logical names, and exactly one owner emits it. Neither
    shipped experimental folder ties its head, so the case is made by flipping the checkpoint's own
    ``tie_word_embeddings`` -- an untied model and a tied one are different models, and the weight
    sync that fills them moves a different number of tensors."""
    import copy

    from isoexec.models.qwen3_5_35b_a3b import Model
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf

    plain = copy.deepcopy(T.qwen_hf())
    # A tied head beside an MTP row is refused by the importer (the MTP row reads the embedding as a
    # declared replica, so a tied head would make the owner of the tie ambiguous), so both sides of
    # this comparison drop the MTP row and differ in the tie alone.
    plain["text_config"]["mtp_num_hidden_layers"] = 0
    hf = copy.deepcopy(plain)
    hf["tie_word_embeddings"] = True
    untied = Model(import_hf(plain), device="meta")
    tied = Model(import_hf(hf), device="meta")
    assert config_document(untied)["ties"] == []
    assert config_document(tied)["ties"] == [["lm.embed.weight", ["lm.head.weight"], "first"]]
    assert tree_config_digest(tied) != tree_config_digest(untied)


def test_a_synced_buffer_is_in_the_document_and_rotates_the_digest():
    """A buffer a component declares as travelling with the weights carries a logical name, a shape,
    a held dtype and a shard rule exactly as a parameter does, so it is a row of the same kind."""
    import torch

    from isoexec.schema import replicated

    before = tree_config_digest(T.qwen_model())
    model = T.qwen_model()
    model.lm.final_norm.register_buffer("scale", torch.zeros(4, dtype=torch.bfloat16, device="meta"))
    model.lm.final_norm.synced_buffers = lambda: {"scale": replicated()}
    doc = config_document(model)
    assert doc["buffers"] == [["lm.final_norm.scale", [4], "bf16", "replicated", None, 1, None, None, "none"]]
    assert tree_config_digest(model) != before


def test_a_fact_with_no_canonical_json_form_refuses_naming_the_component():
    model = T.qwen_model()
    model.lm.final_norm.facts = lambda: {"kind": "rms_norm", "eps": object()}
    with pytest.raises(UnhashableFact) as exc:
        config_document(model)
    text = str(exc.value)
    assert text.startswith("digests.config: lm.final_norm.facts().eps holds")
    assert "must be plain data" in text


def test_the_config_object_digest_is_untouched():
    """The five folders that still build an ``OpTable`` hash the config object they were handed, and
    this step moved nothing for them."""
    import dataclasses

    from isoexec.checks.config import config_digest
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.schema.digest import config_digest as schema_digest

    cfg = tiny_configs()["tiny_moe"]
    assert config_digest(cfg) == schema_digest(cfg)
    assert config_digest(cfg) != config_digest(dataclasses.replace(cfg, model_id=cfg.model_id + "x"))
