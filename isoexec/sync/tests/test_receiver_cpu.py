from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.checks.weights import WeightDigest
from isoexec.sync.receiver import WeightUpdate


class ReceiverFixture(torch.nn.Module):
    """Explicit metadata carried by these intentionally small V1 fixtures."""

    cfg: Any
    shard_plan: dict[str, Any]
    shard_report: dict[str, Any]
    a: torch.Tensor
    b: torch.Tensor
    emitted_parameter_names: Callable[[], tuple[str, ...]]


def _model():
    model = ReceiverFixture()
    model.a = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16, device="cpu"))
    model.cfg = SimpleNamespace(tied_head=False)
    model.shard_plan = {
        "a": SimpleNamespace(
            ep_local=True,
            sharded=True,
            full_shape=(2, 4),
            dtype="bf16",
            slice=lambda tensor: tensor[:, 2:],
        )
    }
    return model


def _digest(payload):
    digest = WeightDigest()
    for name, tensor in payload:
        digest.update(name, tensor)
    return digest.hexdigest()


def test_full_broadcast_verifies_the_local_applied_shard(monkeypatch):
    from isoexec.ops import moe

    refreshes = []
    monkeypatch.setattr(moe, "bump_sync_epoch", lambda: refreshes.append(1))
    model = _model()
    full = torch.arange(8, dtype=torch.bfloat16, device="cpu").reshape(2, 4)
    payload = [("a", full)]
    update = WeightUpdate(model, version="run:1", layout="full")
    update.apply(payload)
    receipt = update.finish(_digest(payload), refresh=False)
    assert torch.equal(model.a, full[:, 2:])
    assert receipt["source_sha256"] != receipt["applied_sha256"]
    assert receipt["applied_sha256"] == _digest([("a", model.a)])
    assert receipt["source_bytes"] == 16
    assert receipt["applied_bytes"] == 8
    assert receipt["buckets"] == 1
    assert refreshes == []
    update.verify_after_wake()
    update.verify_after_wake()
    assert refreshes == [1]


def test_post_wake_corruption_refuses_before_refresh(monkeypatch):
    from isoexec.ops.moe.moe_sm90 import param_storage

    refreshes = []
    monkeypatch.setattr(param_storage, "bump_sync_epoch", lambda: refreshes.append(1))
    model = _model()
    payload = [("a", torch.ones((2, 2), dtype=torch.bfloat16, device="cpu"))]
    update = WeightUpdate(model, version="run:1")
    update.apply(payload)
    update.finish(_digest(payload), refresh=False)
    with torch.no_grad():
        model.a.zero_()
    with pytest.raises(Refusal, match="applied tensor"):
        update.verify_after_wake()
    assert refreshes == []
    with pytest.raises(Refusal, match="not complete and verified"):
        update.receipt()


def test_full_source_accounts_for_unheld_experts_without_loading_them():
    model = _model()
    model.shard_plan["other_expert"] = SimpleNamespace(ep_local=False, full_shape=(2, 4), dtype="bf16")
    full = torch.ones((2, 4), dtype=torch.bfloat16, device="cpu")
    payload = [("a", full), ("other_expert", full)]
    update = WeightUpdate(model, version="run:1", layout="full")
    update.apply(payload)
    receipt = update.finish(_digest(payload), refresh=False)
    assert receipt["updated"] == 1
    assert update.seen == {"a", "other_expert"}
    assert update.applied_names == {"a"}
    update.verify_after_wake()


def test_meta_payload_is_named_and_refused_before_hashing():
    model = _model()
    update = WeightUpdate(model, version="run:1")
    with pytest.raises(Refusal, match="a: weight update cannot contain meta"):
        update.apply([("a", torch.empty((2, 2), dtype=torch.bfloat16, device="meta"))])
    assert model.a.count_nonzero().item() == 0


def test_local_update_hashes_only_destination_once(monkeypatch):
    model = _model()
    payload = [("a", torch.ones((2, 2), dtype=torch.bfloat16, device="cpu"))]
    digest = _digest(payload)
    hashed = []
    original = WeightDigest.update

    def record(self, name, tensor):
        hashed.append((name, tensor.data_ptr()))
        return original(self, name, tensor)

    monkeypatch.setattr(WeightDigest, "update", record)
    update = WeightUpdate(model, version="run:1")
    update.apply(payload, expected_digest=digest)
    update.finish(digest, refresh=False)
    assert hashed == [("a", model.a.data_ptr())]


def test_local_corruption_never_publishes_or_refreshes(monkeypatch):
    from isoexec.ops.moe.moe_sm90 import param_storage

    refreshes = []
    monkeypatch.setattr(param_storage, "bump_sync_epoch", lambda: refreshes.append(1))
    model = _model()
    update = WeightUpdate(model, version="run:1")
    payload = [("a", torch.ones((2, 2), dtype=torch.bfloat16, device="cpu"))]
    with pytest.raises(Refusal, match="applied bytes differ"):
        update.apply(payload, expected_digest="0" * 64)
    assert update.failed
    with pytest.raises(Refusal, match="not complete and verified"):
        update.receipt()
    with pytest.raises(Refusal, match="failed or complete"):
        update.finish(_digest(payload))
    assert refreshes == []


@pytest.mark.parametrize("layout", ["local", "full"])
def test_destination_traversal_is_independent_of_bucket_count(monkeypatch, layout):
    model = _model()
    model.b = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16, device="cpu"))
    model.shard_plan["b"] = model.shard_plan["a"]
    calls = []
    for method in ("named_parameters", "named_buffers"):
        original = getattr(model, method)

        def counted(*args, _original=original, _method=method, **kwargs):
            calls.append(_method)
            return _original(*args, **kwargs)

        monkeypatch.setattr(model, method, counted)
    update = WeightUpdate(model, version="run:1", layout=layout)
    calls.clear()
    shape = (2, 4) if layout == "full" else (2, 2)
    payload = [(name, torch.ones(shape, dtype=torch.bfloat16, device="cpu")) for name in ("a", "b")]
    for item in payload:
        update.apply([item], expected_digest=_digest([item]))
    assert calls == []
    update.finish(_digest(payload), refresh=False)
    assert calls == ["named_parameters", "named_buffers"]
    assert update._held == {} and update._buffers == {}


@pytest.mark.parametrize("replace_parameter", [False, True])
def test_destination_replacement_during_update_refuses_publication(replace_parameter):
    model = _model()
    payload = [("a", torch.ones((2, 2), dtype=torch.bfloat16, device="cpu"))]
    update = WeightUpdate(model, version="run:1")
    update.apply(payload)
    replacement = torch.zeros((2, 2), dtype=torch.bfloat16, device="cpu")
    if replace_parameter:
        model.a = torch.nn.Parameter(replacement)
    else:
        model.a.data = replacement
    with pytest.raises(Refusal, match="a: parameter or storage changed during update"):
        update.finish(_digest(payload), refresh=False)
    assert update._held == {}
    # A new session resolves the replacement instead of reusing old aliases.
    next_update = WeightUpdate(model, version="run:2")
    next_update.apply(payload)
    next_update.finish(_digest(payload), refresh=False)
    assert torch.equal(model.a, payload[0][1])


def test_post_wake_resolves_replaced_parameter():
    model = _model()
    payload = [("a", torch.ones((2, 2), dtype=torch.bfloat16, device="cpu"))]
    update = WeightUpdate(model, version="run:1")
    update.apply(payload)
    update.finish(_digest(payload), refresh=False)
    model.a = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16, device="cpu"))
    with pytest.raises(Refusal, match="applied tensor"):
        update.verify_after_wake()


# ---- pipeline stages: a whole-model stream reaches a stage that holds only its own rows -------------------


def _stage_model(rows=(0, 2), pre=True, post=False, n_rows=4):
    from isoexec.schema import Attn, Mlp, ModelConfig

    row = (Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0), Mlp(intermediate_size=16))
    model = ReceiverFixture()
    model.lm = torch.nn.Module()
    model.lm.layers = torch.nn.ModuleDict()
    for index in range(*rows):
        leaf = torch.nn.Module()
        leaf.a = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16, device="cpu"))
        model.lm.layers[str(index)] = leaf
    model.cfg = ModelConfig(model_id="tiny", hidden=32, vocab=128, padded_vocab=128, layers=(row,) * n_rows)
    model.shard_report = {"stage_rows": {"rows": list(rows), "pre": pre, "post": post}}
    names = [f"lm.layers.{index}.a" for index in range(*rows)]
    model.shard_plan = {
        name: SimpleNamespace(ep_local=True, sharded=True, full_shape=(2, 4), dtype="bf16", slice=lambda tensor: tensor[:, 2:])
        for name in names
    }
    return model, names


def _whole_stream(width: int):
    torch.manual_seed(7)
    names = [f"lm.layers.{index}.a" for index in range(4)] + ["lm.final_norm.weight"]
    return [(name, torch.randn((2, width)).to(torch.bfloat16)) for name in names]


@pytest.mark.parametrize("layout,width", [("local", 2), ("full", 4)])
def test_a_pipeline_stage_applies_its_rows_and_digests_the_whole_stream(monkeypatch, layout, width):
    model, mine = _stage_model()
    payload = _whole_stream(width)
    update = WeightUpdate(model, version="run:1", layout=layout)
    update.apply(payload[:2])  # buckets cut the stream anywhere, also across the stage boundary
    update.apply(payload[2:])
    receipt = update.finish(_digest(payload), refresh=False)
    assert receipt["source_sha256"] == _digest(payload), "the stage must attest the stream the sender digested"
    assert receipt["updated"] == 2 and receipt["other_stage_tensors"] == 3
    assert update.applied_names == set(mine)
    held = dict(model.named_parameters())
    for name, tensor in payload[:2]:
        assert torch.equal(held[name], tensor if layout == "local" else tensor[:, 2:])
    assert receipt["applied_sha256"] == _digest([(name, held[name]) for name in mine])
    assert receipt["source_bytes"] == sum(t.numel() * t.element_size() for _, t in payload)


def test_a_stage_still_refuses_a_name_that_no_stage_holds():
    model, _ = _stage_model()
    update = WeightUpdate(model, version="run:1")
    with pytest.raises(Refusal, match="names no parameter"):
        update.apply([("bogus.weight", torch.zeros((2, 2), dtype=torch.bfloat16))])


def test_a_stage_detects_a_stream_that_lost_another_stages_tensor():
    model, _ = _stage_model()
    payload = _whole_stream(2)
    update = WeightUpdate(model, version="run:1")
    update.apply(payload[:-1])  # the other stage's final norm never arrived
    with pytest.raises(Refusal, match="completed stream differs"):
        update.finish(_digest(payload), refresh=False)


def test_an_unstaged_model_keeps_refusing_rows_it_does_not_hold():
    model, _ = _stage_model()
    del model.shard_report
    update = WeightUpdate(model, version="run:1")
    with pytest.raises(Refusal, match="names no parameter"):
        update.apply(_whole_stream(2))
