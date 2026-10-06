"""CPU checks of SGLang weight-update accounting and sender receipt propagation."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from isoexec import api
from isoexec.sync.receiver import WeightUpdate
from isoexec.runtimes.sglang.weights import (
    SENTINEL_SHA,
    SENTINEL_VERSION,
    WeightUpdateRefused,
    checksum,
    direct_loader,
    engine_param_name,
    logical_name,
    split_sentinels,
    stamp,
)


class _Core(nn.Module):
    a: nn.Parameter
    b: nn.Parameter
    shard_plan: dict[str, SimpleNamespace]
    cfg: SimpleNamespace


class _Model(nn.Module):
    """Wrapper-shaped loader fixture with a shard plan, canonical parameters and tie metadata. All
    held tensors are EP-local at TP=1/EP=1.
    """

    _isoexec_applied_weights: dict[str, object]
    _isoexec_stream_update: WeightUpdate

    def __init__(self):
        super().__init__()
        self.core_model = _Core()
        self.core_model.a = nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
        self.core_model.b = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        self.core_model.shard_plan = {n: SimpleNamespace(ep_local=True) for n in ("a", "b")}
        self.core_model.cfg = SimpleNamespace(tied_head=False)
        self.weight_version = "init"
        self.hook_calls = []
        from isoexec.checks.handshake import (
            CheckState,
            attach,
        )
        from isoexec.checks.toolchain import (
            toolchain_fingerprint,
        )
        from isoexec.checks.topology import Topology

        attach(
            self,
            CheckState(
                host="sglang",
                config="c" * 64,
                execution="e" * 64,
                toolchain=toolchain_fingerprint(host="sglang"),
                topology=Topology(host="sglang", arch="cpu", tp=1, ep=1, etp=1, pp=1, cp=1, dp=1),
                scoring="contracted",
                weight_version="init",
            ),
        )

    def on_weights_updated(self, version, names):
        self.hook_calls.append((version, sorted(names)))


def _payload():
    return [("a", torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)), ("b", torch.ones(4, dtype=torch.bfloat16))]


def test_name_normalisation_is_both_ways():
    assert logical_name("core_model.lm.layers.3.mixer.q") == "lm.layers.3.mixer.q"
    assert logical_name("unimodel.lm.layers.3.mixer.q") == "lm.layers.3.mixer.q"
    assert logical_name("module.unimodel.lm.layers.3.mixer.q") == "lm.layers.3.mixer.q"
    assert logical_name("module.lm.layers.3.mixer.q") == "lm.layers.3.mixer.q"
    assert logical_name("lm.layers.3.mixer.q") == "lm.layers.3.mixer.q"
    assert engine_param_name("lm.head") == engine_param_name("core_model.lm.head") == "core_model.lm.head"


def test_checksum_is_order_independent_and_content_sensitive():
    p = _payload()
    assert checksum(p) == checksum(list(reversed(p)))
    assert checksum(p) == checksum([(engine_param_name(n), t) for n, t in p])
    q = [(n, t.clone()) for n, t in p]
    q[0][1].view(-1)[0] += 1
    assert checksum(p) != checksum(q)


def test_stamp_then_split_round_trips():
    stamped = stamp(_payload(), "v7")
    names = [n for n, _ in stamped]
    assert names[-2:] == [SENTINEL_VERSION, SENTINEL_SHA]
    payload, version, sha, message = split_sentinels(stamped)
    assert version == "v7" and sha == checksum(_payload()) and message is None
    assert [n for n, _ in payload] == ["core_model.a", "core_model.b"]


def test_the_senders_check_message_rides_the_payload():
    """M6.2/M6.3: this host's model lives in the scheduler SUBPROCESS, so the payload is the only
    channel the trainer has to the process that resolved the engine's table. The message is a third
    sentinel; the digest does not cover it (it is not weight bytes) and the loader judges it first."""
    from isoexec.checks.weights import SENTINEL_HANDSHAKE

    msg = {"schema_version": "4", "digests": {"config": "c", "execution": "e", "weights": None}}
    stamped = stamp(_payload(), "v7", handshake=msg)
    assert [n for n, _ in stamped][-1] == SENTINEL_HANDSHAKE
    payload, version, sha, got = split_sentinels(stamped)
    assert got == msg and version == "v7"
    # The digest is over the weights: adding the message must not move it.
    assert sha == checksum(_payload())
    assert [n for n, _ in payload] == ["core_model.a", "core_model.b"]


def test_direct_loader_writes_and_stamps():
    m = _Model()
    rep = direct_loader(m, stamp(_payload(), "v7", handshake=api.handshake(m)))
    assert rep == {"updated": 2, "weight_version": "v7", "sha256": checksum(_payload()).hex()}
    assert torch.equal(m.core_model.a, torch.arange(6, dtype=torch.bfloat16).reshape(2, 3))
    assert m.weight_version == "v7"
    assert m.hook_calls == [("v7", ["a", "b"])]


def test_tampered_bytes_cannot_publish_a_successful_update():
    m = _Model()
    stamped = stamp(_payload(), "v7", handshake=api.handshake(m))
    stamped[0] = (stamped[0][0], stamped[0][1] + 1)
    with pytest.raises(WeightUpdateRefused, match="checksum gate"):
        direct_loader(m, stamped)
    assert api.handshake(m)["digests"]["weights"] is None
    assert m.weight_version == "init"


def test_missing_sentinels_refuse():
    m = _Model()
    with pytest.raises(WeightUpdateRefused, match="checksum gate"):
        direct_loader(m, _payload())
    with pytest.raises(WeightUpdateRefused, match="weight_version"):
        direct_loader(m, [(SENTINEL_SHA, torch.tensor(list(checksum(_payload())), dtype=torch.uint8)), *_payload()])
    with pytest.raises(WeightUpdateRefused, match="unknown sentinel"):
        split_sentinels([("__isoexec__/nope", torch.zeros(1))])


def test_unknown_name_shape_and_dtype_all_refuse():
    m = _Model()
    bad_name = _payload() + [("nope", torch.zeros(1, dtype=torch.bfloat16))]
    with pytest.raises(WeightUpdateRefused, match="names no parameter"):
        direct_loader(m, stamp(bad_name, "v7", handshake=api.handshake(m)))
    bad_shape = [("a", torch.zeros(3, 2, dtype=torch.bfloat16)), _payload()[1]]
    with pytest.raises(WeightUpdateRefused, match="shape"):
        direct_loader(m, stamp(bad_shape, "v7", handshake=api.handshake(m)))
    bad_dtype = [("a", torch.zeros(2, 3, dtype=torch.float32)), _payload()[1]]
    with pytest.raises(WeightUpdateRefused, match="dtype"):
        direct_loader(m, stamp(bad_dtype, "v7", handshake=api.handshake(m)))
    assert m.weight_version == "init"


def test_missing_handshake_and_replayed_version_refuse():
    m = _Model()
    with pytest.raises(WeightUpdateRefused, match="handshake"):
        direct_loader(m, stamp(_payload(), "run:1"))
    direct_loader(m, stamp(_payload(), "run:1", handshake=api.handshake(m)))
    with pytest.raises(WeightUpdateRefused, match="strictly newer"):
        direct_loader(m, stamp(_payload(), "run:1", handshake=api.handshake(m)))


@pytest.mark.parametrize("fault", ["duplicate", "dtype", "shape", "length"])
def test_malformed_sentinel_refuses_before_write(fault):
    m = _Model()
    stamped = stamp(_payload(), "run:1", handshake=api.handshake(m))
    index = next(i for i, (name, _) in enumerate(stamped) if name == SENTINEL_SHA)
    name, t = stamped[index]
    if fault == "duplicate":
        stamped.append((name, t))
    elif fault == "dtype":
        stamped[index] = name, t.float()
    elif fault == "shape":
        stamped[index] = name, t.reshape(4, 8)
    else:
        stamped[index] = name, t[:31]
    with pytest.raises(WeightUpdateRefused):
        direct_loader(m, stamped)
    assert torch.count_nonzero(m.core_model.a).item() == 0


class _Engine:
    def __init__(self, model):
        self.model = model
        self.paused = False
        self.flush_ok = True
        self.calls = []

    def pause_generation(self):
        self.paused = True
        self.calls.append("pause")

    def continue_generation(self):
        self.paused = False
        self.calls.append("resume")

    def get_weights_by_name(self, name, truncate_size):
        import json

        from isoexec.checks.weights import SENTINEL_HANDSHAKE

        assert name == SENTINEL_HANDSHAKE
        return list(json.dumps(api.handshake(self.model)).encode("utf-8"))

    def update_weights_from_tensor(self, named_tensors, load_format, flush_cache):
        assert self.paused and not flush_cache
        self.calls.append("update")
        direct_loader(self.model, named_tensors)
        return True, "ok"

    def flush_cache(self):
        self.calls.append("flush")
        return self.flush_ok


def test_protocol_checks_both_directions_and_records_each_update():
    from isoexec.runtimes.sglang.weights import (
        run_update_protocol,
    )

    sender, receiver = _Model(), _Model()
    engine = _Engine(receiver)
    for version in ("run:1", "run:2"):
        report = run_update_protocol(engine, _payload(), version, sender=sender)
        assert report["handshake_received"] and report["handshake_sent"]
        assert api.handshake(sender)["digests"] == api.handshake(receiver)["digests"]
        assert api.handshake(sender)["weight_version"] == version
        assert engine.calls[-4:] == ["pause", "update", "flush", "resume"]


def test_bucketed_protocol_starts_the_receiver_before_consuming_the_weight_stream():
    from isoexec.runtimes.sglang.weights import run_update_protocol, streaming_full_loader

    sender, receiver = _stream_model(), _stream_model()

    class StreamingEngine(_Engine):
        def update_weights_from_tensor(self, named_tensors, load_format, flush_cache):
            assert self.paused and not flush_cache
            result = streaming_full_loader(self.model, named_tensors)
            self.calls.append(result["phase"])
            return True, "ok"

    engine = StreamingEngine(receiver)

    def weights():
        # Capture unintentional materialization of weight Iterable in streaming mode.
        assert engine.calls == ["pause", "begin"]
        yield from _payload()

    report = run_update_protocol(
        engine,
        weights(),
        "run:1",
        sender=sender,
        layout="full",
        bucket_bytes=1,
    )

    assert report["n_tensors"] == 2
    assert engine.calls == ["pause", "begin", "chunk", "chunk", "end", "flush", "resume"]


def test_protocol_failed_flush_keeps_generation_paused():
    from isoexec.runtimes.sglang.weights import (
        run_update_protocol,
    )

    sender, receiver = _Model(), _Model()
    engine = _Engine(receiver)
    engine.flush_ok = False
    with pytest.raises(WeightUpdateRefused, match="flush_cache"):
        run_update_protocol(engine, _payload(), "run:1", sender=sender)
    assert engine.paused and "resume" not in engine.calls


def test_protocol_peer_mismatch_refuses_before_update_and_resumes_old_model():
    from isoexec.checks import Refusal
    from isoexec.checks.handshake import state_of
    from isoexec.runtimes.sglang.weights import (
        run_update_protocol,
    )

    sender, receiver = _Model(), _Model()
    state_of(receiver).config = "bad"
    engine = _Engine(receiver)
    with pytest.raises(Refusal, match="digests.config"):
        run_update_protocol(engine, _payload(), "run:1", sender=sender)
    assert engine.calls == ["pause", "resume"]


def test_complete_sync_refuses_omitted_parameter_before_write():
    model = _Model()
    with pytest.raises(WeightUpdateRefused, match="missing parameters"):
        direct_loader(model, stamp(_payload()[:1], "run:1", handshake=api.handshake(model)))
    assert torch.count_nonzero(model.core_model.a).item() == 0


def test_noop_copy_cannot_publish_a_successful_receipt(monkeypatch):
    model = _Model()
    from isoexec.sync import receiver

    monkeypatch.setattr(receiver.WeightUpdate, "_copy", lambda *args, **kwargs: None)
    from isoexec.checks import Refusal

    with pytest.raises(Refusal, match="applied bytes"):
        direct_loader(model, stamp(_payload(), "run:1", handshake=api.handshake(model)))
    assert model.weight_version == "init"
    assert api.handshake(model)["digests"]["weights"] is None


def _stream_model():
    model = _Model()
    for name, parameter in model.core_model.named_parameters():
        model.core_model.shard_plan[name] = SimpleNamespace(
            ep_local=True,
            sharded=False,
            full_shape=tuple(parameter.shape),
            dtype="bf16",
            slice=lambda tensor: tensor,
        )
    return model


def _stream_send(model, phase, payload=(), version="run:1", expected=None):
    from isoexec.runtimes.sglang.weights import stamp_update_chunk, streaming_full_loader

    return streaming_full_loader(
        model,
        stamp_update_chunk(
            list(payload),
            version,
            phase=phase,
            handshake=api.handshake(model),
            expected_digest=expected,
        ),
    )


def test_stream_verifies_all_buckets_and_refreshes_once_at_end(monkeypatch):
    from isoexec.ops import moe

    model = _stream_model()
    refreshes = []
    monkeypatch.setattr(moe, "bump_sync_epoch", lambda: refreshes.append(1))
    _stream_send(model, "begin")
    _stream_send(model, "chunk", _payload()[:1])
    _stream_send(model, "chunk", _payload()[1:])
    assert model.weight_version == "init" and refreshes == []
    _stream_send(model, "end", expected=checksum(_payload()).hex())
    assert model.weight_version == "run:1" and refreshes == [1]
    assert model._isoexec_applied_weights["applied_sha256"] == checksum(_payload()).hex()
    assert not hasattr(model, "_isoexec_stream_update")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_digest", "wrong_dtype"])
def test_failed_stream_cannot_publish_or_refresh(monkeypatch, fault):
    from isoexec.ops import moe

    model = _stream_model()
    refreshes = []
    monkeypatch.setattr(moe, "bump_sync_epoch", lambda: refreshes.append(1))
    _stream_send(model, "begin")
    _stream_send(model, "chunk", _payload()[:1])
    with pytest.raises(WeightUpdateRefused):
        if fault == "duplicate":
            _stream_send(model, "chunk", _payload()[:1])
        elif fault == "wrong_dtype":
            _stream_send(model, "chunk", [("b", torch.ones(4, dtype=torch.float32, device="cpu"))])
        else:
            if fault == "wrong_digest":
                _stream_send(model, "chunk", _payload()[1:])
            _stream_send(model, "end", expected="0" * 64)
    assert model.weight_version == "init" and refreshes == []
    assert model._isoexec_stream_update.failed
    with pytest.raises(WeightUpdateRefused, match="healthy begin"):
        _stream_send(model, "end", expected=checksum(_payload()).hex())
    _stream_send(model, "begin", version="run:2")
    _stream_send(model, "chunk", _payload(), version="run:2")
    _stream_send(model, "end", version="run:2", expected=checksum(_payload()).hex())
    assert model.weight_version == "run:2" and refreshes == [1]
