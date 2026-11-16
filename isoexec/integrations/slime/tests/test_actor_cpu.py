"""Native actor hooks with CPU tensors and host scheduling/RPC boundaries replaced."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def _module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def actor_module(monkeypatch):
    _module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=object)
    path = Path(__file__).parents[1] / "actor.py"
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._actor_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("verify", [False, True])
def test_drop_weight_is_absent_from_every_pass(actor_module, verify):
    source = SimpleNamespace(iter_full=lambda: iter([("first", 1), ("second", 2)]))
    actual = list(actor_module.GateStream(source, verify=verify, fault="drop_weight").iter_full())
    assert actual == [("second", 2)] * (2 if verify else 1)


def test_stop_mid_round_stops_before_second_parameter(actor_module):
    source = SimpleNamespace(iter_full=lambda: iter([("first", 1), ("second", 2)]))
    stream = actor_module.GateStream(source, verify=True, fault="stop_mid_round").iter_full()
    assert next(stream) == ("first", 1)
    with pytest.raises(RuntimeError, match="stopped mid-round"):
        next(stream)


@pytest.mark.parametrize("rank", [0, 1])
def test_all_trainer_ranks_read_source_metadata_at_creation(actor_module, monkeypatch, rank):
    reads = []

    class Source:
        def __init__(self, *args):
            pass

        @property
        def metadata(self):
            reads.append(rank)
            return [("body.weight", torch.bfloat16, (2, 2))]

    _module(monkeypatch, "isoexec.runtimes.megatron.weight_source", MegatronWeightSource=Source)
    _module(monkeypatch, "slime.backends.megatron_utils.update_weight", create_weight_updater=lambda *a, **k: k)
    actor = actor_module.IsoExecMegatronTrainRayActor()
    actor.args = SimpleNamespace(isoexec={"verify_weights": True, "fault": None})
    actor.model, actor.hf_config = [], object()
    actor.create_weight_updater()
    assert reads == [rank]
    assert actor._weight_metadata == [("body.weight", torch.bfloat16, (2, 2))]


@pytest.fixture
def megatron_module(monkeypatch):
    _module(monkeypatch, "isoexec.runtimes.megatron.model", MegatronModel=torch.nn.Module)
    _module(monkeypatch, "slime.utils.distributed_utils", get_gloo_group=lambda: "gloo")
    path = Path(__file__).parents[1] / "megatron.py"
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._megatron_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("remote_nonfinite", [0, 1])
def test_gradient_check_allows_zero_local_gradients_but_refuses_bad_peer(megatron_module, monkeypatch, remote_nonfinite):
    model = [SimpleNamespace(buffers=[SimpleNamespace(grad_data=torch.zeros(4))], expert_parallel_buffers=[])]

    def reduce(counts, group):
        assert group == "gloo"
        counts += torch.tensor([0, remote_nonfinite, 2])

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    if remote_nonfinite:
        with pytest.raises(RuntimeError, match="nonfinite gradients before"):
            megatron_module.gradient_receipt(model)
    else:
        receipt = megatron_module.gradient_receipt(model)
        assert receipt["nonzero"] == 0 and receipt["nonzero_all_ranks"] == 2


def test_gradient_check_counts_every_scan_chunk(megatron_module, monkeypatch):
    # A buffer longer than one scan chunk, with a value in each chunk and the bad one in the short tail.
    monkeypatch.setattr(megatron_module, "_GRAD_SCAN_ELEMENTS", 3)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda counts, group: None)
    grad = torch.tensor([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, -3.0])
    model = [SimpleNamespace(buffers=[SimpleNamespace(grad_data=grad)], expert_parallel_buffers=[])]
    assert megatron_module.gradient_receipt(model)["nonzero"] == 3
    grad[6] = float("inf")
    with pytest.raises(RuntimeError, match="nonfinite gradients before"):
        megatron_module.gradient_receipt(model)


def test_reference_weights_load_in_place_and_the_updated_actor_returns(actor_module, megatron_module, monkeypatch):
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    weights = actor_module.LiveWeights(lambda: list(model.parameters()))
    weights.backup("actor")
    weights.backup("ref")
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    storage = [parameter.data_ptr() for parameter in model.parameters()]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)  # an optimizer step
    updated = [parameter.detach().clone() for parameter in model.parameters()]

    weights.restore("ref")
    assert all(torch.equal(parameter, value) for parameter, value in zip(model.parameters(), initial, strict=True))
    with pytest.raises(RuntimeError, match="only the actor's live Parameters are recorded"):
        weights.backup("actor")  # the live values are the reference's now
    weights.restore("actor")
    assert all(torch.equal(parameter, value) for parameter, value in zip(model.parameters(), updated, strict=True))
    # DDP buffers and the optimizer hold views of these storages.
    assert [parameter.data_ptr() for parameter in model.parameters()] == storage
    assert weights.backup_tags == ["actor", "ref"]


def test_reference_pass_must_equal_the_actor_pass_until_the_first_update(megatron_module, monkeypatch, tmp_path):
    class Host:
        def compute_log_prob(self, data_iterator, num_microbatches, store_prefix="", use_rollout_top_p_replay=True):
            return self.passes[store_prefix]

    _module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=Host)
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda counts, group: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._actor_reference_cpu_test",
                                                  Path(__file__).parents[1] / "actor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actor = module.IsoExecMegatronTrainRayActor()
    actor.args = SimpleNamespace(isoexec={"full_logprobs": False, "gate_dir": str(tmp_path)})
    actor._rollout_id, actor._successful_steps, actor._reference_log_probs = 0, 0, None
    rows = [torch.tensor([-0.5, -1.25]), torch.tensor([-2.0])]
    one_ulp = [rows[0], torch.tensor([-2.0]).view(torch.int32).add(1).view(torch.float32)]

    def rollout(actor_rows):
        actor.passes = {"ref_": {"ref_log_probs": rows}, "": {"log_probs": actor_rows}}
        actor.compute_log_prob(None, None, store_prefix="ref_")
        actor.compute_log_prob(None, None)

    rollout([row.clone() for row in rows])
    assert json.loads((tmp_path / "reference_rollout0.json").read_text()) == {
        "rollout_id": 0, "log_prob_elements": 3, "different": 0}
    with pytest.raises(RuntimeError, match="1 of 3 log-prob elements differ"):
        rollout(one_ulp)
    actor._successful_steps = 2  # the actor has moved away from the reference
    rollout(one_ulp)


def test_prescore_rejects_stale_versions_on_all_ranks(monkeypatch):
    from isoexec.integrations.slime.prescore import PrescorePass, finish_pass

    mpu = SimpleNamespace()
    for axis in ("data", "pipeline_model", "context", "tensor_model"):
        setattr(mpu, f"get_{axis}_parallel_world_size", lambda: 1)
        setattr(mpu, f"get_{axis}_parallel_rank", lambda: 0)
    _module(monkeypatch, "megatron.core", mpu=mpu)
    _module(monkeypatch, "slime.utils.distributed_utils", get_gloo_group=lambda: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda out, local, **kw: out.__setitem__(0, local))
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *a, **kw: None)
    state = PrescorePass(temperature=1.0, vocab=4,
                         version_failures=[{"sample": 0, "versions": ["1"], "expected": "2"}])
    with pytest.raises(RuntimeError, match="rollout weight version differs before the update"):
        finish_pass(state, step=1)


def test_attention_dp_engine_receipt_is_one_receipt_and_must_agree(actor_module):
    receipt = {"ranks": [{"rank": 0}, {"rank": 1}]}
    raw = list(json.dumps(receipt).encode())
    # One attention-DP rank answers with the bytes; two answer with one copy each.
    assert actor_module.engine_receipt(raw) == receipt
    assert actor_module.engine_receipt([raw, raw]) == receipt
    with pytest.raises(RuntimeError, match="different weight-update receipts"):
        actor_module.engine_receipt([raw, list(json.dumps({"ranks": []}).encode())])
