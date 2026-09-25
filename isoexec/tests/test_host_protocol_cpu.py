"""Public metadata and weight APIs accept wrappers without importing a framework."""
import sys
import pytest
import torch
from torch import nn

from isoexec import api
from isoexec.runtimes.host_protocol import logical_model
from isoexec.schema import Axis, ModelConfig, Placement
from isoexec.runtimes.parallel import shard_plan


class LogicalFixture(nn.Module):
    def __init__(self, *, tied):
        super().__init__()
        self.cfg = ModelConfig(model_id="fixture", hidden=8, vocab=16, padded_vocab=16, tied_head=tied)
        one = Axis(1, 0, None)
        self.placement = Placement(tp=one, ep=one, etp=one, dp=one, pp=one, cp=one, side="trainer",
                                   leaves=8, leaf_dtype="bf16")
        self.shard_plan = shard_plan(self.cfg, self.placement)
        self.lm = nn.Module()
        holders = [("embed", (16, 8)), ("final_norm", (8,))]
        if not tied:
            holders.append(("head", (16, 8)))
        for name, shape in holders:
            holder = nn.Module()
            holder.register_parameter("weight", nn.Parameter(torch.ones(shape, dtype=torch.bfloat16, device="cpu")))
            self.lm.add_module(name, holder)


class HostFixture(nn.Module):
    def __init__(self, logical):
        super().__init__()
        self.runtime_storage = logical

    @property
    def logical_model(self):
        return self.runtime_storage


@pytest.mark.parametrize("tied", [False, True])
def test_public_names_metadata_and_weights_use_logical_owners(tied):
    before = set(sys.modules)
    model = LogicalFixture(tied=tied)
    host = HostFixture(model)
    assert logical_model(model) is model
    assert logical_model(host) is model
    expected = dict(model.named_parameters())
    assert set(api.names(host)) == set(expected)
    metadata = list(api.weights_metadata(host, dst=model.placement))
    assert {name: shape for name, dtype, shape in metadata} == {name: list(p.shape) for name, p in expected.items()}
    for name, tensor in api.weights(host, dst=model.placement):
        assert tensor.data_ptr() == expected[name].data_ptr()
    imported = set(sys.modules) - before
    assert not any(name.split('.')[0] in ('vllm', 'sglang', 'megatron') for name in imported)


def test_public_load_normalizes_wrapper_and_refuses_transient_storage():
    model = LogicalFixture(tied=False)
    host = HostFixture(model)
    payload = [(name, torch.zeros_like(value, dtype=value.dtype, device=value.device))
               for name, value in model.named_parameters()]
    assert api.load(host, payload) == len(payload)
    assert all(torch.count_nonzero(value).item() == 0 for value in model.parameters())

    class StorageHostFixture(HostFixture):
        borrowed_weight_storage = True

        def stream_weights(self, *, dst, synced_buffers, full_provider=None):
            raise AssertionError("load must not enter transient storage")

    with pytest.raises(api.ApiError, match="persistent shards"):
        api.load(StorageHostFixture(model), payload)
