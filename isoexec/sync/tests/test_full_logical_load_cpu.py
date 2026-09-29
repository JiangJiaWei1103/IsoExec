"""Exercise full logical broadcast through the public loader on real sharded models."""

import pytest
import torch

from isoexec import api
from isoexec.checks.weights import WeightDigest, WeightDigestMismatch
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel
from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
from isoexec.sync.weights import local_weights
from isoexec.tests.incumbent import shard as incumbent_shard


@pytest.fixture(scope="module")
def source():
    cfg = tiny_configs()["tiny_moe"]
    model = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), _placement(1, 0)), "cpu")
    with torch.no_grad():
        for index, p in enumerate(model.parameters()):
            p.fill_((index % 31) / 32)
    return model


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (4, 1), (1, 2)])
def test_full_broadcast_applies_every_local_parameter(source, tp, ep):
    payload = list(api.weights(source, dst=source.placement))
    for rank in range(tp):
        for ep_rank in range(ep):
            target = incumbent_shard.materialize(
                incumbent_shard.shard_meta(_meta(source.cfg), _placement(tp, rank, ep=ep, ep_rank=ep_rank)), "cpu"
            )
            count = api.load(target, payload, layout="full")
            assert count == len(api.names(target))
            for name, p in target.named_parameters():
                original = source.get_parameter(name)
                assert p.dtype == original.dtype
                assert torch.all(p == original.flatten()[0])


def test_full_loader_does_not_copy_replicated_tensors(source):
    payload = list(api.weights(source, dst=source.placement))
    localized = list(local_weights(source, payload))
    for (name, before), (same_name, after) in zip(payload, localized, strict=True):
        assert name == same_name
        assert before.data_ptr() == after.data_ptr()


@pytest.mark.parametrize("failure", ["unknown", "duplicate", "shape", "dtype"])
def test_full_loader_refuses_malformed_chunks_even_without_final_coverage(source, failure):
    name, tensor = next(iter(api.weights(source, dst=source.placement)))
    payload = [(name, tensor)]
    if failure == "unknown":
        payload = [("unrecognized.weight", tensor)]
    elif failure == "duplicate":
        payload *= 2
    elif failure == "shape":
        payload = [(name, tensor[:1])]
    else:
        payload = [(name, tensor.to(dtype=torch.float64, device="cpu"))]
    with pytest.raises((ValueError, KeyError)):
        api.load(source, payload, layout="full", strict=False)


def test_digest_merge_matches_one_pass_and_refuses_overlapping_chunks():
    items = [(f"weight.{i}", torch.tensor([i], dtype=torch.int64, device="cpu")) for i in range(3)]
    expected, merged = WeightDigest(), WeightDigest()
    for name, tensor in items:
        expected.update(name, tensor)
        chunk = WeightDigest()
        chunk.update(name, tensor)
        merged.merge(chunk)
    assert merged.hexdigest() == expected.hexdigest()
    before = merged.hexdigest()
    with pytest.raises(WeightDigestMismatch, match="duplicate"):
        merged.merge(chunk)
    assert merged.hexdigest() == before
