"""Exercise the extractor with real CPU tensors and lightweight SkyRL interface modules."""

import asyncio
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from isoexec import api
from isoexec.checks.weights import SENTINEL_HANDSHAKE, SENTINEL_PREFIX, decode_json
from isoexec.integrations.skyrl.tests.test_applied_weight_receiver_cpu import Wrapper
from isoexec.integrations.skyrl.tests.test_colocated_ipc_cpu import skyrl_checkout
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
from isoexec.tests.incumbent import shard as incumbent_shard


@pytest.fixture
def extractor_module(monkeypatch):
    root = skyrl_checkout() / "skyrl"
    # Load the real lightweight interfaces without weight_sync.__init__ importing optional GPU backends.
    for suffix in ("", ".backends", ".backends.skyrl_train", ".backends.skyrl_train.weight_sync"):
        name = "skyrl" + suffix
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*suffix.strip(".").split(".")))] if suffix else [str(root)]
        monkeypatch.setitem(sys.modules, name, package)
    setattr(package, "get_transfer_strategy", lambda backend, colocate: "ipc" if colocate else "nccl")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    base = load("skyrl.backends.skyrl_train.weight_sync.base", root / "backends/skyrl_train/weight_sync/base.py")
    setattr(package, "WeightChunk", base.WeightChunk)
    load(
        "skyrl.backends.skyrl_train.weight_sync.weight_extractor",
        root / "backends/skyrl_train/weight_sync/weight_extractor.py",
    )
    directory = Path(__file__).resolve().parents[1]
    load("isoexec.integrations.skyrl.buckets", directory / "buckets.py")
    return load("isoexec.integrations.skyrl._extractor_cpu", directory / "weights.py")


def _extractor(module, monkeypatch, *, colocated=True):
    source = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(tiny_configs()["tiny_moe"]), _placement(1, 0)), "cpu")
    with torch.no_grad():
        for i, p in enumerate(source.parameters()):
            p.copy_(((torch.arange(p.numel()).reshape(p.shape) + i) % 127).to(p.dtype))
    stage = Wrapper()
    stage.unified = source
    monkeypatch.setattr(module, "_find_isoexec_stage", lambda _: stage)
    engine = NS(
        tensor_parallel_size=2,
        expert_parallel_size=4,
        data_parallel_size=2,
        pipeline_parallel_size=1,
        num_engines=1,
        weight_sync_backend="nccl",
        weight_transfer_threshold_cuda_ipc_GB=0.00001,
    )
    worker = NS(actor_module=stage, cfg=NS(placement=NS(colocate_all=colocated)),
                get_mesh_rank=lambda: NS(dp=0, sp=0, tp=0, pp=0, world_size=1, dp_size=1, pp_size=1))
    extractor = module.LogicalWeightExtractor(worker, engine)
    return extractor, source


def test_colocated_expert_extractor_uses_uniform_full_fallback_and_stamps_the_stream(extractor_module, monkeypatch, capsys):
    module = extractor_module
    extractor, source = _extractor(module, monkeypatch)
    assert (
        extractor.destination_spec.tp,
        extractor.destination_spec.ep,
        extractor.destination_spec.dp,
        extractor.destination_spec.etp,
    ) == (1, 1, 1, 1)
    assert extractor.transfer_plan.strategy == "logical_full_fallback" and extractor.layout == "full"
    monkeypatch.setattr(
        module,
        "torch",
        NS(
            distributed=NS(is_initialized=lambda: False),
            device=lambda *args: torch.device("cpu"),
            cuda=NS(set_device=lambda device: None, current_device=lambda: 0,
                    get_device_properties=lambda _: NS(uuid=b"gpu-b")),
        ),
    )

    # The engine still has EP4. Uniform full transport neither pairs per-rank
    # expert names nor changes the receiver's declared expert placement.
    asyncio.run(extractor.validate_placement(None))
    chunks = list(extractor.extract_weights(torch.bfloat16))
    assert chunks[0].names == [SENTINEL_HANDSHAKE]
    header = decode_json(chunks[0].tensors[0])
    assert header["destination"] == {"tp": [0, 1], "ep": [0, 1]}
    assert header["layout"] == "full"
    sent = {
        name: t
        for chunk in chunks
        for name, t in zip(chunk.names, chunk.tensors)
        if not name.startswith(SENTINEL_PREFIX)
    }
    expected = dict(api.weights(source, dst=api.destination(extractor.destination_spec)))
    assert sent.keys() == expected.keys()
    for name in sent:
        assert torch.equal(sent[name].contiguous().view(torch.uint8), expected[name].contiguous().view(torch.uint8)), (
            name
        )
    assert "dst_tp=0/1 dst_ep=0/1" in capsys.readouterr().out


def test_full_extractor_keeps_one_unsharded_stream_without_gpu_pairing(extractor_module, monkeypatch):
    extractor, _ = _extractor(extractor_module, monkeypatch, colocated=False)
    asyncio.run(extractor.validate_placement(None))
    assert decode_json(extractor._header("cpu"))["destination"] == {"tp": [0, 1], "ep": [0, 1]}
    assert (extractor.destination_spec.dp, extractor.destination_spec.etp) == (1, 1)


def test_extractor_owns_broadcast_channel_preparation(extractor_module, monkeypatch):
    from isoexec.runtimes.vllm import nccl_channels

    calls = []
    monkeypatch.setattr(nccl_channels, "install_pynccl_channel_policy", lambda: calls.append("install"))
    extractor = extractor_module.LogicalWeightExtractor.__new__(extractor_module.LogicalWeightExtractor)
    extractor.prepare_broadcast()
    assert calls == ["install"]


def test_reserved_authority_version_survives_partial_stream_and_ignores_nonowner_drift(extractor_module, monkeypatch):
    extractor, _ = _extractor(extractor_module, monkeypatch, colocated=False)
    monkeypatch.setattr(extractor_module, "torch", NS(
        distributed=NS(is_initialized=lambda: False), device=lambda *args: torch.device("cpu"),
        cuda=NS(current_device=lambda: 0, get_device_properties=lambda _: NS(uuid=b"source-gpu")),
    ))
    partial = extractor.extract_weights(torch.bfloat16)
    first = next(partial)
    version = decode_json(first.tensors[0])["weight_version"]
    partial.close()  # Failure before completion must still consume the reserved attempt.
    assert extractor.completion_receipt() is None and extractor.version == 1
    list(extractor.extract_weights(torch.bfloat16))
    retry = extractor.completion_receipt()
    assert retry["weight_version"] != version and retry["weight_version"].endswith(":00000000000000000002")
    assert retry["count"] == len(retry["source_names"]) and retry["count"] > 0
    # Only rank zero allocates. This nonowner's previous local completion is
    # irrelevant to the actual broadcast authority for the next attempt.
    extractor.rank, extractor.version = 1, 99
    requests = []

    def authoritative(message, src):
        assert src == 0 and message == [None]
        requests.append(True)
        message[0] = (extractor.run_id, 3)

    extractor_module.torch.distributed = NS(is_initialized=lambda: True, broadcast_object_list=authoritative)
    assert extractor._reserve_version().endswith(":00000000000000000003")
    assert extractor.version == 3 and requests == [True]
