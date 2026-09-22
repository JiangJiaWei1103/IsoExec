"""Exercise the extractor with real CPU tensors and lightweight SkyRL interface modules."""

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import SENTINEL_CHUNK_HASHES, SENTINEL_HANDSHAKE, SENTINEL_PREFIX, decode_json, sentinel_bytes
from isoexec.debug.refusal.weights import hash_tensors
from isoexec.integrations.skyrl.tests.test_applied_weight_receiver_cpu import Wrapper
from isoexec.integrations.skyrl.tests.test_colocated_destination_cpu import reports
from isoexec.integrations.skyrl.tests.test_colocated_ipc_cpu import skyrl_checkout
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
from isoexec.sync.weights import local_weights


@pytest.fixture
def extractor_module(monkeypatch, tmp_path):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    root = skyrl_checkout() / "skyrl"
    # Load the real lightweight interfaces without weight_sync.__init__ importing optional GPU backends.
    for suffix in ("", ".backends", ".backends.skyrl_train", ".backends.skyrl_train.weight_sync"):
        name = "skyrl" + suffix
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*suffix.strip(".").split(".")))] if suffix else [str(root)]
        monkeypatch.setitem(sys.modules, name, package)
    package.get_transfer_strategy = lambda backend, colocate: "ipc" if colocate else "nccl"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    base = load("skyrl.backends.skyrl_train.weight_sync.base", root / "backends/skyrl_train/weight_sync/base.py")
    package.WeightChunk = base.WeightChunk
    load(
        "skyrl.backends.skyrl_train.weight_sync.weight_extractor",
        root / "backends/skyrl_train/weight_sync/weight_extractor.py",
    )
    directory = Path(__file__).resolve().parents[1]
    load("isoexec.integrations.skyrl.buckets", directory / "buckets.py")
    return load("isoexec.integrations.skyrl._extractor_cpu", directory / "weights.py")


def _extractor(module, monkeypatch, *, colocated=True):
    source = P.materialize(P.shard_meta(_meta(tiny_configs()["tiny_moe"]), _placement(1, 0)), "cpu")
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
    worker = NS(actor_module=stage, cfg=NS(placement=NS(colocate_all=colocated), run_name="cpu-extractor"))
    extractor = module.LogicalWeightExtractor(worker, engine)
    return extractor, source


def test_local_extractor_binds_live_ep_and_stamps_the_stream(extractor_module, monkeypatch, capsys):
    module = extractor_module
    extractor, source = _extractor(module, monkeypatch)
    assert (
        extractor.destination_spec.tp,
        extractor.destination_spec.ep,
        extractor.destination_spec.dp,
        extractor.destination_spec.etp,
    ) == (2, 4, 2, 1)
    with pytest.raises(Refusal, match="weight_sync.destination.*not been validated"):
        extractor._header("cpu")

    # Trainer rank 0 actually shares the GPU with TP1/EP3, not arithmetic TP0/EP0.
    uuids = ["gpu-b", "gpu-a", "gpu-c", "gpu-d"]
    monkeypatch.setenv("LOCAL_RANK", "0")
    dist = NS(
        is_initialized=lambda: True,
        get_world_size=lambda: 4,
        all_gather_object=lambda result, value: result.__setitem__(slice(None), uuids),
        broadcast_object_list=lambda result, src: None,
    )
    monkeypatch.setattr(
        module,
        "torch",
        NS(
            distributed=dist,
            device=lambda *args: torch.device("cpu"),
            cuda=NS(set_device=lambda device: None, current_device=lambda: 0,
                    get_device_properties=lambda _: NS(uuid=b"gpu-b")),
        ),
    )

    async def live_reports(method):
        assert method == "isoexec_weight_sync_destination"
        return {url: {"body": {"results": workers}} for url, workers in reports().items()}

    asyncio.run(extractor.validate_placement(NS(server_urls=list(reports()), collective_rpc=live_reports)))
    chunks = list(extractor.extract_weights(torch.bfloat16))
    assert chunks[0].names == [SENTINEL_HANDSHAKE]
    header = decode_json(chunks[0].tensors[0])
    assert header["destination"] == {"tp": [1, 2], "ep": [3, 4]}
    assert header["layout"] == "local"
    sent = {
        name: t
        for chunk in chunks
        for name, t in zip(chunk.names, chunk.tensors)
        if not name.startswith(SENTINEL_PREFIX)
    }
    hash_chunks = [
        tensor
        for chunk in chunks
        for name, tensor in zip(chunk.names, chunk.tensors, strict=True)
        if name == SENTINEL_CHUNK_HASHES
    ]
    assert len(hash_chunks) == 1
    assert json.loads(sentinel_bytes(SENTINEL_CHUNK_HASHES, hash_chunks[0])) == hash_tensors(sent.items())
    target = P.materialize(P.shard_meta(_meta(source.cfg), _placement(2, 1, ep=4, ep_rank=3, dp=2)), "cpu")
    expected = dict(local_weights(target, api.weights(source, dst=source.placement)))
    assert sent.keys() == expected.keys()
    for name in sent:
        assert torch.equal(sent[name].contiguous().view(torch.uint8), expected[name].contiguous().view(torch.uint8)), (
            name
        )
    assert "dst_tp=1/2 dst_ep=3/4" in capsys.readouterr().out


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
