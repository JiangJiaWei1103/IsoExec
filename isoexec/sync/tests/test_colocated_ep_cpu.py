"""Real gloo TP/EP sources: local EP streams equal full-stream receiver installs byte for byte."""

from dataclasses import replace
from datetime import timedelta
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec import api
from isoexec.checks.weights import digest_of
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
from isoexec.schema import Axis, PlacementSpec
from isoexec.sync.pp_gather import pipeline_gathered_weights
from isoexec.sync.receiver import WeightUpdate
from isoexec.sync.weights import local_weights
from isoexec.tests.incumbent import shard as incumbent_shard


def test_remote_ep_extraction_without_live_collectives_refuses_by_name():
    source = incumbent_shard.materialize(
        incumbent_shard.shard_meta(_meta(tiny_configs()["tiny_moe"]), _placement(1, 0, ep=2, dp=2, side="trainer")), "cpu"
    )
    dst = api.destination(PlacementSpec(tp=1, ep=2, dp=2, leaves=8, side="engine", etp=1), ep_rank=1)
    with pytest.raises(P.ShardError, match="cross-EP weight sync needs a live EP process group"):
        list(api.weights(source, dst=dst))


def _worker(rank, store, src_tp, src_ep, dst_tp, dst_ep, mapping, interleave):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4, timeout=timedelta(seconds=15))
    try:
        cfg = tiny_configs()["tiny_moe"]
        tp_groups = [
            dist.new_group(list(range(lo, lo + src_tp)), timeout=timedelta(seconds=15)) for lo in range(0, 4, src_tp)
        ]
        ep_groups = [
            dist.new_group(list(range(lo, lo + src_ep)), timeout=timedelta(seconds=15)) for lo in range(0, 4, src_ep)
        ]
        source_at = _placement(
            src_tp,
            rank % src_tp,
            ep=src_ep,
            ep_rank=rank % src_ep,
            dp=4 // src_tp,
            side="trainer",
            ep_group=ep_groups[rank // src_ep],
        )
        tp_axis = Axis(src_tp, rank % src_tp, tp_groups[rank // src_tp])
        source_at = replace(source_at, tp=tp_axis, etp=tp_axis if src_ep == 1 else Axis(1, 0))
        source = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), source_at), "cpu")
        # Every element is position-sensitive; scalar-filled shards would hide wrong TP destinations.
        with torch.no_grad():
            for i, (name, spec) in enumerate(source.shard_plan.items()):
                if spec.ep_local:
                    full = ((torch.arange(torch.Size(spec.full_shape).numel()).reshape(spec.full_shape) + i) % 127).to(
                        torch.bfloat16
                    )
                    source.get_parameter(name).copy_(spec.slice(full) if spec.sharded else full)
        target_rank = mapping[rank]
        spec = PlacementSpec(tp=dst_tp, ep=dst_ep, dp=dst_ep // dst_tp, leaves=8, side="engine", etp=1)
        dst = api.destination(spec, rank=target_rank % dst_tp, ep_rank=target_rank)
        full_dst = api.destination(PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1))
        full = [(n, t.clone()) for n, t in pipeline_gathered_weights(source, dst=full_dst)]
        local = []
        emitted_metadata = []

        def stream_with_metadata():
            for name, tensor in pipeline_gathered_weights(source, dst=dst):
                emitted_metadata.append((name, str(tensor.dtype).split(".")[-1], list(tensor.shape)))
                yield name, tensor

        stream = stream_with_metadata()
        if interleave:
            # Use the actual bounded bucketizer with a tiny threshold. A production IPC sender
            # enters world collectives between these yields; extracting a whole list misses hangs.
            import importlib.util
            from pathlib import Path
            import sys
            from types import ModuleType, SimpleNamespace

            package = ModuleType("skyrl.backends.skyrl_train.weight_sync")
            package.WeightChunk = lambda **kwargs: SimpleNamespace(**kwargs)
            sys.modules[package.__name__] = package
            path = Path(__file__).resolve().parents[2] / "integrations/skyrl/buckets.py"
            module_spec = importlib.util.spec_from_file_location("cpu_buckets", path)
            bucketizer = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(bucketizer)
            for chunk in bucketizer.yield_dtype_bucketed_chunks(stream, 1):
                dist.barrier()
                local.extend((n, t.clone()) for n, t in zip(chunk.names, chunk.tensors))
        else:
            local = [(n, t.clone()) for n, t in stream]
        advertised = list(api.weights_metadata(source, dst=dst))
        # Pipeline metadata describes the raw stream; dtype bucketing may reorder its wire chunks.
        assert emitted_metadata == advertised
        target_at = _placement(dst_tp, target_rank % dst_tp, ep=dst_ep, ep_rank=target_rank, dp=dst_ep // dst_tp)
        broadcast_target = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), target_at), "cpu")
        local_target = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), target_at), "cpu")
        expected = list(local_weights(broadcast_target, full))
        assert len(local) == len(expected) and dict(local).keys() == dict(expected).keys()
        for name, got in local:
            want = dict(expected)[name]
            assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)), name
        for target, stream, layout in ((broadcast_target, full, "full"), (local_target, local, "local")):
            update = WeightUpdate(target, version="gloo:1", layout=layout)
            for i in range(0, len(stream), 5):
                update.apply(stream[i : i + 5])
            update.finish(digest_of(stream), refresh=False)
        for name, got in local_target.named_parameters():
            assert torch.equal(got.view(torch.uint8), broadcast_target.get_parameter(name).view(torch.uint8)), name
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "src_tp,src_ep,dst_tp,dst_ep,mapping",
    [
        (2, 4, 1, 2, [0, 1, 0, 1]),  # only some sources need remote experts: the gather must be agreed
        (2, 4, 2, 4, [0, 1, 2, 3]),
        (2, 4, 2, 4, [2, 1, 0, 3]),  # a real UUID pairing may permute only some ranks
        (2, 1, 1, 2, [0, 1, 0, 1]),  # experts TP-sharded at source, whole at the EP destination
        (1, 2, 2, 4, [0, 1, 2, 3]),  # a destination EP group spans multiple source EP groups
        (2, 4, 2, 4, [1, 0, 3, 2]),  # live pairing also permutes dense TP shards
        (2, 4, 2, 4, [0, 3, 2, 1]),  # only some TP peers need a different shard
    ],
)
@pytest.mark.parametrize("interleave", [False, True], ids=["materialized", "ipc-buckets"])
def test_local_ep_stream_equals_full_stream_install(tmp_path, src_tp, src_ep, dst_tp, dst_ep, mapping, interleave):
    store = (tmp_path / "gloo-store").as_uri()
    ctx = mp.get_context("spawn")
    children = [
        ctx.Process(target=_worker, args=(r, store, src_tp, src_ep, dst_tp, dst_ep, mapping, interleave))
        for r in range(4)
    ]
    try:
        for child in children:
            child.start()
        deadline = time.monotonic() + 45
        for child in children:
            child.join(max(0, deadline - time.monotonic()))
        assert [child.exitcode for child in children] == [0] * 4
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(5)
