"""Real gloo TP/EP sources: local EP streams equal full-stream receiver installs byte for byte.

THE FOURTEEN CASES SHARE ONE 4-RANK WORLD, built once by a module-scoped fixture rather than
respawned per case. Each case still runs in a real distributed group; only the four cold process
starts are shared. The workers agree after every case and stop together, because a case that fails
mid-collective leaves the ranks out of step and every later case would then report a timeout
instead of the first real failure.
"""

from dataclasses import replace
from datetime import timedelta
import time
import traceback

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

WORLD = 4

#: name -> (src_tp, src_ep, dst_tp, dst_ep, rank -> destination rank). The name says what the
#: pairing is here to state, so a failure names the claim rather than five integers.
PAIRINGS = {
    "some-sources-need-remote-experts": (2, 4, 1, 2, (0, 1, 0, 1)),
    "aligned": (2, 4, 2, 4, (0, 1, 2, 3)),
    "uuid-pairing-permutes-only-some-ranks": (2, 4, 2, 4, (2, 1, 0, 3)),
    "experts-tp-sharded-at-source-whole-at-destination": (2, 1, 1, 2, (0, 1, 0, 1)),
    "destination-ep-group-spans-several-source-groups": (1, 2, 2, 4, (0, 1, 2, 3)),
    "pairing-permutes-dense-tp-shards-too": (2, 4, 2, 4, (1, 0, 3, 2)),
    "only-some-tp-peers-need-a-different-shard": (2, 4, 2, 4, (0, 3, 2, 1)),
}

#: ``ipc-buckets`` runs the stream through the real bounded bucketizer with a world collective
#: between yields, which is where a production IPC sender sits; materializing the whole list first
#: misses hangs.
CASES = tuple(
    (f"{name}-{layout}", params, interleave)
    for name, params in PAIRINGS.items()
    for interleave, layout in ((False, "materialized"), (True, "ipc-buckets"))
)
CASE_IDS = tuple(case[0] for case in CASES)


def test_remote_ep_extraction_without_live_collectives_refuses_by_name():
    source = incumbent_shard.materialize(
        incumbent_shard.shard_meta(_meta(tiny_configs()["tiny_moe"]), _placement(1, 0, ep=2, dp=2, side="trainer")), "cpu"
    )
    dst = api.destination(PlacementSpec(tp=1, ep=2, dp=2, leaves=8, side="engine", etp=1), ep_rank=1)
    with pytest.raises(P.ShardError, match="cross-EP weight sync needs a live EP process group"):
        list(api.weights(source, dst=dst))


def _bucketizer():
    """The real ``integrations/skyrl`` bucketizer, loaded without importing SkyRL itself."""
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType, SimpleNamespace

    package = ModuleType("skyrl.backends.skyrl_train.weight_sync")
    package.WeightChunk = lambda **kwargs: SimpleNamespace(**kwargs)
    sys.modules[package.__name__] = package
    path = Path(__file__).resolve().parents[2] / "integrations/skyrl/buckets.py"
    module_spec = importlib.util.spec_from_file_location("cpu_buckets", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _case(rank, groups, cfg, params, interleave):
    """One pairing, inside an already-initialised 4-rank gloo world. Raises on any disagreement."""
    src_tp, src_ep, dst_tp, dst_ep, mapping = params
    tp_groups = [groups(tuple(range(lo, lo + src_tp))) for lo in range(0, WORLD, src_tp)]
    ep_groups = [groups(tuple(range(lo, lo + src_ep))) for lo in range(0, WORLD, src_ep)]
    source_at = _placement(
        src_tp,
        rank % src_tp,
        ep=src_ep,
        ep_rank=rank % src_ep,
        dp=WORLD // src_tp,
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
        for chunk in _bucketizer().yield_dtype_bucketed_chunks(stream, 1):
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


def _worker(rank, store, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=WORLD, timeout=timedelta(seconds=60)
    )
    try:
        cfg = tiny_configs()["tiny_moe"]
        # Sub-groups are cached by their rank tuple. Every rank walks the cases in the same order
        # and asks for the same tuples in the same order, which is what ``new_group`` requires.
        cache: dict[tuple[int, ...], object] = {}

        def groups(ranks):
            if ranks not in cache:
                cache[ranks] = dist.new_group(list(ranks), timeout=timedelta(seconds=60))
            return cache[ranks]

        halted = None
        for case_id, params, interleave in CASES:
            if halted:
                out[(rank, case_id)] = halted
                continue
            try:
                _case(rank, groups, cfg, params, interleave)
                error = None
            except BaseException:  # noqa: BLE001 - reported to the parent, not swallowed
                error = traceback.format_exc()
            out[(rank, case_id)] = error
            flag = torch.tensor([1 if error else 0])
            try:
                dist.all_reduce(flag)
            except BaseException as exc:  # noqa: BLE001
                out[(rank, case_id)] = error or f"the world desynchronised after this case: {exc!r}"
                flag = torch.tensor([1])
            if int(flag):
                halted = f"not run: case {case_id!r} failed on some rank and the world was stopped"
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def streamed(tmp_path_factory):
    # A file rendezvous rather than a bind/close free-port probe, which races other jobs on this
    # node before rank 0 starts.
    store = str(tmp_path_factory.mktemp("colocated-ep-rendezvous") / "store")
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    out = manager.dict()
    children = [ctx.Process(target=_worker, args=(rank, store, out)) for rank in range(WORLD)]
    try:
        for child in children:
            child.start()
        deadline = time.monotonic() + 300
        for child in children:
            child.join(max(0, deadline - time.monotonic()))
        yield {
            "results": dict(out),
            "codes": [child.exitcode for child in children],
            "alive": [child.is_alive() for child in children],
        }
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(5)


def test_the_four_rank_world_started_and_exited_cleanly(streamed):
    assert not any(streamed["alive"]), "the colocated EP stream timed out"
    assert streamed["codes"] == [0] * WORLD, streamed["codes"]


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_local_ep_stream_equals_full_stream_install(streamed, case_id):
    for rank in range(WORLD):
        assert (rank, case_id) in streamed["results"], f"rank {rank} recorded no result for {case_id!r}"
        assert streamed["results"][(rank, case_id)] is None, streamed["results"][(rank, case_id)]
