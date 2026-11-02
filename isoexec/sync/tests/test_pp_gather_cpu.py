"""Check byte-preserving pipeline cuts with a shared four-rank gloo group. Workers synchronize
failures between cases to avoid cascading timeouts.
"""

import time
import traceback
import weakref
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec import api
from isoexec.runtimes import parallel as P
from isoexec.runtimes.parallel import ShardError
from isoexec.runtimes.tests.test_shard_names_cpu import _meta
from isoexec.schema import GDN, Attn, Axis, Mlp, ModelConfig, Placement, PlacementSpec
from isoexec.sync import weights as S
from isoexec.sync.pp_gather import (
    agreed_destination,
    broadcast_stage_stream,
    destination_identity,
    pipeline_gathered_weights,
    stage_schedule,
)
from isoexec.tests.incumbent import shard as incumbent_shard

WORLD = 4

CASES = (
    "recut", "permuted", "agree", "agree_ep", "matched_tp", "full", "mixed", "no_buffers",
    "source_ep", "destination_ep", "one_column_ep", "destination_tp", "invalid_tp",
)


def test_schedule_walks_stages_in_order_and_keeps_each_stream_order():
    s0 = [("lm.embed.weight", "bfloat16", [8, 4]), ("layers.0.w", "bfloat16", [4, 4])]
    s1 = [("layers.1.w", "bfloat16", [4, 4]), ("lm.head.weight", "bfloat16", [8, 4])]
    assert stage_schedule([s0, s1]) == [
        (0, "lm.embed.weight", "bfloat16", [8, 4]),
        (0, "layers.0.w", "bfloat16", [4, 4]),
        (1, "layers.1.w", "bfloat16", [4, 4]),
        (1, "lm.head.weight", "bfloat16", [8, 4]),
    ]


def test_schedule_refuses_a_name_advertised_by_two_stages():
    with pytest.raises(ShardError, match="advertised by stages 0 and 1"):
        stage_schedule([[("w", "bfloat16", [1])], [("w", "bfloat16", [1])]])


@pytest.mark.parametrize("stream,match", [
    ([("b", torch.ones(2))], "yielded 'b' where 'a' was advertised"),
    ([("a", torch.ones(3))], "advertised \\[2\\]/torch.float32"),
    ([], "advertised 'a' but its stream ended"),
    ([("a", torch.ones(2)), ("extra", torch.ones(2))], "yielded 'extra' beyond its advertisement"),
])
def test_stage_stream_refuses_tensors_its_stage_did_not_advertise(tmp_path, stream, match):
    # One rank owns every scheduled tensor, so a local refusal cannot strand a waiting peer.
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        schedule = stage_schedule([[("a", "torch.float32", [2])]])
        with pytest.raises(ShardError, match=match):
            list(broadcast_stage_stream(schedule, iter(stream), group=dist.group.WORLD, device="cpu"))
        streamed = list(broadcast_stage_stream(schedule, iter([("a", torch.ones(2))]), group=dist.group.WORLD,
                                               device="cpu"))
        assert [(stage, name) for stage, name, _ in streamed] == [(0, "a")] and torch.equal(streamed[0][2],
                                                                                            torch.ones(2))
    finally:
        dist.destroy_process_group()


def test_schedule_normalises_shapes_to_ints():
    (row,) = stage_schedule([[("w", "torch.float32", (2, 3))]])
    assert row == (0, "w", "torch.float32", [2, 3]) and all(isinstance(d, int) for d in row[3])


def _dst(tp_size, tp_rank):
    from isoexec import api
    from isoexec.schema.run import PlacementSpec

    spec = PlacementSpec(tp=tp_size, ep=1, dp=1, leaves=8, leaf_dtype="bf16", side="engine", etp=tp_size)
    return api.destination(spec, rank=tp_rank)


def test_pipeline_peers_that_cut_for_one_destination_agree():
    peers = [destination_identity(_dst(2, 1)), destination_identity(_dst(2, 1))]
    assert agreed_destination(peers) == (2, 1, 1, 0, 2, 1)


def test_pipeline_peers_that_cut_for_different_engine_tp_ranks_refuse():
    """Reject forwarding a pipeline shard cut for another engine TP rank."""
    peers = [destination_identity(_dst(2, 0)), destination_identity(_dst(2, 1))]
    with pytest.raises(ShardError, match="different destination ranks"):
        agreed_destination(peers)


def _full_model():
    # Both stages have experts; the GDN row adds segmented cuts, the attention row adds
    # below-TP KV replication, and routers keep fp32 beside the bf16 projections.
    mlp = Mlp(intermediate_size=8, num_experts=4, top_k=2, shared_intermediate=8)
    cfg = ModelConfig(
        model_id="pp-gather-cpu", hidden=8, vocab=16, padded_vocab=16,
        layers=(
            (GDN(num_key_heads=2, num_value_heads=4, key_head_dim=2, value_head_dim=2, conv_kernel=4), mlp),
            (Attn(num_q_heads=4, num_kv_heads=2, head_dim=2, rope_theta=10000), mlp),
        ),
    )
    model = incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), P.trivial_placement()), "cpu")
    with torch.no_grad():
        for index, tensor in enumerate(model.parameters()):
            logical_index = torch.arange(tensor.numel()).reshape(tensor.shape) + (index + 1) * 256
            # Encode the index in the bits: casting a large arange to bf16 would hide swapped
            # adjacent elements. These small tensors stay below the bf16 infinity/NaN range.
            assert int(logical_index.max()) < 0x7F80
            if tensor.dtype == torch.bfloat16:
                tensor.view(torch.int16).copy_(logical_index)
            else:
                tensor.copy_(logical_index)
    model.lm.layers[1].mlp.router.register_buffer("expert_bias", torch.arange(4, dtype=torch.float32))
    return model


def _stage_model(full, rank, groups, *, ep=1):
    one = Axis(1, 0, None)
    tp = Axis(2, rank % 2, groups[rank // 2])
    placement = Placement(
        tp=tp, ep=one if ep == 1 else tp, dp=one, pp=Axis(2, rank // 2, groups[2 + rank % 2]),
        etp=tp if ep == 1 else one, cp=one, side="trainer", leaves=8,
    )
    rows = P.StageRows(range(rank // 2, rank // 2 + 1), pre=rank < 2, post=rank >= 2)
    model = _meta(full.cfg)
    incumbent_shard.slice_stage(model, rows)
    model = incumbent_shard.materialize(incumbent_shard.shard_meta(model, placement, stage_rows=rows), "cpu")
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            tensor.copy_(model.shard_plan[name].slice(full.get_parameter(name)))
    if rank >= 2:
        model.get_submodule("lm.layers.1.mlp.router").register_buffer(
            "expert_bias", full.lm.layers[1].mlp.router.expert_bias.clone()
        )
    return model


def _gather_case(rank, groups, full, case):
    """One case, inside an already-initialised 4-rank gloo world. Raises on any disagreement."""
    model = _stage_model(full, rank, groups, ep=2 if case in ("source_ep", "agree_ep") else 1)
    maps = {
        "recut": (4, [0, 1, 2, 3]),
        "permuted": (4, [3, 0, 1, 2]),
        "agree": (4, [0, 1, 0, 1]),
        "agree_ep": (4, [0, 1, 0, 1]),
        "matched_tp": (2, [0, 1, 0, 1]),
        "full": (1, [0, 0, 0, 0]),
        "mixed": (2, [0, 1, 0, 0]),
        "no_buffers": (4, [0, 1, 2, 3]),
        "source_ep": (4, [0, 1, 2, 3]),
    }
    if case in ("destination_ep", "one_column_ep"):
        ep_rank = rank // 2 if case == "destination_ep" else int(rank == 2)
        dst = api.destination(
            PlacementSpec(tp=4, ep=2, dp=1, leaves=8, side="engine", etp=1),
            rank=rank % 2, ep_rank=ep_rank,
        )
    elif case in ("destination_tp", "invalid_tp"):
        dst = _dst(2 if rank < 2 else (3 if case == "invalid_tp" else 4), rank % 2)
    else:
        tp, ranks = maps[case]
        dst = _dst(tp, ranks[rank])
    if case in ("source_ep", "destination_ep", "one_column_ep", "destination_tp", "invalid_tp"):
        # Refuse on every source rank before any tensor collective, including the column
        # that agrees when its neighboring column asks for an unsupported EP difference.
        with (
            patch.object(api, "weights", side_effect=AssertionError("opened a refused weight stream")),
            pytest.raises(ShardError, match="TP degrees" if case.endswith("tp") else "EP"),
        ):
            list(pipeline_gathered_weights(model, dst=dst, device="cpu"))
        return

    kwargs = {"synced_buffers": ()} if case == "no_buffers" else {}
    expected = list(api.weights(full, dst=dst, **kwargs))
    recut = case not in ("agree", "agree_ep", "matched_tp", "full")
    gathered_full = []
    broadcast_shapes = []

    def gather(local, spec, group):
        tensor = original_gather(local, spec, group)
        gathered_full.append(weakref.ref(tensor))
        return tensor

    original_gather = S.gather_full

    def broadcast(tensor, **kwargs):
        broadcast_shapes.append(tuple(tensor.shape))
        return original_broadcast(tensor, **kwargs)

    original_broadcast = dist.broadcast
    with (
        patch.object(api, "weights", wraps=api.weights) as weights,
        patch.object(S, "gather_full", side_effect=gather) as source_gathers,
        patch.object(dist, "broadcast", new=broadcast),
    ):
        stream = pipeline_gathered_weights(model, dst=dst, device="cpu", **kwargs)
        for (name, tensor), (want_name, want) in zip(stream, expected, strict=True):
            assert name == want_name
            assert tensor.shape == want.shape and tensor.dtype == want.dtype
            assert tensor.contiguous().view(torch.uint8).numpy().tobytes() == (
                want.contiguous().view(torch.uint8).numpy().tobytes()
            ), (rank, name)
            if recut and name in full.shard_plan and tensor.shape != full.get_parameter(name).shape:
                # Bucketing the result must not retain a full tensor through a contiguous
                # column view or through the suspended source iterator.
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
                assert all(ref() is None for ref in gathered_full), (rank, name, "retained full tensor")
        assert weights.call_count == 1
        stream_dst = weights.call_args.kwargs["dst"]
        assert destination_identity(stream_dst) == destination_identity(_dst(1, 0) if recut else dst)
        assert source_gathers.call_count == (
            0 if case == "matched_tp" else sum(s.ep_local and s.sharded for s in model.shard_plan.values())
        )
        assert len(broadcast_shapes) == len(expected)
        assert broadcast_shapes == [
            tuple(full.get_parameter(name).shape) if recut and name in full.shard_plan else tuple(tensor.shape)
            for name, tensor in expected
        ]


def _gather_worker(rank, store, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=WORLD, timeout=timedelta(seconds=60)
    )
    try:
        # TP is innermost. Every process creates groups in the same global order.
        groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3], [0, 2], [1, 3])]
        full = _full_model()
        halted = None
        for case in CASES:
            if halted:
                out[(rank, case)] = halted
                continue
            try:
                _gather_case(rank, groups, full, case)
                error = None
            except BaseException:  # noqa: BLE001 - reported to the parent, not swallowed
                error = traceback.format_exc()
            out[(rank, case)] = error
            # Agree on whether to continue. A rank that failed mid-collective has left the others
            # inside one, so carrying on would report this failure thirteen more times as timeouts.
            flag = torch.tensor([1 if error else 0])
            try:
                dist.all_reduce(flag)
            except BaseException as exc:  # noqa: BLE001
                out[(rank, case)] = error or f"the world desynchronised after this case: {exc!r}"
                flag = torch.tensor([1])
            if int(flag):
                halted = f"not run: case {case!r} failed on some rank and the world was stopped"
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def gathered(tmp_path_factory):
    # A file rendezvous rather than a bind/close free-port probe, which races other jobs on this
    # node before rank 0 starts.
    store = str(tmp_path_factory.mktemp("pp-gather-rendezvous") / "store")
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    out = manager.dict()
    procs = [ctx.Process(target=_gather_worker, args=(rank, store, out)) for rank in range(WORLD)]
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(timeout=max(0, deadline - time.monotonic()))
        alive = [p.is_alive() for p in procs]
        results = dict(out)
        codes = [p.exitcode for p in procs]
        yield {"results": results, "codes": codes, "alive": alive}
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)


def test_the_four_rank_world_started_and_exited_cleanly(gathered):
    assert not any(gathered["alive"]), "pipeline weight gather timed out"
    assert gathered["codes"] == [0] * WORLD, gathered["codes"]


@pytest.mark.parametrize("case", CASES)
def test_pipeline_stream_matches_full_model_cut_for_each_recipient(gathered, case):
    for rank in range(WORLD):
        assert (rank, case) in gathered["results"], f"rank {rank} recorded no result for {case!r}"
        assert gathered["results"][(rank, case)] is None, gathered["results"][(rank, case)]
