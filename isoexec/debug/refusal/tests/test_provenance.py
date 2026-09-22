from types import SimpleNamespace

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.debug.refusal import provenance as p
from isoexec.runtimes.parallel import LocalSpec


def spec(ranges, *, name="w", shape=(8, 6), dim=0, held=True):
    return LocalSpec(name, shape, None, dim, tuple(ranges), "bf16", 4, ep_local=held)


def local(full, s):
    return full if s.dim is None else torch.cat([full.narrow(s.dim, lo, hi - lo) for lo, hi in s.ranges], dim=s.dim)


def verify_fragments(source, targets, full, *, limit=256 << 20):
    plan = p.IntersectionPlan(source, targets)
    expected = {}
    for rank, src in enumerate(source):
        values = p.fingerprints(
            plan.views([(n, local(full, s)) for n, s in src.items() if s.ep_local], rank, source=True),
            scratch_bytes=limit,
        )
        for fid, digest in values.items():
            assert fid not in expected or expected[fid] == digest
        expected.update(values)
    for rank, dst in enumerate(targets):
        values = p.fingerprints(
            plan.views([(n, local(full, s)) for n, s in dst.items() if s.ep_local], rank, source=False),
            scratch_bytes=limit,
        )
        assert values == {fid: expected[fid] for fid in values}
    return plan


def test_two_source_kv_and_duplicate_dp():
    source = [{"w": spec([(lo, lo + 2)])} for lo in (0, 2, 4, 6)] * 2
    targets = [{"w": spec([(lo, lo + 4)])} for lo in (0, 0, 0, 0, 4, 4, 4, 4)]
    plan = verify_fragments(source, targets, torch.arange(48).reshape(8, 6))
    assert plan.multisource_targets == 8


@pytest.mark.parametrize("dim", [0, 1])
def test_segmented_and_noncontiguous(dim):
    source = [
        {"w": spec([(0, 1), (2, 3), (4, 5)], dim=dim, shape=(6, 6))},
        {"w": spec([(1, 2), (3, 4), (5, 6)], dim=dim, shape=(6, 6))},
    ]
    targets = [{"w": spec([(0, 6)], dim=dim, shape=(6, 6))}]
    verify_fragments(source, targets, torch.arange(36).reshape(6, 6), limit=32)


def test_ep_owner_whole_to_row_shards():
    source = [{"w": spec([], dim=None)}, {"w": spec([], held=False)}]
    targets = [{"w": spec([(lo, lo + 3)], dim=1)} for lo in (0, 3)]
    verify_fragments(source, targets, torch.arange(48).reshape(8, 6), limit=32)


def test_missing_coverage_refuses():
    with pytest.raises(Refusal, match="uncovered destination"):
        p.IntersectionPlan([{"w": spec([(0, 2)])}], [{"w": spec([(0, 4)])}])


@pytest.mark.parametrize("report_stage", [False, True])
def test_model_plan_accepts_complete_serial_source_with_or_without_stage_rows(monkeypatch, report_stage):
    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.runtimes import parallel
    from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
    from isoexec.schema import PlacementSpec, decoder_rows

    config = tiny_configs()["tiny_moe"]
    rows = parallel.StageRows(range(len(decoder_rows(config))), True, True) if report_stage else None
    model = _meta(config)
    if rows is not None:
        parallel.slice_stage(model, rows)
    parallel.shard_meta(model, _placement(1, 0, side="trainer"), stage_rows=rows)
    destination = api.destination(PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1))
    monkeypatch.setattr(p, "exchange", lambda value, _tag: [value])

    plan = p.model_plan(model, destination)
    assert set(plan.source[0]) == set(plan.target[0])
    assert plan.fragments


@pytest.mark.parametrize("bad_stage", [
    lambda n: (range(0, n - 1), True, True),
    lambda n: (range(1, n), True, True),
    lambda n: (range(0, n, 2), True, True),
    lambda n: (range(0, n), False, True),
    lambda n: (range(0, n), True, False),
    lambda n: (range(0, n), 1, True),
])
def test_model_plan_refuses_incomplete_or_malformed_serial_stage_rows(monkeypatch, bad_stage):
    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.runtimes import parallel
    from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
    from isoexec.schema import PlacementSpec, decoder_rows

    config = tiny_configs()["tiny_moe"]
    n_rows = len(decoder_rows(config))
    model = _meta(config)
    parallel.shard_meta(model, _placement(1, 0, side="trainer"))
    destination = api.destination(PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1))
    stage = parallel.StageRows(*bad_stage(n_rows))
    metadata = (p._bare(model.placement), p._bare(destination), [], stage)
    monkeypatch.setattr(p, "exchange", lambda _value, _tag: [(metadata, None)])

    with pytest.raises(Refusal, match="serial source has incomplete pipeline stage rows"):
        p.model_plan(model, destination)


def test_model_plan_uses_disjoint_pipeline_stage_ownership(monkeypatch):
    from dataclasses import replace

    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.runtimes import parallel as parallel
    from isoexec.runtimes.tests.test_shard_names_cpu import _meta, _placement
    from isoexec.schema import Axis, PlacementSpec, decoder_rows

    config = tiny_configs()["tiny_moe"]
    n_rows = len(decoder_rows(config))
    split = n_rows // 2
    stages = [parallel.StageRows(range(0, split), True, False),
              parallel.StageRows(range(split, n_rows), False, True)]
    models = []
    for rank, rows in enumerate(stages):
        placement = replace(_placement(1, 0, side="trainer"), pp=Axis(2, rank))
        model = _meta(config)
        parallel.slice_stage(model, rows)
        models.append(parallel.shard_meta(model, placement, stage_rows=rows))
    destination = api.destination(PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1))
    peers = [
        (
            (p._bare(model.placement), p._bare(destination),
             [(name, tuple(tensor.shape), str(tensor.dtype)) for name, tensor in model.named_buffers()],
             parallel.stage_rows_of(model)),
            None,
        )
        for model in models
    ]
    monkeypatch.setattr(p, "exchange", lambda _value, tag: peers if tag == "provenance-layout" else None)

    plan = p.model_plan(models[0], destination)
    source_names = [set(stage) for stage in plan.source]
    advertised = [{name for name, _dtype, _shape in api.weights_metadata(model, dst=destination)} for model in models]
    assert source_names == advertised
    assert source_names[0].isdisjoint(source_names[1])
    assert source_names[0] | source_names[1] == set(plan.target[0])
    assert set(plan.target[0]) == set(plan.target[1])


def test_noncontiguous_scratch_is_bounded(monkeypatch):
    old = p.hash_tensors
    batches = []

    def measure(items):
        items = list(items)
        batches.append(sum(t.numel() * t.element_size() for _, t in items))
        return old(items)

    monkeypatch.setattr(p, "hash_tensors", measure)
    p.fingerprints([(0, torch.arange(256).reshape(16, 16)[:, ::2]), (1, torch.ones(12, 9))], scratch_bytes=64)
    assert max(batches) <= 64
    assert len(batches) > 1


def test_bitflip_dumps_actual_tensor_and_refuses(tmp_path):
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}], [{"w": spec([(0, 8)])}])
    stage = SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(tmp_path)})
    proof = p.ReshardProof(stage, plan, 0)
    source = torch.arange(48).reshape(8, 6)
    proof.prepare([("w", source)])
    bad = source.clone()
    bad[3, 2] ^= 1
    proof.check([("w", bad)])
    with pytest.raises(Refusal, match="reshard-provenance"):
        proof.finish()
    saved = torch.load(tmp_path / "bad-reshard-1.pt", weights_only=True)
    assert torch.equal(saved["tensor"], bad)
    assert stage._isoexec_trainer_sync["provenance"]["verdict"] == "reshard-provenance-mismatch"


@pytest.mark.parametrize("dump_fails", [False, True])
def test_duplicate_dp_disagreement_refuses_before_output(tmp_path, monkeypatch, dump_fails):
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}] * 2, [{"w": spec([(0, 8)])}] * 2)
    stage = SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(tmp_path)})

    def exchange(value, tag):
        if tag != "provenance-source":
            return [value, value]
        digest, error, payload = value
        fid, fingerprint = next(p._RECORD.iter_unpack(payload))
        changed = p._RECORD.pack(fid, bytes([fingerprint[0] ^ 1]) + fingerprint[1:])
        return [value, (digest, error, changed)]

    monkeypatch.setattr(p, "exchange", exchange)
    if dump_fails:
        monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("source disk broke")))
    with pytest.raises(Refusal, match="reshard-provenance"):
        p.ReshardProof(stage, plan, 0).prepare([("w", torch.arange(48).reshape(8, 6))])
    assert "duplicate source replicas disagree" in (tmp_path / "provenance.json").read_text()
    report = stage._isoexec_trainer_sync["provenance"]
    assert set(report["source_conflicts"][0]["replica_fingerprints"]) == {0, 1}
    dump = report["source_dumps"][0]
    assert dump["rank"] == 0  # The first replica must also be captured, not only later mismatching ranks.
    assert dump["dump_matches_capture"]
    if dump_fails:
        assert "source disk broke" in dump["dump_error"]
        assert "tensor_file" not in dump
        assert (tmp_path / "provenance-source.bin").exists()
    else:
        assert torch.equal(torch.load(dump["tensor_file"], weights_only=True)["tensor"], torch.arange(48).reshape(8, 6))


def test_source_dump_reports_change_after_capture(tmp_path, monkeypatch):
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}] * 2, [{"w": spec([(0, 8)])}] * 2)
    stage = SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(tmp_path)})
    source = torch.arange(48).reshape(8, 6)

    def exchange(value, tag):
        if tag != "provenance-source":
            return [value, value]
        digest, error, _payload = value
        source[0, 0] ^= 1
        changed = p.fingerprints([(0, source)])[0]
        return [value, (digest, error, p._RECORD.pack(0, changed))]

    monkeypatch.setattr(p, "exchange", exchange)
    with pytest.raises(Refusal, match="reshard-provenance"):
        p.ReshardProof(stage, plan, 0).prepare(iter([("w", source)]))
    dump = stage._isoexec_trainer_sync["provenance"]["source_dumps"][0]
    assert not dump["dump_matches_capture"]
    assert torch.equal(torch.load(dump["tensor_file"], weights_only=True)["tensor"], source)


def test_persistence_failure_preserves_original_refusal(tmp_path, monkeypatch):
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}], [{"w": spec([(0, 8)])}])
    proof = p.ReshardProof(SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(tmp_path)}), plan, 0)
    proof.prepare([("w", torch.zeros(8, 6))])
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk broke")))
    proof.check([("w", torch.ones(8, 6))])
    monkeypatch.setattr(proof, "_write", lambda: (_ for _ in ()).throw(OSError("metadata broke")))
    with pytest.raises(Refusal, match="reshard-provenance") as error:
        proof.finish()
    assert any("metadata broke" in n for n in error.value.__notes__)
    assert "disk broke" in proof.failures[0]["dump_error"]


def _distributed_proof(rank, directory, mode):
    import json
    from pathlib import Path

    import torch.distributed as dist

    root = Path(directory)
    dist.init_process_group("gloo", init_method=f"file://{root}/rendezvous", rank=rank, world_size=2)
    path = root / f"rank{rank}"
    path.mkdir()
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}] * 2, [{"w": spec([(0, 8)])}] * 2)
    proof = p.ReshardProof(SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(path)}), plan, rank)
    source = torch.arange(48).reshape(8, 6)
    if mode in ("source", "source_dump") and rank == 1:
        source[0, 0] ^= 1
    if mode == "source_dump" and rank == 1:

        def fail_dump(*args, **kwargs):
            raise OSError("rank1 source dump failure")

        torch.save = fail_dump
    if mode == "write" and rank == 1:

        def fail_write():
            raise OSError("rank1 disk failure")

        proof._write = fail_write
    status = None
    try:
        proof.prepare([("w", source)])
        output = source.clone()
        if mode == "output" and rank == 1:
            output[0, 0] ^= 1
        proof.check([("w", output)])
        proof.finish()
    except Refusal as exc:
        status = str(exc)
    (path / "status.json").write_text(json.dumps({"refusal": status}))
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["output", "source", "source_dump", "write"])
def test_single_rank_failure_refuses_every_rank_without_deadlock(tmp_path, mode):
    import json

    torch.multiprocessing.start_processes(_distributed_proof, args=(str(tmp_path), mode), nprocs=2, start_method="spawn")
    assert all(json.loads((tmp_path / f"rank{r}" / "status.json").read_text())["refusal"] for r in range(2))
    if mode in ("source", "source_dump"):
        for rank in range(2):
            report = json.loads((tmp_path / f"rank{rank}" / "provenance.json").read_text())
            dump = report["source_dumps"][0]
            expected = torch.arange(48).reshape(8, 6)
            expected[0, 0] ^= rank
            assert dump["rank"] == rank and dump["dump_matches_capture"]
            if mode == "source_dump" and rank == 1:
                assert "rank1 source dump failure" in dump["dump_error"]
            else:
                assert torch.equal(torch.load(dump["tensor_file"], weights_only=True)["tensor"], expected)
            assert set(report["source_conflicts"][0]["replica_fingerprints"]) == {"0", "1"}


def test_duplicate_output_is_not_silent(tmp_path):
    plan = p.IntersectionPlan([{"w": spec([(0, 8)])}], [{"w": spec([(0, 8)])}])
    proof = p.ReshardProof(SimpleNamespace(_isoexec_trainer_sync={"artifact_dir": str(tmp_path)}), plan, 0)
    tensor = torch.zeros(8, 6)
    proof.prepare([("w", tensor)])
    proof.check([("w", tensor)])
    proof.check([("w", tensor)])
    with pytest.raises(Refusal, match="reshard-provenance"):
        proof.finish()
