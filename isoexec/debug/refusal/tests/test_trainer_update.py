import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.debug.refusal import trainer_update as u


def fixture(root, rank=0):
    stage = torch.nn.Module()
    for name, replicated, partial in [("complete", True, False), ("partial", True, True), ("sharded", False, False)]:
        p = torch.nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(2, 4))
        p.isoexec_tp_replicated = replicated
        p.reduce_grad_over_tp = partial
        p.main_grad = torch.ones_like(p)
        stage.register_parameter(name, p)
    size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    stage.unified = SimpleNamespace(placement=SimpleNamespace(tp=SimpleNamespace(group=None, size=size)))
    stage._isoexec_trainer_sync = {"weight_version": "run:1", "artifact_dir": str(root / f"rank{rank}" / "step1")}
    models = list(stage.parameters())
    shards = [torch.nn.Parameter(p.detach().reshape(-1)[2:6].clone()) for p in models]
    masters = [torch.nn.Parameter(p.detach().clone()) for p in shards]
    inner = SimpleNamespace(
        state={
            p: {"step": torch.tensor(4.0), "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.ones_like(p)}
            for p in shards
        },
        gpu_params_map_cpu_copy=dict(zip(shards, masters, strict=True)),
        cpu_copy_map_grad={p: torch.ones_like(p) for p in masters},
    )
    opt = SimpleNamespace(
        ddp_config=SimpleNamespace(overlap_grad_reduce=False),
        config=SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=True),
        model_fp32_groups=[models],
        shard_fp32_groups=[shards],
        model_float16_groups=[],
        shard_float16_groups=[],
        optimizer=inner,
        model_param_gbuf_map=dict.fromkeys(models),
        buffers=[SimpleNamespace(param_index_map=dict.fromkeys(models))],
        _get_model_param_range_map=lambda p: {"param": SimpleNamespace(start=2, end=6)},
    )
    return stage, opt


def advance(opt):
    for state in opt.optimizer.state.values():
        state["step"].add_(1)


def test_selection_owned_intervals_and_current_cpu_gradient(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage, opt = fixture(tmp_path)
    state = {}
    tensors, layout = u._collect(stage, opt, "before-finalize", state)
    assert set(tensors) == {"complete/gradient"}
    assert layout["partial"]["status"] == "partial-gradient-excluded"
    assert "sharded" not in layout
    tensors, layout = u._collect(stage, opt, "after-finalize", state)
    assert torch.equal(tensors["complete/owned-gradient"], stage.complete.main_grad.reshape(-1)[2:6])
    assert "partial/owned-gradient" in tensors
    assert layout["complete"]["interval"] == [2, 6]
    advance(opt)
    tensors, layout = u._collect(stage, opt, "after-step", state)
    assert "complete/cpu-input-gradient" in tensors
    assert layout["complete"]["update_status"] == "advanced"


def test_skipped_counter_never_claims_old_buffer(tmp_path):
    stage, opt = fixture(tmp_path)
    state = {}
    u._collect(stage, opt, "after-finalize", state)
    tensors, layout = u._collect(stage, opt, "after-step", state)
    assert not any("cpu-input" in n for n in tensors)
    assert layout["complete"]["update_status"] == "not-advanced"
    assert "not-current" in layout["complete"]["cpu_input_gradient"]


def test_advanced_counter_requires_real_retained_input(tmp_path):
    stage, opt = fixture(tmp_path)
    state = {}
    u._collect(stage, opt, "after-finalize", state)
    advance(opt)
    opt.optimizer.cpu_copy_map_grad.clear()
    with pytest.raises(ValueError, match="retained input gradient"):
        u._collect(stage, opt, "after-step", state)


def test_empty_selection_and_missing_native_parameter_refuse(tmp_path):
    stage, opt = fixture(tmp_path)
    del opt.buffers[0].param_index_map[stage.complete]
    with pytest.raises(ValueError, match="absent from native"):
        u._collect(stage, opt, "before-finalize", {})
    for p in stage.parameters():
        p.isoexec_tp_replicated = False
    with pytest.raises(ValueError, match="no trainable parameters"):
        u._collect(stage, opt, "before-finalize", {})


def test_nonowned_selected_parameter_has_full_buffer_coverage(tmp_path):
    stage, opt = fixture(tmp_path)
    del opt.model_param_gbuf_map[stage.complete]
    opt.model_fp32_groups[0].pop(0)
    opt.shard_fp32_groups[0].pop(0)
    state = {}
    tensors, _ = u._collect(stage, opt, "before-finalize", state)
    assert "complete/gradient" in tensors
    tensors, layout = u._collect(stage, opt, "after-finalize", state)
    assert layout["complete"]["status"] == "not-owned"
    assert not any(n.startswith("complete/") for n in tensors)
    advance(opt)
    tensors, _ = u._collect(stage, opt, "after-step", state)
    assert "complete/model" in tensors


def test_lazy_state_initialization_and_changed_owner(tmp_path):
    stage, opt = fixture(tmp_path)
    opt.optimizer.state.clear()
    state = {}
    u._collect(stage, opt, "after-finalize", state)
    for shard in opt.shard_fp32_groups[0]:
        opt.optimizer.state[shard] = {"step": torch.tensor(1.0), "exp_avg": torch.zeros_like(shard)}
    _, layout = u._collect(stage, opt, "after-step", state)
    assert layout["complete"]["update_status"] == "advanced"
    shard = opt.shard_fp32_groups[0][0]
    opt.optimizer.gpu_params_map_cpu_copy[shard] = torch.nn.Parameter(torch.ones_like(shard))
    with pytest.raises(ValueError, match="mapping changed"):
        u._collect(stage, opt, "after-step", state)


def test_scalar_hash_and_bounded_noncontiguous_scratch(monkeypatch):
    monkeypatch.setattr(u, "SCRATCH_BYTES", 32)
    original, sizes = u.hash_tensors, []

    def measured(items):
        items = list(items)
        sizes.append(sum(t.numel() * t.element_size() for _, t in items))
        return original(items)

    monkeypatch.setattr(u, "hash_tensors", measured)
    views, hashes, nonfinite = u._fingerprint(
        {"counter": torch.tensor(5.0), "slice": torch.arange(128.0).reshape(8, 16)[:, ::2]}
    )
    assert set(views) == set(hashes)
    assert not nonfinite
    assert max(sizes) <= 32


def test_update_phase_and_workspace_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage, opt = fixture(tmp_path)
    with pytest.raises(Refusal, match="out of order"):
        u.check_update(stage, opt, "after-step")
    stage, opt = fixture(Path("/home/ray/default"))
    with pytest.raises(Refusal, match="escapes configured root"):
        u.check_update(stage, opt, "before-finalize")


def test_clean_and_failed_updates_remain_available(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage, opt = fixture(tmp_path)
    for update in range(1, 5):
        for phase in u._PHASES:
            if phase == "after-step":
                advance(opt)
            receipt = u.check_update(stage, opt, phase)
            assert receipt["verdict"] == "clean"
        if update == 1:
            (Path(receipt["artifact_dir"]) / "mismatch").touch()
    assert {p.name for p in (tmp_path / "rank0").glob("update*")} == {
        "update1", "update2", "update3", "update4"
    }


def _distributed(rank, directory):
    import os

    import torch.distributed as dist

    root = Path(directory)
    os.environ["ISOEXEC_REFUSAL_ROOT"] = directory
    dist.init_process_group("gloo", init_method=f"file://{root}/rendezvous", rank=rank, world_size=2)
    try:
        for mode in (
            "clean",
            "tp1",
            "gradient",
            "nonfinite",
            "finalized",
            "moment",
            "dump-fails",
            "layout",
            "shape",
            "persist-fails",
        ):
            stage, opt = fixture(root / mode, rank)
            original_save = torch.save
            original_persist = u._persist
            if mode == "persist-fails" and rank == 1:

                def failed_persist(*args, **kwargs):
                    raise OSError("planted metadata failure")

                u._persist = failed_persist
            if mode == "tp1":
                stage.unified.placement.tp.size = 1
                stage.complete.main_grad.add_(rank)
            if mode in ("gradient", "dump-fails") and rank == 1:
                stage.complete.main_grad.reshape(-1).view(torch.int32)[0] ^= 1
            if mode == "dump-fails" and rank == 1:

                def broken(*args, **kwargs):
                    raise OSError("planted dump failure")

                torch.save = broken
            if mode == "nonfinite":
                stage.complete.main_grad[0, 0] = float("nan")
            if mode == "layout" and rank == 1:
                stage.complete.isoexec_tp_replicated = False
            if mode == "shape" and rank == 1:
                stage.complete.main_grad = torch.ones(8)
            caught, receipt = False, None
            try:
                for phase in u._PHASES:
                    if phase == "after-finalize":
                        # Intentionally different invalid reduce-scatter regions must not fail.
                        stage.complete.main_grad.reshape(-1)[0] = float(rank)
                        if mode == "finalized" and rank == 1:
                            stage.complete.main_grad.reshape(-1)[3] += 1
                    if phase == "after-step":
                        advance(opt)
                        if mode == "moment" and rank == 1:
                            first = opt.shard_fp32_groups[0][0]
                            opt.optimizer.state[first]["exp_avg"][0] += 1
                    receipt = u.check_update(stage, opt, phase)
            except Refusal:
                caught = True
                receipt = stage._isoexec_trainer_update
            finally:
                torch.save = original_save
                u._persist = original_persist
            assert caught == (mode not in ("clean", "tp1")), (mode, receipt)
            assert receipt is not None
            if mode not in ("clean", "tp1"):
                assert receipt["failures"] or mode == "persist-fails"
                if mode == "persist-fails":
                    assert "planted metadata failure" in receipt["persistence_errors"][1]
                    if rank == 0:
                        saved = json.loads((Path(receipt["artifact_dir"]) / "before-finalize.json").read_text())
                        assert saved["verdict"] == "trainer-update-diagnostic-failure"
                        assert saved["persistence_errors"] == receipt["persistence_errors"]
                elif mode != "layout" or rank == 0:
                    assert receipt["dumps"], (mode, receipt)
                for dump in receipt.get("dumps", []):
                    assert dump["dump_matches_capture"]
                    if mode == "dump-fails" and rank == 1:
                        assert "planted dump failure" in dump["dump_error"]
                    else:
                        saved = torch.load(dump["tensor_file"], weights_only=True)
                        key = dump["tensor"]
                        assert u.hash_tensors([(key, saved["tensor"])])[key] == dump["captured"]
            output = root / mode / f"result{rank}.json"
            output.write_text(json.dumps({"caught": caught, "phase": receipt["phase"]}))
    finally:
        dist.destroy_process_group()


def test_two_rank_real_rendezvous_and_all_replica_dumps(tmp_path):
    torch.multiprocessing.spawn(_distributed, args=(str(tmp_path),), nprocs=2, join=True)
    for mode, phase in [
        ("gradient", "before-finalize"),
        ("nonfinite", "before-finalize"),
        ("finalized", "after-finalize"),
        ("moment", "after-step"),
        ("dump-fails", "before-finalize"),
        ("layout", "before-finalize"),
        ("shape", "before-finalize"),
        ("persist-fails", "before-finalize"),
    ]:
        for rank in range(2):
            result = json.loads((tmp_path / mode / f"result{rank}.json").read_text())
            assert result == {"caught": True, "phase": phase}
