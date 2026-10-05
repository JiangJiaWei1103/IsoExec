"""Live GPU pairing and the destination gate, without Ray, CUDA or vLLM."""

from copy import deepcopy
from types import SimpleNamespace as NS
from typing import cast

import pytest
import torch

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import SENTINEL_HANDSHAKE, encode_json
from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver
from isoexec.integrations.skyrl.tests.test_applied_weight_receiver_cpu import Wrapper, payload
from isoexec.schema import Placement


def identity(tp_rank=0, tp=2, ep_rank=0, ep=4):
    return {"tp": [tp_rank, tp], "ep": [ep_rank, ep]}


def reports():
    # Neither HTTP response order nor worker-list order is a rank-to-GPU map.
    return {
        "server-dp1": [
            {"gpu_uuid": "gpu-b", "destination": identity(1, 2, 3, 4), "pp": [0, 1]},
            {"gpu_uuid": "gpu-d", "destination": identity(0, 2, 2, 4), "pp": [0, 1]},
        ],
        "server-dp0": [
            {"gpu_uuid": "gpu-c", "destination": identity(1, 2, 1, 4), "pp": [0, 1]},
            {"gpu_uuid": "gpu-a", "destination": identity(0, 2, 0, 4), "pp": [0, 1]},
        ],
    }


def pair(uuids, workers):
    from isoexec.integrations.skyrl.placement import pair_colocated_destinations

    return pair_colocated_destinations(uuids, workers, tp=2, ep=4, dp=2, pp=1, num_engines=1)


def test_destination_is_paired_by_uuid_and_live_axes_not_list_position():
    assert pair(["gpu-a", "gpu-b", "gpu-c", "gpu-d"], reports()) == [
        identity(0, 2, 0, 4),
        identity(1, 2, 3, 4),
        identity(1, 2, 1, 4),
        identity(0, 2, 2, 4),
    ]


def test_unused_asymmetric_trainers_repeat_a_verified_destination_for_collectives():
    uuids = ["gpu-a", "gpu-b", "gpu-c", "gpu-d"]
    got = pair(uuids + ["unused-0", "unused-1"], reports())
    assert got[4:] == got[:2]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_trainer",
        "duplicate_worker",
        "missing",
        "foreign_gpu",
        "wrong_size",
        "wrong_rank",
        "duplicate_owner",
        "nonprefix",
    ],
)
def test_incomplete_or_ambiguous_pairing_refuses_by_name(fault):
    uuids, workers = ["gpu-a", "gpu-b", "gpu-c", "gpu-d"], reports()
    row = workers["server-dp1"][0]
    if fault == "duplicate_trainer":
        uuids[1] = uuids[0]
    elif fault == "duplicate_worker":
        row["gpu_uuid"] = "gpu-a"
    elif fault == "missing":
        workers.pop("server-dp0")
    elif fault == "foreign_gpu":
        row["gpu_uuid"] = "gpu-elsewhere"
    elif fault == "wrong_size":
        row["destination"]["ep"][1] = 2
    elif fault == "wrong_rank":
        row["destination"]["tp"][0] = 0
    elif fault == "duplicate_owner":
        row["destination"] = identity(1, 2, 1, 4)
    else:
        uuids.insert(0, "unused")
    with pytest.raises(Refusal, match="weight_sync.destination"):
        pair(uuids, workers)


def _worker(destination):
    wrapper = Wrapper()
    placement = NS(
        tp=NS(rank=destination["tp"][0], size=destination["tp"][1]),
        ep=NS(rank=destination["ep"][0], size=destination["ep"][1]),
        pp=NS(rank=0, size=1),
    )
    wrapper.placement = wrapper.core_model.placement = cast(Placement, placement)
    worker = AppliedWeightReceiver()
    worker.model_runner = NS(model=wrapper)
    worker.skyrl_start_weight_update(False)
    return worker


def _header(worker, destination, layout="local", *, legacy=False):
    message = {"handshake": api.handshake(worker.model_runner.model), "weight_version": "pair:1", "layout": layout}
    if not legacy:
        message["destination"] = destination
    return SENTINEL_HANDSHAKE, encode_json(message, device="cpu")


@pytest.mark.parametrize("axis,index,value", [("tp", 0, 1), ("tp", 1, 4), ("ep", 0, 2), ("ep", 1, 8)])
def test_wrong_destination_refuses_before_copy_even_with_identical_shapes(axis, index, value):
    worker = _worker(identity())
    wrong = deepcopy(identity())
    wrong[axis][index] = value
    with pytest.raises(Refusal, match=rf"weight_sync.destination.{axis}"):
        worker._skyrl_load_kernel_weights([_header(worker, wrong), *payload()])
    assert all(torch.count_nonzero(p) == 0 for p in worker.model_runner.model.core_model.parameters())
    assert worker._ix_update is None


@pytest.mark.parametrize(
    "bad", [{}, {"tp": [0, 2]}, {"tp": [False, 2], "ep": [0, 4]}, {"tp": [0, 2], "ep": [4, 4]}, "bad"]
)
def test_malformed_destination_refuses_by_name(bad):
    worker = _worker(identity())
    with pytest.raises(Refusal, match="weight_sync.destination"):
        worker._skyrl_load_kernel_weights([_header(worker, bad)])


def test_correct_local_header_and_live_worker_report(monkeypatch):
    worker = _worker(identity(1, 2, 3, 4))
    worker.skyrl_get_gpu_uuid = lambda: "physical-gpu"
    vars(worker)["vllm_config"] = NS(parallel_config=NS(world_size=2, data_parallel_size=2, data_parallel_index=1))
    # This test owns destination/payload validation. Separate participant tests
    # execute the native group projection; supply that port's explicit result.
    monkeypatch.setattr("isoexec.integrations.skyrl.receiver.worker_identity", lambda *_args:
                        dict(process_id="cpu-fixture", slot_id="dp:1/rpc:1", rpc_core="1"))
    report = worker.isoexec_weight_sync_destination()
    assert report["gpu_uuid"] == "physical-gpu" and report["destination"] == identity(1, 2, 3, 4)
    assert report["pp"] == [0, 1] and report["model_api_version"] == 1
    assert report["expected_rpc_slots"] == ["dp:1/rpc:0", "dp:1/rpc:1"]
    worker._skyrl_load_kernel_weights([_header(worker, identity(1, 2, 3, 4)), *payload()])
    assert worker._ix_update is not None


def test_legacy_local_header_only_admits_an_unsharded_destination():
    for dst in (identity(), identity(0, 1, 1, 2)):
        worker = _worker(dst)
        with pytest.raises(Refusal, match="weight_sync.destination.*missing"):
            worker._skyrl_load_kernel_weights([_header(worker, None, legacy=True)])
    worker = _worker(identity(0, 1, 0, 1))
    worker._skyrl_load_kernel_weights([_header(worker, None, legacy=True)])
    assert worker._ix_update is not None


def test_full_stream_identity_describes_unsharded_bytes_not_the_receivers_placement():
    for legacy in (False, True):
        worker = _worker(identity(1, 2, 3, 4))
        worker._skyrl_load_kernel_weights([_header(worker, identity(0, 1, 0, 1), "full", legacy=legacy)])
        assert worker._ix_update is not None
    worker = _worker(identity())
    with pytest.raises(Refusal, match="weight_sync.destination"):
        worker._skyrl_load_kernel_weights([_header(worker, identity(), "full")])
