"""Share one four-GPU process group across the decode correctness checks."""

import datetime
import json
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, world, port):
    phase = os.environ.get("ISOEXEC_DECODE_GPU_PHASE", "all")
    if phase not in ("all", "reductions"):
        raise ValueError("GPU phase must be all or reductions")
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=35))
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    import pik.allreduce as canonical

    from isoexec.ops.collectives.pik import allreduce as dotted

    assert canonical is dotted, "validation must use the runtime's canonical PIK registries"
    status = torch.zeros((), device="cuda", dtype=torch.int32)
    if rank == 0 and phase == "all":
        import importlib.metadata

        import pytest
        import triton

        print("VERSIONS=" + json.dumps({"torch": torch.__version__, "triton": triton.__version__,
              "cuda": torch.version.cuda, "sglang": importlib.metadata.version("sglang"),
              "gpu": torch.cuda.get_device_name()}), flush=True)
        paths = [
            "isoexec/runtimes/sglang/tests/test_residual_norm_gpu.py",
            "isoexec/ops/gdn/conv_sm90/tests/test_update_strides_gpu.py",
            "isoexec/ops/gdn/gdn_cpr_sm90/tests/test_decode_qkv_graph_gpu.py",
            "isoexec/ops/gdn/conv_sm90/tests/test_conv_sm90_gpu.py::test_hazards_nonfinite_signed_zero_subnormal",
            "isoexec/ops/gdn/conv_sm90/tests/test_conv_sm90_gpu.py::test_split_points_state_roundtrip_and_decode",
        ]
        code = pytest.main(["-q", "-s", "-x", "-p", "no:cacheprovider", *paths])
        status.fill_(int(code))
    dist.broadcast(status, src=0)
    if status.item():
        raise AssertionError("single-device kernel parity checks failed")
    from isoexec.ops.collectives.tests.test_byte_gather_gpu import check_group as check_gathers
    from isoexec.ops.collectives.tests.test_pik_bounded_fused_gpu import check_group as check_reductions

    if phase == "all":
        check_gathers(rank, world, dist.group.WORLD)
    check_reductions(rank, world, dist.group.WORLD,
                     short=os.environ.get("ISOEXEC_DECODE_GPU_SHORT", "0") == "1")
    dist.barrier()
    torch.cuda.synchronize()
    if rank == 0:
        print("DECODE_FIXED_COST=" + json.dumps({"world": world, "phase": phase, "bitwise": "passed",
              "add_rms_norm": "passed" if phase == "all" else "not_run",
              "conv_strides": "passed" if phase == "all" else "not_run",
              "GDN_packed_decode": "passed" if phase == "all" else "not_run",
              "byte_gather": "passed" if phase == "all" else "not_run",
              "bounded_fused_allreduce": "passed"}), flush=True)
    dist.destroy_process_group()


def main():
    if torch.cuda.device_count() < 4:
        raise RuntimeError("four SM90 GPUs are required; a skip cannot pass")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(4, port), nprocs=4, join=True)


if __name__ == "__main__":
    main()
