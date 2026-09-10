"""Two-rank proof of original torch/PyNccl channel options and communication.

Run with the pinned Python via torch.distributed.run --standalone
--nproc-per-node=2, on two available GPUs. Artifacts must be outside the workspace.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    if output.is_relative_to("/home/ray/default"):
        raise ValueError("--out must be outside /home/ray/default")
    output.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.distributed as dist
    from isoexec.runtimes.vllm.nccl_channels import channel_receipts, install_engine_channel_policy

    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    # Reproduce the formerly asymmetric inherited engine pin. Installation must
    # clear it before the first communicator can cache its process environment.
    if rank == 1:
        os.environ["NCCL_ALGO"] = "allreduce:tree"
        os.environ["NCCL_MAX_NCHANNELS"] = "16"
    install_engine_channel_policy()
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        if dist.get_world_size() != 2:
            raise ValueError("gate requires exactly two ranks")
        original = dist.new_group([0, 1], backend="nccl")
        values = torch.tensor([rank + 1], dtype=torch.float32, device=device)
        dist.all_reduce(values, group=original)
        assert values.item() == 3
        cpu = dist.new_group([0, 1], backend="gloo")
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        communicator = PyNcclCommunicator(cpu, device=device)
        values.fill_(rank + 1)
        result = communicator.all_reduce(values)
        torch.cuda.synchronize(device)
        assert result is not None and result.item() == 3
        receipts = channel_receipts()
        assert [item["backend"] for item in receipts] == ["torch", "torch", "pynccl"]
        assert all((item["min_ctas"], item["max_ctas"]) == (1, 16) for item in receipts)
        report = {"result": "PASS", "rank": rank, "all_reduce": result.item(),
                  "process_pins": {key: os.environ.get(key) for key in
                                   ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")},
                  "communicators": receipts}
        assert all(value is None for value in report["process_pins"].values())
        (output / f"rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
        dist.barrier(device_ids=[device.index])
        print(json.dumps(report), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
