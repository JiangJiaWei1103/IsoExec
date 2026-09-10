#!/usr/bin/env python3
"""Reserve Ray GPUs and run the real SkyRL Megatron/vLLM receiver gate."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

import ray


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--env", type=Path, default=Path("/mnt/local_store/isoexec-bringup/env.sh"))
    p.add_argument("--transport", choices=("ipc", "nccl"), default="ipc")
    p.add_argument("--gate", choices=("receiver", "train"), default="receiver")
    a = p.parse_args()
    if not a.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        p.error("--out must be under /mnt/local_store")
    a.out.mkdir(parents=True, exist_ok=True)
    gate = Path(__file__).resolve().parents[2] / f"examples/validation/gate_skyrl_{a.gate}.py"
    ray.init(address="auto", log_to_driver=False)

    @ray.remote(num_gpus=2 if a.transport == "nccl" and a.gate == "receiver" else 1, num_cpus=2)
    class Gate:
        def run(self):
            ids = [str(int(x)) for x in ray.get_gpu_ids()]
            args = [str(gate), "--ckpt", a.checkpoint, "--out", str(a.out)]
            if a.gate == "receiver":
                args += ["--transport", a.transport]
            if a.transport == "nccl" and a.gate == "receiver":
                args += ["--engine-gpu", ids[1]]
            command = f'source {shlex.quote(str(a.env))}\nexec "$PY" {shlex.join(args)}'
            with (a.out / "run.log").open("w") as log:
                result = subprocess.run(
                    ["bash", "-c", command],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids)),
                )
            return {
                "ray_assigned_gpus": ids,
                "exit_code": result.returncode,
                "checkpoint": a.checkpoint,
                "transport": a.transport,
            }

    actor = Gate.remote()
    try:
        receipt = ray.get(actor.run.remote())
        (a.out / "launcher.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
        raise SystemExit(receipt["exit_code"])
    finally:
        ray.kill(actor)
        ray.shutdown()


if __name__ == "__main__":
    main()
