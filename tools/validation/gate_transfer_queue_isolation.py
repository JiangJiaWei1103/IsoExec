#!/usr/bin/env python3
"""Prove independent native TransferQueue jobs survive another job exiting."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


def worker(directory, namespace):
    os.environ["TRANSFER_QUEUE_RAY_NAMESPACE"] = namespace
    import ray
    import transfer_queue as tq

    ray.init(
        address="auto",
        namespace=namespace,
        runtime_env={
            "py_executable": sys.executable,
            "env_vars": {"TRANSFER_QUEUE_RAY_NAMESPACE": namespace, "TMPDIR": os.environ["TMPDIR"]},
        },
    )
    try:
        tq.init()
        controller = ray.get_actor("TransferQueueController", namespace=namespace)
        (directory / "ready.json").write_text(json.dumps({"controller": controller._actor_id.hex()}))
        deadline = time.monotonic() + 120
        while not (directory / "probe").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Coordinator never requested probe")
            time.sleep(0.1)
        assert ray.get(controller.get_config.remote(), timeout=10) is not None
        (directory / "pass").touch()
    finally:
        ray.shutdown()


def wait_for(path, processes):
    deadline = time.monotonic() + 90
    while not path.exists():
        if time.monotonic() > deadline or any(p.poll() not in (None, 0) for p in processes):
            raise RuntimeError(f"Isolation gate failed waiting for {path}; inspect sibling logs")
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/local_store/isoexec-bringup"))
    parser.add_argument("--worker")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(Path("/mnt/local_store").resolve()):
        parser.error("--root must be under /mnt/local_store")
    if args.worker:
        worker(root, args.worker)
        return
    run = root / "transfer-queue-isolation" / uuid.uuid4().hex
    children, streams, directories = [], [], []
    try:
        for i in range(2):
            directory = run / str(i)
            directory.mkdir(parents=True)
            directories.append(directory)
            streams.append((directory / "worker.log").open("w"))
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--root",
                        str(directory),
                        "--worker",
                        f"isoexec-tq-test-{uuid.uuid4().hex}",
                    ],
                    stdout=streams[-1],
                    stderr=subprocess.STDOUT,
                )
            )
        for directory in directories:
            wait_for(directory / "ready.json", children)
        ids = [json.loads((d / "ready.json").read_text())["controller"] for d in directories]
        assert ids[0] != ids[1]
        (directories[0] / "probe").touch()
        assert children[0].wait(timeout=20) == 0
        (directories[1] / "probe").touch()
        assert children[1].wait(timeout=20) == 0
        receipt = {
            "PASS": True,
            "distinct_controller_ids": ids,
            "second_job_survives_first_driver_exit": True,
            "logs": str(run),
        }
        (root / "transfer-queue-isolation.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=15)
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
