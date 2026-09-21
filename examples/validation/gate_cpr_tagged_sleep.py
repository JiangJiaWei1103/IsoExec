"""Verify real tagged VMM sleep/wake and retained CUDA graph addresses.

Run in a fresh process on one GPU, with the pinned vLLM environment.
"""

import argparse
from pathlib import Path


def run(out):
    import json
    import os
    from pathlib import Path
    from types import SimpleNamespace
    import torch
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.v1.worker import gpu_worker
    from isoexec.ops.gdn.gdn_sm90 import gdn_cpr_sleep as sleep

    os.environ["ISOEXEC_GDN_CPR_SLEEP"] = "1"
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    allocator = CuMemAllocator.get_instance()
    model = torch.nn.Module()
    with allocator.use_memory_pool(tag="weights"):
        model.register_buffer("metadata", torch.full((32,), 7, dtype=torch.int64, device=device))
        model.register_buffer("positions", torch.zeros(3, dtype=torch.int64, device=device))
        arena = sleep.alloc_cpr_arena([("state", (12 << 20,), torch.uint8)], device)
        assert arena is not None, "Exclusive tagged arena must be admitted"
        model.register_buffer("arena", arena["_flat"], persistent=False)
        model.register_buffer("state_view", arena["state"][256:], persistent=False)
    layer = SimpleNamespace(
        _flat_arena=arena["_flat"], pos=model.positions, _slot2row={}, _entry_pos={}, _apc_pending=[]
    )
    sleep.register_layer(layer, arena["_flat"], 2)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=model, post_kv_cache_wake_up=lambda: None), _sleep_saved_buffers={}
    )
    output = torch.empty(16, dtype=torch.uint8, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        output.copy_(model.arena[:16])
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(model.arena[:16])
    rows = []
    for level in (2, 1, 2):
        model.arena.fill_(9)
        torch.cuda.synchronize()
        gpu_worker.Worker.sleep(worker, level=level)
        saved_keys = list(worker._sleep_saved_buffers)
        assert "arena" not in saved_keys and "state_view" not in saved_keys
        snapshot_bytes = sum(v.numel() * v.element_size() for v in worker._sleep_saved_buffers.values())
        gpu_worker.Worker.wake_up(worker, tags=["weights"])
        torch.cuda.synchronize()
        assert torch.equal(
            model.metadata, torch.full(model.metadata.shape, 7, dtype=model.metadata.dtype, device=device)
        )
        assert sleep._asleep, "A weights-only wake must leave the arena asleep"
        gpu_worker.Worker.wake_up(worker, tags=["kv_cache"])
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, torch.zeros(output.shape, dtype=output.dtype, device=device))
        assert not sleep._asleep
        assert set(dict(model.named_buffers())) == {"metadata", "positions", "arena", "state_view"}
        rows.append(
            {
                "sleep_level": level,
                "saved_keys": saved_keys,
                "snapshot_bytes": snapshot_bytes,
                "weights_only_wake_pass": True,
                "kv_wake_and_capture_replay_zero": True,
            }
        )
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"arena_bytes": sleep.arena_bytes(), "cycles": rows, "PASS": True}, indent=2) + "\n")
    print("PASS actual tagged VMM sleep/wake and graph replay", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if Path(args.out).resolve().is_relative_to("/home/ray/default"):
        parser.error("write GPU artifacts under /mnt/local_store")
    run(args.out)
