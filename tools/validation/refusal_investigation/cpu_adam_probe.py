#!/usr/bin/env python3
"""CPU-only installed fused AdamW equality across threads/alignment/FTZ modes."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ftz", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU probe requires CUDA_VISIBLE_DEVICES set to an empty string")
    if not args.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        raise ValueError("Output must be below /mnt/local_store")
    args.out.mkdir(parents=True, exist_ok=True)
    import torch

    # Construct identical fixture bytes with denormal preservation and one thread.
    # Select the tested FTZ mode before expanding the intraop pool; CUDA is never initialized.
    torch.set_flush_denormal(False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    G = torch.Generator(device="cpu").manual_seed(28183)
    N = 256 * 2048
    fixtures = {
        "normal": (
            torch.randn(N, generator=G) * 0.02,
            torch.randn(N, generator=G) * 1e-4,
            torch.randn(N, generator=G) * 1e-5,
            torch.rand(N, generator=G) * 1e-7,
        ),
        "tiny_moments": (
            torch.randn(N, generator=G) * 0.02,
            torch.randn(N, generator=G) * 1e-18,
            torch.randn(N, generator=G) * 1e-19,
            torch.rand(N, generator=G) * 1e-39,
        ),
    }

    def digest(t):
        return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

    def placed(t, offset):
        backing = torch.empty(t.numel() + offset + 16, dtype=torch.float32, device="cpu")
        v = backing[offset : offset + t.numel()].view(256, 2048)
        v.copy_(t.view_as(v))
        return v

    def trial(data, threads, offset):
        torch.set_num_threads(threads)
        tensors = [placed(t, (offset * (i + 1)) % 16) for i, t in enumerate(data)]
        param, grad, m, v = tensors
        opt = torch.optim.AdamW([param], lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, fused=True)
        opt.state[param] = {"step": torch.tensor(46.0), "exp_avg": m, "exp_avg_sq": v}
        param.grad = grad
        hashes = []
        for step in range(8):
            opt.step()
            hashes.append({key: digest(value) for key, value in [("param", param), ("exp_avg", m), ("exp_avg_sq", v)]})
        return (
            hashes,
            {key: value.clone() for key, value in [("param", param), ("exp_avg", m), ("exp_avg_sq", v)]},
            [t.data_ptr() % 64 for t in tensors],
        )

    initial_hashes = {name: [digest(t) for t in data] for name, data in fixtures.items()}
    torch.set_flush_denormal(bool(args.ftz))
    start = time.monotonic()
    results = []
    first = None
    for name, data in fixtures.items():
        reference, rt, ptrs = trial(data, 1, 0)
        torch.save(rt, args.out / f"{name}-reference.pt")
        for threads in (1, 2, 3, 4, 7, 8, 16, 24, 31, 32):
            for offset in (0, 1, 3, 7, 8, 15):
                hashes, tensors, ptrs = trial(data, threads, offset)
                errors = []
                for step, (want, got) in enumerate(zip(reference, hashes)):
                    for key in want:
                        if want[key] != got[key]:
                            errors.append({"step": step, "tensor": key})
                row = {
                    "fixture": name,
                    "threads": threads,
                    "offset": offset,
                    "ptr_mod64": ptrs,
                    "mismatches": errors,
                    "final_hashes": hashes[-1],
                }
                results.append(row)
                if errors and first is None:
                    first = row
                    torch.save(tensors, args.out / "first-mismatch.pt")
                with (args.out / "cases.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "fixture": name,
                        "threads": threads,
                        "cases": len(results),
                        "mismatching_cases": sum(bool(r["mismatches"]) for r in results),
                    }
                ),
                flush=True,
            )
    summary = {
        "torch_version": torch.__version__,
        "torch_git": torch.version.git_version,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "initial_hashes": initial_hashes,
        "ftz_requested": args.ftz,
        "shape": [256, 2048],
        "cases": len(results),
        "updates_per_case": 8,
        "mismatching_cases": sum(bool(r["mismatches"]) for r in results),
        "first_mismatch": first,
        "seconds": time.monotonic() - start,
        "cuda_initialized": torch.cuda.is_initialized(),
        "parallel_info": torch.__config__.parallel_info(),
    }
    (args.out / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if summary["mismatching_cases"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
