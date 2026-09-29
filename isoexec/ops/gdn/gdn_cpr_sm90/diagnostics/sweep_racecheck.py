"""Reproduce the mixed-pack two-pass diagnostic; success alone is not a correctness test."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import random
from pathlib import Path

import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, help="load a compatible cached extension without rebuilding")
    parser.add_argument("--mode", choices=("two_pass", "fused", "prepared"), default="two_pass")
    parser.add_argument("--zero-only", action="store_true", help="use single-chunk sequences needing no sweep")
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("This diagnostic requires an SM90 GPU")
    if args.extension:
        spec = importlib.util.spec_from_file_location(args.extension.stem, args.extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ops.extension = lambda: module

    rng = random.Random(17)
    lengths = [0, 1, 63, 64, 65, 200, 7, 300, 128, 13] + [rng.randrange(0, 260) for _ in range(14)]
    if args.zero_only:
        lengths = [32] * 64
    total, hk, hv = sum(lengths), 2, 6
    generator = torch.Generator(device="cuda").manual_seed(81)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=generator).to(torch.bfloat16)

    q, k, v = randn(total, hk, 128), randn(total, hk, 128), randn(total, hv, 128)
    a, b = randn(total, hv), randn(total, hv)
    A_log = torch.log(torch.empty(hv, device="cuda", dtype=torch.float32).uniform_(1, 16, generator=generator))
    dt_bias = torch.randn(hv, device="cuda", generator=generator) * 0.5
    cu = torch.tensor([0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32)
    with ops._prefill_mode(args.mode):
        ops.prefill(q, k, v, a, b, A_log, dt_bias, cu)
    torch.cuda.synchronize()
    print(f"completed {args.mode}: {len(lengths)} sequences, {total} tokens")


if __name__ == "__main__":
    main()
