"""Write/check identical inputs and output bits across CUDA/PyTorch builds.

Run as ``python -m isoexec.ops.moe.moe_sm90.tests.cross_build --write /path/ref.pt``
and then, in the other environment, use ``--check /path/ref.pt``.
"""

import argparse
from pathlib import Path

import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.moe.moe_sm90 import fc1, fc1_glu, fc2, make_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.write:
        torch.manual_seed(913)
        records = []
        for dtype in (torch.bfloat16, torch.float16):
            for leaf_k in (24, 64, 96, 128, 192):
                for counts in ([0, 1, 3], [1, 17, 65], [1, 127, 257]):
                    rows, k = sum(counts), leaf_k * 8
                    records.append(
                        {
                            "x": torch.randn(rows, k, dtype=dtype) * 0.2,
                            "w": torch.randn(3, 192, k, dtype=dtype) * 0.2,
                            "p": torch.rand(rows),
                            "counts": counts,
                        }
                    )
    else:
        records = torch.load(args.check, weights_only=True, map_location="cpu")
    for rec in records:
        x, w, p = (rec[key].cuda() for key in ("x", "w", "p"))
        offsets = torch.tensor([0] + rec["counts"], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        plan = make_plan(offsets, x.size(0))
        outputs = (fc1(x, w, plan), fc1_glu(x, w, plan, p), fc2(x, w, plan))
        if args.write:
            rec["out"] = [y.cpu() for y in outputs]
        else:
            for i, y in enumerate(outputs):
                if not bitwise_equal(y.cpu(), rec["out"][i]):
                    raise AssertionError((rec["counts"], x.dtype, x.shape, i))
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        torch.save(records, args.write)
    print(f"{len(records) * 3} outputs {'written' if args.write else 'bitwise equal'}")


if __name__ == "__main__":
    main()
