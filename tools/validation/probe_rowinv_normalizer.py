#!/usr/bin/env python3
"""GPU probe: where do the TRAINER's sharded full-row logprobs and the ENGINE's fused full-row
logprobs stop being the same bits?

Campaign attempt C3-a02 (tiny MiMo, V=151680, trainer TP=2) compared identical logits and found
HALF the rows shifted by exactly one fp32 ULP on every vocabulary entry -- a normalizer difference --
while V=248320 models pass the same topology bit for bit. Both paths claim the same expression:
row max, G=8 Kahan leaf sums of exp(x - m) in BLOCK=4096 steps, the combine_order(8) fold, log,
``(x - m) - log_s``. This probe computes every stage both ways on one GPU, for both vocabulary
sizes and several logit distributions, and reports the FIRST stage whose bits differ:

* ``leaf_sums``: the standalone ``leaf_sum_exp`` kernel (what each trainer TP rank launches over its
  own leaves) against the leaf sums recovered from ... the fused kernel does not expose them, so the
  fold and log are recomputed from the standalone sums and compared at the ROW level instead;
* ``log``: ``torch.log(s)`` (the trainer's eager fold) against ``libdevice.log(s)`` (both the fused
  full-row kernel and ``finalize_rows``), on the actual ``s`` values;
* ``fold``: the eager ``combine_order`` fold against the in-kernel ``tl.split`` fold;
* ``rows``: the trainer expression ``(x - m) - torch.log(fold(leaf sums))`` against the fused kernel.

Writes ``--out`` JSON and prints one verdict line per (vocabulary, distribution).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--rows", type=int, default=256)
    args = ap.parse_args()

    import torch
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    from isoexec.ops.logprobs import rowinv as R

    assert torch.cuda.is_available()
    dev = torch.device("cuda", 0)
    R._load_kernel()
    _triton, leaf_kernel, _finalize, combine_order, full_kernel = R._KERNEL
    G, BLOCK, NW = 8, R.BLOCK, R.NUM_WARPS

    @triton.jit
    def _log_kernel(out_ptr, s_ptr, n, B: tl.constexpr):
        idx = tl.arange(0, B)
        s = tl.load(s_ptr + idx, mask=idx < n, other=1.0)
        tl.store(out_ptr + idx, libdevice.log(s), mask=idx < n)

    def libdevice_log(s: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(s)
        n = s.numel()
        _log_kernel[(1,)](out, s, n, B=triton.next_power_of_2(n))
        return out

    def bits(t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().view(torch.int32)

    gen = torch.Generator(device=dev).manual_seed(20260918)
    report = []
    for vocab in (151680, 248320, 151936, 32000 * 4):
        if vocab % G:
            continue
        L = vocab // G
        for name, make in (
            ("near_uniform_randn_x0.02", lambda: torch.randn((args.rows, vocab), device=dev, generator=gen) * 0.02),
            ("randn_x1", lambda: torch.randn((args.rows, vocab), device=dev, generator=gen)),
            ("peaked_randn_x8", lambda: torch.randn((args.rows, vocab), device=dev, generator=gen) * 8.0),
        ):
            x = make().to(torch.float32).contiguous()
            # ---- the ENGINE: one fused launch over the whole row
            fused = R._full_row_fused(x, G)
            # ---- the TRAINER at TP=2: each rank launches the leaf kernel over ITS shard (4 leaves)
            m = torch.amax(x, dim=-1)
            shard = vocab // 2
            sums = []
            for rank in range(2):
                xs = x[:, rank * shard : (rank + 1) * shard].contiguous()
                out = torch.empty((args.rows, G // 2), device=dev, dtype=torch.float32)
                leaf_kernel[(args.rows, G // 2)](out, xs, m, shard, G // 2, L=L, BLOCK=BLOCK, num_warps=NW)
                sums.append(out)
            leaf_tp2 = torch.cat(sums, dim=1)
            # ---- the same leaf kernel in ONE launch over all 8 leaves (TP=1 trainer)
            leaf_tp1 = torch.empty((args.rows, G), device=dev, dtype=torch.float32)
            leaf_kernel[(args.rows, G)](leaf_tp1, x, m, vocab, G, L=L, BLOCK=BLOCK, num_warps=NW)
            slots = list(leaf_tp2.unbind(dim=1))
            for dst, lhs, rhs in combine_order(G):
                slots[dst] = slots[lhs] + slots[rhs]
            s = slots[0].contiguous()
            log_torch, log_libdevice = torch.log(s), libdevice_log(s)
            trainer_rows = (x - m.unsqueeze(1)) - log_torch.unsqueeze(1)
            trainer_rows_libdevice = (x - m.unsqueeze(1)) - log_libdevice.unsqueeze(1)
            row = {
                "vocab": vocab, "leaf": L, "leaf_mod_block": L % BLOCK, "distribution": name, "rows": args.rows,
                "leaf_sums_tp2_equal_tp1": bool(torch.equal(bits(leaf_tp2), bits(leaf_tp1))),
                "log_torch_equals_libdevice": bool(torch.equal(bits(log_torch), bits(log_libdevice))),
                "rows_where_logs_differ": int((bits(log_torch) != bits(log_libdevice)).sum()),
                "rows_trainer_expression_differs_from_fused": int((bits(trainer_rows) != bits(fused)).any(dim=1).sum()),
                "rows_with_libdevice_log_differ_from_fused": int((bits(trainer_rows_libdevice) != bits(fused)).any(dim=1).sum()),
                "s_min": float(s.min()), "s_max": float(s.max()),
            }
            report.append(row)
            print(f"[ISOEXEC-ROWINV-PROBE] {json.dumps(row, sort_keys=True)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"torch": torch.__version__, "triton": triton.__version__, "device": torch.cuda.get_device_name(0), "G": G, "BLOCK": BLOCK, "num_warps": NW, "cases": report}, indent=2))
    bad = [r for r in report if r["rows_trainer_expression_differs_from_fused"]]
    print(f"[ISOEXEC-ROWINV-PROBE] VERDICT differing_cases={len(bad)} of {len(report)} log_is_the_cause={all(r['rows_with_libdevice_log_differ_from_fused'] == 0 for r in report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
