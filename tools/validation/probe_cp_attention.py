#!/usr/bin/env python3
"""GPU probe: is the trainer's attention kernel ROW-INVARIANT under a context-parallel cut?

Context parallelism (design: test_examples/parallelism/DESIGN-CP-PLAN.md) would call the SAME kernel
the CP=1 trainer calls -- ``torch.nn.attention.varlen.varlen_attn`` on FA3 with ``num_splits=1`` and
``window_size=(-1, 0)`` -- but with one varlen entry per (sequence, local chunk): queries = a chunk of
the sequence, keys/values = the sequence PREFIX that ends where the chunk ends. The mask is the same
causal mask by construction; whether the OUTPUT BITS are the same is a property of the kernel that
only a GPU run can establish. This probe measures exactly that, and nothing else:

1. forward: for every geometry, the rows produced by the zigzag chunk/prefix calls of all CP ranks,
   put back in global order, against the full-sequence call -- compared bit for bit;
2. the simpler alternative (every CP rank runs the FULL call on gathered q/k/v and keeps its rows) is
   the reference itself, so it needs no measurement;
3. backward: run-to-run repeatability of dq/dk/dv for the chunk/prefix call (identical inputs, two
   runs), with and without ``torch.use_deterministic_algorithms``; and dq against the full call.

Writes one JSON document (``--out``) and prints a verdict line. Exit code 0 when it RAN; the verdict
is data, not a failure.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=20260918)
    args = ap.parse_args()

    import torch
    import torch.nn.attention.varlen as V

    from isoexec.ops.attention.megatron_varlen_attn import activate_trainer_flash_attention_impl
    from isoexec.ops.collectives.cp_layout import gathered_to_global, local_to_global, prefix_entries

    assert torch.cuda.is_available(), "this probe needs a GPU"
    dev = torch.device("cuda", 0)
    impl = activate_trainer_flash_attention_impl()
    print(f"[ISOEXEC-CP-PROBE] device={torch.cuda.get_device_name(0)} torch={torch.__version__} flash_impl={impl}", flush=True)

    def call(q, k, v, cu_q, cu_k, max_q, max_k, scale, gqa):
        out = V.varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, scale=scale, num_splits=1, enable_gqa=gqa, window_size=(-1, 0))
        return out[0] if isinstance(out, tuple) else out

    def i32(values):
        return torch.tensor(values, device=dev, dtype=torch.int32)

    def cp_forward(q, k, v, cu, cp, scale, gqa):
        """All CP ranks' chunk/prefix calls, reassembled in GLOBAL order (pure data movement around the kernel)."""
        total = int(cu[-1])
        out = torch.empty_like(q)
        for rank in range(cp):
            mine = torch.tensor(local_to_global(cu, cp, rank), device=dev)
            entries = prefix_entries(cu, cp, rank)
            q_local = q.index_select(0, mine).contiguous()
            kv_index = torch.tensor(
                [g for e in entries for g in range(e.kv_start, e.kv_start + e.kv_len)], device=dev
            )
            k_pack, v_pack = k.index_select(0, kv_index).contiguous(), v.index_select(0, kv_index).contiguous()
            cu_q = i32([0] + list(itertools.accumulate(e.q_len for e in entries)))
            cu_k = i32([0] + list(itertools.accumulate(e.kv_len for e in entries)))
            o = call(q_local, k_pack, v_pack, cu_q, cu_k, max(e.q_len for e in entries), max(e.kv_len for e in entries), scale, gqa)
            out.index_copy_(0, mine, o)
        assert total == out.shape[0]
        return out

    def bits_equal(a, b):
        return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    # (name, heads_q, heads_kv, head_dim, sequence lengths BEFORE padding)
    geometries = [
        ("a_tiny_tp1", 8, 2, 128, [37, 12, 60]),
        ("a_tiny_tp2_local_heads", 4, 1, 128, [37, 12, 60]),
        ("short_and_long", 8, 2, 128, [3, 250, 9, 1021]),
        ("around_tile_256", 8, 2, 128, [255, 256, 257, 513]),
        ("mimo_7b_heads", 32, 8, 128, [77, 300]),
        ("head_dim_256", 16, 2, 256, [91, 40, 222]),
        ("single_long_4k", 8, 2, 128, [4093]),
    ]
    results = []
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    for name, hq, hk, d, lengths in geometries:
        for cp in (2, 4):
            align = 2 * cp * 2  # tp=2 alignment too, as SkyRL pads: tp * cp * 2
            padded = [((n + align - 1) // align) * align for n in lengths]
            cu = [0] + list(itertools.accumulate(padded))
            total = cu[-1]
            q = torch.randn((total, hq, d), device=dev, dtype=torch.bfloat16, generator=gen)
            k = torch.randn((total, hk, d), device=dev, dtype=torch.bfloat16, generator=gen)
            v = torch.randn((total, hk, d), device=dev, dtype=torch.bfloat16, generator=gen)
            scale = d**-0.5
            gqa = hq > hk
            cu_t = i32(cu)
            with torch.no_grad():
                full = call(q, k, v, cu_t, cu_t, max(padded), max(padded), scale, gqa)
                full_again = call(q, k, v, cu_t, cu_t, max(padded), max(padded), scale, gqa)
                cut = cp_forward(q, k, v, cu, cp, scale, gqa)
            real = torch.zeros(total, dtype=torch.bool, device=dev)
            for start, n in zip(cu, lengths):
                real[start : start + n] = True
            diff_rows = (full[real].view(torch.int16) != cut[real].view(torch.int16)).flatten(1).any(dim=1)
            row = {
                "geometry": name, "cp": cp, "heads_q": hq, "heads_kv": hk, "head_dim": d, "lengths": lengths,
                "padded": padded, "full_call_repeatable": bits_equal(full, full_again),
                "real_rows": int(real.sum()), "rows_differing": int(diff_rows.sum()),
                "max_abs_diff": float((full[real].float() - cut[real].float()).abs().max()),
                "forward_bitwise_equal": int(diff_rows.sum()) == 0,
            }
            results.append(row)
            print(f"[ISOEXEC-CP-PROBE] FORWARD {json.dumps(row, sort_keys=True)}", flush=True)

    # ---- backward: repeatability of the chunk/prefix call, and dq against the full call --------------
    backward = []
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        hq, hk, d, lengths, cp = 8, 2, 128, [37, 12, 60], 2
        align = 2 * cp * 2
        padded = [((n + align - 1) // align) * align for n in lengths]
        cu = [0] + list(itertools.accumulate(padded))
        total = cu[-1]
        base = [torch.randn((total, h, d), device=dev, dtype=torch.bfloat16, generator=gen) for h in (hq, hk, hk)]
        grad_out = torch.randn((total, hq, d), device=dev, dtype=torch.bfloat16, generator=gen)

        def grads(fn):
            leaves = [t.clone().requires_grad_(True) for t in base]
            fn(*leaves).backward(grad_out)
            return [t.grad.clone() for t in leaves]

        scale, cu_t = d**-0.5, i32(cu)
        full_fn = lambda q, k, v: call(q, k, v, cu_t, cu_t, max(padded), max(padded), scale, True)  # noqa: E731
        cut_fn = lambda q, k, v: cp_forward(q, k, v, cu, cp, scale, True)  # noqa: E731
        try:
            g_full, g_full2 = grads(full_fn), grads(full_fn)
            g_cut, g_cut2 = grads(cut_fn), grads(cut_fn)
            row = {
                "deterministic_algorithms": deterministic,
                "full_backward_repeatable": all(bits_equal(a, b) for a, b in zip(g_full, g_full2)),
                "cut_backward_repeatable": all(bits_equal(a, b) for a, b in zip(g_cut, g_cut2)),
                "dq_cut_equals_full_bitwise": bits_equal(g_full[0], g_cut[0]),
                "dk_max_abs_diff_cut_vs_full": float((g_full[1].float() - g_cut[1].float()).abs().max()),
                "dv_max_abs_diff_cut_vs_full": float((g_full[2].float() - g_cut[2].float()).abs().max()),
                "dq_max_abs_diff_cut_vs_full": float((g_full[0].float() - g_cut[0].float()).abs().max()),
            }
        except Exception as error:  # noqa: BLE001 -- a refusal of the backward is a finding, not a crash
            row = {"deterministic_algorithms": deterministic, "error": f"{type(error).__name__}: {error}"}
        backward.append(row)
        print(f"[ISOEXEC-CP-PROBE] BACKWARD {json.dumps(row, sort_keys=True)}", flush=True)
    torch.use_deterministic_algorithms(False)

    verdict = {
        "forward_bitwise_equal_everywhere": all(r["forward_bitwise_equal"] for r in results),
        "forward_failures": [f"{r['geometry']}@cp{r['cp']}" for r in results if not r["forward_bitwise_equal"]],
        "full_call_repeatable_everywhere": all(r["full_call_repeatable"] for r in results),
    }
    doc = {
        "probe": "cp_attention_row_invariance", "torch": torch.__version__, "flash_impl": impl,
        "device": torch.cuda.get_device_name(0), "seed": args.seed, "env": {k: os.environ.get(k) for k in ("ISOEXEC_VARLEN_OUT", "ISOEXEC_VARLEN_PAGED")},
        "forward": results, "backward": backward, "verdict": verdict,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, sort_keys=True))
    print(f"[ISOEXEC-CP-PROBE] VERDICT {json.dumps(verdict, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
