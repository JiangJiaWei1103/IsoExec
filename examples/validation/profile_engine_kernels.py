#!/usr/bin/env python
"""Summarize vLLM torch-profiler traces of an engine generate window into an op-by-op device table.

Input: one or more trace directories written by vLLM's ``profiler_config={"profiler": "torch",
"torch_profiler_dir": ...}`` (one ``*.pt.trace.json[.gz]`` per worker per ``start_profile`` /
``stop_profile`` pair; ``bench_rollout.py`` records TWO windows per run -- a ``max_tokens=1`` PREFILL
window and a ``max_tokens=N`` FULL window over the same prompts -- so that decode = full - prefill per
kernel). Every device-side event (``cat`` kernel / gpu_memcpy / gpu_memset) is summed by kernel name and
classified into an op category by regex, so two engines that run DIFFERENT kernel names for the same op
(ours: pik / cublasLt / cpr GDN / torch FA3; the bridge: TE primitives / vLLM FA3 / ...) can be aligned
category by category.

    $PY profile_engine_kernels.py --label ours=/mnt/.../prof_ours --label bridge=/mnt/.../prof_bridge \
        [--decode-steps 8] [--top 40] [--out summary.json]

Prints, per label: device time by category for the prefill window and the derived decode window, the
kernel-name ranking, graph-launch counts and device utilization of the window (sum of kernel time /
first-to-last kernel span); then an aligned table across labels with ratios against the first label.
The trace timestamps are per worker; ranks are averaged (they agree to a few % on a TP group).
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import statistics as st
from collections import defaultdict

# op category <- kernel-name regex, first match wins (order matters: nccl before gemm, etc.)
CATEGORIES = [
    ("nccl", re.compile(r"nccl|ncclDevKernel|ncclKernel", re.I)),
    (
        "pik_allreduce",
        re.compile(
            r"pik|tree_all_reduce|tree_reduce|_p2p|symm|barrier|allreduce|all_reduce|fused_leaftree|leaf_partial"
            r"|_tile_ids|put_signal|wait_signal|multimem|one_shot|two_shot",
            re.I,
        ),
    ),
    ("kv_slot_mapping", re.compile(r"reshape_and_cache|concat_and_cache|slot_mapping|zero_kv_blocks|kv_cache", re.I)),
    ("attention_core", re.compile(r"flash|fmha|attn_fwd|attention|varlen|FlashAttn", re.I)),
    (
        "gdn_core",
        re.compile(
            r"cpr|chunk_gated|gated_delta|fused_recurrent|fla_|_fla|gdn|delta_rule|chunk_fwd|chunk_o|chunk_h|wy_fast"
            r"|solve_tril|l2norm|causal_conv|conv1d|recurrent|split_qkv|qkvzba|qkvab|inverse_kernel|merge_16x16"
            r"|recompute_w_u|kkt|chunk_local_cumsum|chunk_scaled",
            re.I,
        ),
    ),
    (
        "moe",
        re.compile(
            r"moe|expert|grouped|group_gemm|permute|unpermute|topk|top_k|router|route|leafcombine|combine|blockmap"
            r"|block_map|indexed_bmm|bmm|_glu_kernel|glu_probs|_counts_kernel|bucket_rows|matched_prep|epilogue|flat_stage",
            re.I,
        ),
    ),
    ("norm_rope_gate", re.compile(r"rmsnorm|rms_gamma|rms_norm|gated_out_norm|_rope_kernel|rotary|layer_norm", re.I)),
    (
        "gemm",
        re.compile(
            r"gemm|cutlass|xmma|nvjet|cublas|Kernel.*bf16|matmul|mm_kernel|sm90_|sm80_|ampere_|hopper_|internal::gemv|gemv|splitK|split_k",
            re.I,
        ),
    ),
    ("elementwise_gate_act", re.compile(r"rms|norm|rope|sigmoid|silu|gelu|gate|residual|add_norm|triton_poi", re.I)),
    (
        "logprobs_sampler",
        re.compile(
            r"log_softmax|softmax|rowinv|logprob|sampl|multinomial|gumbel|argmax|exponential|distribution_elementwise|topp|top_p|sort|radix|bitonic|greedy|penalt",
            re.I,
        ),
    ),
    (
        "embed_index_copy",
        re.compile(
            r"embedding|index|gather|scatter|copy|Memcpy|memcpy|Memset|memset|fill|cat_|CatArray|cast|to_copy|narrow|slice"
            r"|elementwise_kernel|vectorized_elementwise|unrolled_elementwise|direct_copy|reduce_kernel|arange|where|masked"
            r"|triu|tril|cumsum|assert_async",
            re.I,
        ),
    ),
    ("unnamed_Kernel", re.compile(r"^Kernel$")),
    ("other", re.compile(r".*")),
]
DEVICE_CATS = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}


def classify(name: str) -> str:
    for cat, rx in CATEGORIES:
        if rx.search(name):
            return cat
    return "other"


def _load(path: str) -> dict:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


def summarize_trace(path: str) -> dict:
    """One worker trace -> {kernels: {name: [count, us]}, span_us, graph_launches, cpu_op_us}."""
    d = _load(path)
    evs = d["traceEvents"] if isinstance(d, dict) else d
    kern = defaultdict(lambda: [0, 0.0])
    t0, t1 = None, None
    graph_launches = 0
    cpu_us = 0.0
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            n = e["name"]
            dur = float(e.get("dur", 0.0))
            kern[n][0] += 1
            kern[n][1] += dur
            ts = float(e["ts"])
            t0 = ts if t0 is None else min(t0, ts)
            t1 = ts + dur if t1 is None else max(t1, ts + dur)
        elif cat == "cuda_runtime" and "GraphLaunch" in e.get("name", ""):
            graph_launches += 1
        elif cat == "cpu_op":
            cpu_us += float(e.get("dur", 0.0))
    return {
        "path": path,
        "kernels": {k: v for k, v in kern.items()},
        "device_us": sum(v[1] for v in kern.values()),
        "span_us": (t1 - t0) if t0 is not None else 0.0,
        "graph_launches": graph_launches,
        "cpu_op_us": cpu_us,
    }


def by_category(kernels: dict) -> dict:
    out = defaultdict(float)
    for name, (_c, us) in kernels.items():
        out[classify(name)] += us
    return dict(out)


def counts_by_category(kernels: dict) -> dict:
    out = defaultdict(float)
    for name, (c, _us) in kernels.items():
        out[classify(name)] += c
    return dict(out)


def diff_kernels(full: dict, pre: dict) -> dict:
    """full - prefill per kernel name (negative residues clipped: window noise, not decode work)."""
    out = {}
    for name, (c, us) in full.items():
        pc, pus = pre.get(name, (0, 0.0))
        out[name] = [max(c - pc, 0), max(us - pus, 0.0)]
    return out


def rank_traces(traces: list[str]) -> dict:
    """Group a directory's traces by worker rank, ordered by write time (window order)."""
    per_rank = defaultdict(list)
    for p in traces:
        base = os.path.basename(p)
        # vLLM names a trace f"{get_worker_rank_suffix()}.{time_ns}.pt.trace.json[.gz]", i.e.
        # dp0_pp0_tp3_dcp0_ep0_rank3.<ns>...; the global rank is the authoritative key.
        m = re.search(r"rank(\d+)", base) or re.search(r"tp(\d+)", base, re.I)
        rank = int(m.group(1)) if m else 0
        per_rank[rank].append((os.path.getmtime(p), p))
    return {r: [p for _, p in sorted(v)] for r, v in per_rank.items()}


def summarize_dir(d: str, decode_steps: int | None = None) -> dict:
    traces = sorted(glob.glob(os.path.join(d, "**", "*.pt.trace.json*"), recursive=True))
    if not traces:
        raise SystemExit(f"no *.pt.trace.json[.gz] under {d}")
    ranks = rank_traces(traces)
    manifest_path = os.path.join(d, "windows.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else None
    if decode_steps is None and manifest:
        decode_steps = int(manifest.get("decode_steps", 0)) or None
    per_rank = {}
    for r, paths in ranks.items():
        wins = [summarize_trace(p) for p in paths]
        rec = {"windows": [{k: v for k, v in w.items() if k != "kernels"} for w in wins]}
        if len(wins) >= 2:
            pre, full = wins[0], wins[1]
            dec = diff_kernels(full["kernels"], pre["kernels"])
            rec["prefill"] = {
                "kernels": pre["kernels"],
                "by_cat": by_category(pre["kernels"]),
                "cnt_cat": counts_by_category(pre["kernels"]),
                "device_us": pre["device_us"],
                "span_us": pre["span_us"],
                "graph_launches": pre["graph_launches"],
            }
            rec["decode"] = {
                "kernels": dec,
                "by_cat": by_category(dec),
                "cnt_cat": counts_by_category(dec),
                "device_us": sum(v[1] for v in dec.values()),
                "span_us": full["span_us"] - pre["span_us"],
                "graph_launches": full["graph_launches"] - pre["graph_launches"],
            }
        else:
            rec["full"] = {
                "kernels": wins[0]["kernels"],
                "by_cat": by_category(wins[0]["kernels"]),
                "cnt_cat": counts_by_category(wins[0]["kernels"]),
                "device_us": wins[0]["device_us"],
                "span_us": wins[0]["span_us"],
                "graph_launches": wins[0]["graph_launches"],
            }
        per_rank[r] = rec
    # rank-mean per window/category and per kernel
    out = {"dir": d, "ranks": sorted(per_rank), "manifest": manifest, "decode_steps": decode_steps, "windows": {}}
    for win in ("prefill", "decode", "full"):
        recs = [per_rank[r][win] for r in per_rank if win in per_rank[r]]
        if not recs:
            continue
        cats = defaultdict(list)
        cnts = defaultdict(list)
        for rec in recs:
            for c, us in rec["by_cat"].items():
                cats[c].append(us)
            for c, n in rec["cnt_cat"].items():
                cnts[c].append(n)
        kn = defaultdict(lambda: [[], []])
        for rec in recs:
            for name, (c, us) in rec["kernels"].items():
                kn[name][0].append(c)
                kn[name][1].append(us)
        out["windows"][win] = {
            "device_us_mean": st.mean(r["device_us"] for r in recs),
            "span_us_mean": st.mean(r["span_us"] for r in recs),
            "graph_launches_mean": st.mean(r["graph_launches"] for r in recs),
            "by_cat_mean_us": {c: st.mean(v) for c, v in cats.items()},
            "cnt_cat_mean": {c: st.mean(v) for c, v in cnts.items()},
            "launches_mean": st.mean(sum(rec["cnt_cat"].values()) for rec in recs),
            "kernels_mean": {n: [st.mean(c), st.mean(us)] for n, (c, us) in kn.items()},
            "n_ranks": len(recs),
        }
    return out


def fmt_us(us: float) -> str:
    return f"{us / 1000:9.2f} ms"


def print_report(labels: list[tuple[str, dict]], top: int, decode_steps: int | None) -> None:
    cats = [c for c, _ in CATEGORIES]
    for win in ("prefill", "decode", "full"):
        if not any(win in s["windows"] for _, s in labels):
            continue
        print(f"\n=== window: {win} ===")
        hdr = (
            f"{'category':22s}"
            + "".join(f"{lab:>16s}" for lab, _ in labels)
            + ("" if len(labels) < 2 else f"{'ratio vs ' + labels[0][0]:>18s}")
        )
        print(hdr)
        rows = []
        for c in cats:
            vals = [s["windows"].get(win, {}).get("by_cat_mean_us", {}).get(c, 0.0) for _, s in labels]
            if all(v == 0 for v in vals):
                continue
            rows.append((c, vals))
        rows.sort(key=lambda r: -r[1][0])
        for c, vals in rows:
            cn = [s["windows"].get(win, {}).get("cnt_cat_mean", {}).get(c, 0.0) for _, s in labels]
            line = f"{c:22s}" + "".join(f"{fmt_us(v):>16s}" for v in vals)
            if len(labels) >= 2 and vals[0] > 0:
                line += f"{vals[1] / vals[0]:18.2f}x"
            line += "   launches " + " / ".join(f"{n:.0f}" for n in cn)
            print(line)
        tot = [s["windows"].get(win, {}).get("device_us_mean", 0.0) for _, s in labels]
        span = [s["windows"].get(win, {}).get("span_us_mean", 0.0) for _, s in labels]
        gl = [s["windows"].get(win, {}).get("graph_launches_mean", 0.0) for _, s in labels]
        line = f"{'TOTAL device':22s}" + "".join(f"{fmt_us(v):>16s}" for v in tot)
        if len(labels) >= 2 and tot[0] > 0:
            line += f"{tot[1] / tot[0]:18.2f}x"
        print(line)
        print(f"{'window span':22s}" + "".join(f"{fmt_us(v):>16s}" for v in span))
        print(f"{'device util':22s}" + "".join(f"{(t / s if s else 0):15.0%} " for t, s in zip(tot, span)))
        print(f"{'graph launches':22s}" + "".join(f"{v:16.0f}" for v in gl))
        la = [s["windows"].get(win, {}).get("launches_mean", 0.0) for _, s in labels]
        print(f"{'kernel launches':22s}" + "".join(f"{v:16.0f}" for v in la))
        if win == "decode" and decode_steps:
            print(f"{'per decode step':22s}" + "".join(f"{fmt_us(v / decode_steps):>16s}" for v in tot) + "   (device)")
            print(f"{'per decode step':22s}" + "".join(f"{fmt_us(v / decode_steps):>16s}" for v in span) + "   (span)")
        for lab, s in labels:
            kern = s["windows"].get(win, {}).get("kernels_mean", {})
            ranked = sorted(kern.items(), key=lambda kv: -kv[1][1])[:top]
            print(f"\n--- {lab} / {win}: top {top} kernels by device time (rank-mean) ---")
            print(f"{'us':>12s} {'count':>8s} {'category':16s} name")
            for name, (c, us) in ranked:
                print(f"{us:12.0f} {c:8.0f} {classify(name):16s} {name[:110]}")


def _norm_name(n: str) -> str:
    """Collapse template arguments and signatures so the two engines' kernels line up by family."""
    n = n.replace("(anonymous namespace)::", "").replace("void ", "")
    n = re.sub(r"<.*", "<...>", n)
    n = re.sub(r"\(.*", "(...)", n)
    return n[:100]


def print_diff(labels: list[tuple[str, dict]], win: str, top: int) -> None:
    """Per kernel FAMILY (name with template args collapsed): rank-mean launches and device time in
    `win` for the first two labels, ranked by the launch-count difference -- the table that names
    which kernels one engine emits and the other does not."""
    (la, sa), (lb, sb) = labels[0], labels[1]
    fam = {}
    for lab, s in ((la, sa), (lb, sb)):
        kern = s["windows"].get(win, {}).get("kernels_mean", {})
        agg = defaultdict(lambda: [0.0, 0.0])
        for name, (c, us) in kern.items():
            k = _norm_name(name)
            agg[k][0] += c
            agg[k][1] += us
        fam[lab] = agg
    keys = set(fam[la]) | set(fam[lb])
    rows = [(k, *fam[la].get(k, (0, 0)), *fam[lb].get(k, (0, 0))) for k in keys]
    rows.sort(key=lambda r: -abs(r[1] - r[3]))
    print(f"\n=== {win}: kernel families by launch-count difference ({la} vs {lb}, rank-mean) ===")
    print(f"{la + ' #':>10s} {lb + ' #':>10s} {la + ' us':>11s} {lb + ' us':>11s}  {'category':16s} family")
    shown = 0
    for k, ca, ua, cb, ub in rows:
        if ca == cb and abs(ua - ub) < 1.0:
            continue
        print(f"{ca:10.0f} {cb:10.0f} {ua:11.0f} {ub:11.0f}  {classify(k):16s} {k}")
        shown += 1
        if shown >= top:
            break


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--label", action="append", required=True, help="name=trace_dir (repeatable; first is the baseline)"
    )
    ap.add_argument("--decode-steps", type=int, default=None)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--diff", action="store_true", help="per-kernel-family launch/time diff of the first two labels")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    labels = []
    for spec in args.label:
        name, d = spec.split("=", 1)
        labels.append((name, summarize_dir(d, args.decode_steps)))
    ds = args.decode_steps or next((s["decode_steps"] for _, s in labels if s.get("decode_steps")), None)
    print_report(labels, args.top, ds)
    if args.diff and len(labels) >= 2:
        for win in ("prefill", "decode", "full"):
            if all(win in s["windows"] for _, s in labels[:2]):
                print_diff(labels, win, args.top)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({lab: s for lab, s in labels}, fh, indent=1, default=str)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
