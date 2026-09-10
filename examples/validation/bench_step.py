"""Benchmark standalone IsoExec scoring, logits, and forward/backward phases.

Reports median and interquartile latency after warmup. Use the same checkpoint,
batch, and phase selection when comparing a prior performance receipt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics as st
import sys
import time

from isoexec.common.stack import positions_for_packed


def _log(m: str) -> None:
    print(f"[bench] {m}", flush=True)


def packed_batch(lengths, vocab, seed, dev):
    import torch

    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(0, vocab, (n,), generator=g).tolist() for n in lengths]
    ids = torch.tensor([t for s in seqs for t in s], dtype=torch.long, device=dev)
    cu = torch.tensor([0] + list(itertools.accumulate(lengths)), dtype=torch.int32, device=dev)
    return ids, cu, sum(lengths)


def timed(fn, *, warmup: int, iters: int):
    """(median_s, iqr_s, all) with a device sync inside every measurement."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    xs = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        xs.append(time.perf_counter() - t0)
    xs_sorted = sorted(xs)
    q1 = xs_sorted[len(xs) // 4]
    q3 = xs_sorted[(3 * len(xs)) // 4]
    return st.median(xs), q3 - q1, xs


def bench_isoexec(args, dev):
    """The unified model: meta build -> shard(trivial) -> forward."""
    import torch

    from isoexec import api
    from isoexec.common import make_sequence_context
    from isoexec.models import config_for
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.parallel import trivial_placement

    install_trainer_kernels(args.ckpt)
    cfg = config_for(args.ckpt)
    weights = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights):
        weights = args.ckpt
    t0 = time.time()
    model = api.build(cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=weights, device=dev)
    build_s = time.time() - t0
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("mtp."))
    ids, cu, T = packed_batch(args.lengths, cfg.vocab, args.seed, dev)
    positions = positions_for_packed(model.positions_fn, ids, cu)

    def one(grad):
        seq = make_sequence_context(positions, cu, max_q=max(args.lengths))
        cm = torch.enable_grad() if grad else torch.no_grad()
        with cm:
            h = model.embed_input_ids(ids)
            out = model.forward(h, seq, aux={})
            logits = model.compute_logits(out.hidden)
            lp = model.compute_logprobs(logits, ids, 1.0)
        return lp

    def score():
        one(False)

    def fwd_logits():
        """Forward to logits, excluding the policy-logprob chain."""
        seq = make_sequence_context(positions, cu, max_q=max(args.lengths))
        with torch.no_grad():
            h = model.embed_input_ids(ids)
            out = model.forward(h, seq, aux={})
            model.compute_logits(out.hidden)

    def fwdbwd():
        lp = one(True)
        loss = -lp.mean()
        loss.backward()
        for p in model.parameters():
            p.grad = None

    return model, build_s, T, {"trainer_score": score, "trainer_fwd_logits": fwd_logits, "trainer_fwdbwd": fwdbwd}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path", choices=("core_model",), default="core_model")
    ap.add_argument("--lengths", default="512,1024,2048", help="packed sequence lengths (one batch)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--phases", default="trainer_score,trainer_fwdbwd")
    args = ap.parse_args()
    args.lengths = [int(x) for x in args.lengths.split(",")]
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2

    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)
    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)

    model, build_s, T, phases = bench_isoexec(args, dev)
    _log(f"{args.path}: built in {build_s:.1f}s; batch T={T} tokens over {len(args.lengths)} sequences")

    rep = {
        "path": args.path,
        "ckpt": args.ckpt,
        "tokens": T,
        "lengths": args.lengths,
        "build_s": round(build_s, 2),
        "iters": args.iters,
        "warmup": args.warmup,
        "gpu": torch.cuda.get_device_name(0),
        "phases": {},
    }
    for name in args.phases.split(","):
        fn = phases.get(name)
        if fn is None:
            _log(f"phase {name}: not provided by this path; skipped")
            continue
        med, iqr, xs = timed(fn, warmup=args.warmup, iters=args.iters)
        rep["phases"][name] = {
            "median_s": med,
            "iqr_s": iqr,
            "tokens_per_s": T / med,
            "min_s": min(xs),
            "max_s": max(xs),
        }
        _log(f"{name:15s} median {med * 1e3:8.2f} ms  (IQR {iqr * 1e3:6.2f})  {T / med:10.0f} tok/s")
    rep["peak_alloc_mib"] = torch.cuda.max_memory_allocated() >> 20
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    _log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
