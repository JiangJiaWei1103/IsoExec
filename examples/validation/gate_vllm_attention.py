#!/usr/bin/env python
"""M5 attention-seam gate: which paged-KV kernel reproduces the trainer's varlen attention BITWISE.

The engine binding (``runtimes/vllm/bindings.py::PagedAttentionBinding``) runs ONE of two FA3
builds over vLLM's paged KV cache (block_size 16) and must be bitwise against the trainer core
(``runtimes/eager/host.attention_core_varlen`` -> torch ``varlen_attn`` on FA3, num_splits=1, packed):

  * ``torch_varlen_fa3_ns1_paged``: torch ``varlen_attn_out`` (the ``flash_attn_3`` wheel, the SAME
    kernel the trainer runs) with ``block_table`` / ``seqused_k`` -- the M5 pin;
  * ``vllm_flash_ns1``: vLLM's own FA3 fork ``vllm_flash_attn.flash_attn_varlen_func(fa_version=3,
    num_splits=1)`` -- what the BRIDGE engine ran for 97 steps, a different build of the same kernel.

Every call shape the engine issues is probed for BOTH kernels, per (q heads, kv heads, head_dim):
prefill (full prompt), chunked-prefill CONTINUATION (query rows [a, L) over seqused_k = L, which the
old gate never covered and production issues on every prompt > max_num_batched_tokens), decode at
positions straddling every FA3 KV tile edge (kBlockN is 80 at head_dim 256, 128/176 below) out to the
production ``max_model_len`` 10240, a multi-sequence decode batch with shuffled (non-contiguous) block
tables, and a MIXED batch (decode rows + a continuation chunk + a full prefill in one varlen call).

Negative controls, so a green run means the probe has teeth: the recorded 2026-09-03 red
(vLLM FA3 decode-shaped, head_dim 64, paged, > 128 keys) must STILL be red; ``num_splits=0`` (vLLM's
auto split) must be red somewhere at long context; and a 1-ULP scale perturbation must be red.

Recorded outcomes.
  2026-09-03 (geometries d in {64, 128} only): torch paged decode bitwise everywhere; vLLM FA3
    decode-shaped diverges at KV > 128 for head_dim 64 (paged) and at any head_dim non-paged. This is
    what pinned the torch kernel (98ac272).
  2026-09-06 (this file; the production shards, d 256, plus d 128 and the d 64 control): BOTH kernels
    bitwise at every probe of every d >= 128 geometry (6 x 92 probes at d 256); the d 64 red reproduces
    (22 red decode probes); all negative controls red. And the speed argument for the fork does not
    hold at this geometry: with ``--bench`` (hq 2 / hk 1 / d 256 = the 35B at TP 8) the two kernels are
    within 1-4% at decode ctx 1024 / 4096 / R 64 and at prefill / continuation, and torch is ~15% FASTER
    at the DAPO log-uniform 128..8192 decode mix (363 vs 428 us, B 512). So the pin stays -- not because
    the fork is unsafe here (it is not), but because a second kernel path buys nothing -- and its
    docstring now says so. Exit 0 iff the PINNED kernel is bitwise everywhere and every control is red;
    the fork's status is recorded per geometry as data.

Run:  source /mnt/local_store/isoexec-bringup/env.sh
      CUDA_VISIBLE_DEVICES=$(pick_gpu) $PY examples/validation/gate_vllm_attention.py \
          --out /mnt/local_store/isoexec-results/seam_d256.json [--bench]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# The production shards: 35B (16 q / 2 kv / d 256) at TP 8, 4, 2, 1; 9B (16 q / 4 kv / d 256) at TP 8, 4;
# plus the two head_dims the 2026-09-03 probe covered, one of which is the recorded red (d 64).
DEFAULT_GEOMS = "2,1,256;4,1,256;8,1,256;16,2,256;4,2,256;16,4,256;4,2,128;8,2,128;4,2,64"
BLOCK = 16


def _parse_geoms(s: str):
    out = []
    for g in s.split(";"):
        if g.strip():
            hq, hk, d = (int(x) for x in g.split(","))
            out.append((hq, hk, d))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geoms", default=DEFAULT_GEOMS, help="';'-separated hq,hk,d triples")
    ap.add_argument("--lengths", default="300,1030,4100,10240", help="single-sequence prompt lengths")
    ap.add_argument("--block-size", type=int, default=BLOCK)
    ap.add_argument("--out", default="")
    ap.add_argument("--bench", action="store_true", help="time both kernels at the production decode shape")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch

    from isoexec.runtimes.eager.host import (
        apply_trainer_env,
        attention_core_varlen,
        install_trainer_kernels,
    )

    CKPT = os.environ.get("ISOEXEC_CHECKPOINT", "/mnt/local_store/isoexec-fixtures/tiny_qwen35_moe")
    apply_trainer_env(CKPT)
    install_trainer_kernels(CKPT)
    import torch.nn.attention.varlen as TV
    from torch.nn.attention import current_flash_attention_impl
    from vllm.vllm_flash_attn import flash_attn_varlen_func as vfa

    assert current_flash_attention_impl() == "FA3", current_flash_attention_impl()
    dev = torch.device("cuda", 0)
    torch.manual_seed(args.seed)
    BS = args.block_size
    i32 = dict(dtype=torch.int32, device=dev)

    # ------------------------------------------------------------------------------------------------
    # paged pool with a SHUFFLED block table (real paging is non-contiguous; contiguous tables hide
    # block-indexing bugs)
    # ------------------------------------------------------------------------------------------------
    def paged(ks, vs):
        """ks/vs: lists of [L_i, hk, d]. Returns (kcache, vcache, block_table[n, maxblocks])."""
        n = len(ks)
        nbs = [(k.shape[0] + BS - 1) // BS for k in ks]
        total = sum(nbs) + 3
        perm = torch.randperm(total)[: sum(nbs)]  # physical blocks, shuffled
        kc = torch.zeros(total, BS, *ks[0].shape[1:], dtype=ks[0].dtype, device=dev)
        vc = torch.zeros_like(kc)
        bt = torch.zeros(n, max(nbs), **i32)
        off = 0
        for i, (k, v) in enumerate(zip(ks, vs)):
            blocks = perm[off : off + nbs[i]]
            off += nbs[i]
            L = k.shape[0]
            for j, b in enumerate(blocks.tolist()):
                lo, hi = j * BS, min((j + 1) * BS, L)
                kc[b, : hi - lo] = k[lo:hi]
                vc[b, : hi - lo] = v[lo:hi]
            bt[i, : nbs[i]] = blocks.to(torch.int32)
        return kc, vc, bt

    def run_vllm(q, kc, vc, cu_q, max_q, seqused, max_k, bt, scale, *, num_splits=1):
        o = torch.empty(q.shape[0], q.shape[1], vc.shape[-1], dtype=q.dtype, device=dev)
        vfa(
            q,
            kc,
            vc,
            max_q,
            cu_q,
            max_k,
            None,
            seqused_k=seqused,
            causal=True,
            softmax_scale=scale,
            window_size=[-1, 0],
            block_table=bt,
            out=o,
            num_splits=num_splits,
            fa_version=3,
        )
        return o

    def run_torch(q, kc, vc, cu_q, max_q, seqused, max_k, bt, scale, hq, hk):
        o = torch.empty(q.shape[0], q.shape[1], vc.shape[-1], dtype=q.dtype, device=dev)
        r = TV.varlen_attn_out(
            o,
            q,
            kc,
            vc,
            cu_q,
            None,
            max_q,
            max_k,
            scale=scale,
            window_size=(-1, 0),
            enable_gqa=hq > hk,
            seqused_k=seqused,
            block_table=bt,
            num_splits=1,
        )
        return r[0] if isinstance(r, tuple) else r

    def tile_positions(d, L):
        kn = 80 if d > 192 else (96 if d > 128 else 128)  # FA3 sm90 fwd kBlockN by head_dim (causal)
        cand = {63, 127, 128, 129, kn - 1, kn, kn + 1, 2 * kn - 1, 2 * kn, 2 * kn + 1, 255, 256, 511, 1023, 1024}
        cand |= {2047, 2048, 4095, 4096, 8191, 8192, L - 2, L - 1}
        return sorted(t for t in cand if 0 < t < L)

    results = {}  # (geom) -> {probe: bool}
    controls = {}
    lengths = [int(x) for x in args.lengths.split(",")]

    for hq, hk, d in _parse_geoms(args.geoms):
        scale = d**-0.5
        gkey = f"hq={hq} hk={hk} d={d}"
        res = {}
        # ---- single sequence: prefill, continuation, decode positions ---------------------------------
        for L in lengths:
            q = torch.randn(L, hq, d, device=dev).to(torch.bfloat16)
            k = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            v = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            cu = torch.tensor([0, L], **i32)
            ref = attention_core_varlen(q, k, v, cu, L, scale)
            kc, vc, bt = paged([k], [v])
            sk = torch.tensor([L], **i32)
            # full prefill
            res[f"vllm:prefill@L{L}"] = torch.equal(run_vllm(q, kc, vc, cu, L, sk, L, bt, scale), ref)
            res[f"torch:prefill@L{L}"] = torch.equal(run_torch(q, kc, vc, cu, L, sk, L, bt, scale, hq, hk), ref)
            # chunked-prefill continuation: the last chunk of a long prompt (rows [a, L), all L keys)
            for a in sorted({L // 2, L - 1000, L - 37} & set(range(1, L))):
                cq = torch.tensor([0, L - a], **i32)
                res[f"vllm:cont@{a}/{L}"] = torch.equal(run_vllm(q[a:], kc, vc, cq, L - a, sk, L, bt, scale), ref[a:])
                res[f"torch:cont@{a}/{L}"] = torch.equal(
                    run_torch(q[a:], kc, vc, cq, L - a, sk, L, bt, scale, hq, hk), ref[a:]
                )
            # decode at tile edges
            cq1 = torch.tensor([0, 1], **i32)
            for t in tile_positions(d, L):
                skt = torch.tensor([t + 1], **i32)
                res[f"vllm:decode@{t}"] = torch.equal(
                    run_vllm(q[t : t + 1], kc, vc, cq1, 1, skt, t + 1, bt, scale)[0], ref[t]
                )
                res[f"torch:decode@{t}"] = torch.equal(
                    run_torch(q[t : t + 1], kc, vc, cq1, 1, skt, t + 1, bt, scale, hq, hk)[0], ref[t]
                )
                if L == lengths[-1] and t in (2047, 8191):
                    # NEGATIVE CONTROL: vLLM's auto num_splits at long context must not be bitwise
                    controls.setdefault(gkey, {})[f"vllm:decode@{t}:num_splits=0"] = torch.equal(
                        run_vllm(q[t : t + 1], kc, vc, cq1, 1, skt, t + 1, bt, scale, num_splits=0)[0], ref[t]
                    )
            if L == lengths[-1]:
                # NEGATIVE CONTROL: a 1-ULP scale perturbation must be red on the full prefill
                # NEGATIVE CONTROL: a scale perturbation that survives FA3's fp32 `scale * log2(e)` fold
                # (a 1-ULP nudge to 1/sqrt(128) rounds back to the same fp32 product; 2^-16 relative does not)
                bad_scale = scale * (1.0 + 2.0**-16)
                controls.setdefault(gkey, {})["vllm:prefill:scale+1ulp"] = torch.equal(
                    run_vllm(q, kc, vc, cu, L, sk, L, bt, bad_scale), ref
                )
            del q, k, v, kc, vc, ref
        # ---- multi-sequence decode batch + mixed batch ------------------------------------------------
        g = torch.Generator(device="cpu").manual_seed(args.seed + d)
        n = 48
        Ls = [int(x) for x in torch.randint(17, 4100, (n,), generator=g)] + [10240, 8193, 129, 1]
        seqs = []
        for L in Ls:
            q = torch.randn(L, hq, d, device=dev).to(torch.bfloat16)
            k = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            v = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            seqs.append((q, k, v, attention_core_varlen(q, k, v, torch.tensor([0, L], **i32), L, scale)))
        kc, vc, bt = paged([s[1] for s in seqs], [s[2] for s in seqs])
        # decode batch: last row of every sequence, one call
        qd = torch.stack([s[0][-1] for s in seqs])
        refd = torch.stack([s[3][-1] for s in seqs])
        cuq = torch.arange(len(seqs) + 1, **i32)
        sk = torch.tensor(Ls, **i32)
        res["vllm:decode_batch"] = torch.equal(run_vllm(qd, kc, vc, cuq, 1, sk, max(Ls), bt, scale), refd)
        res["torch:decode_batch"] = torch.equal(run_torch(qd, kc, vc, cuq, 1, sk, max(Ls), bt, scale, hq, hk), refd)
        # mixed batch: decode rows for seqs[2:], a continuation chunk of seqs[0], full prefill of seqs[1]
        L0, L1 = Ls[0], Ls[1]
        a0 = max(1, L0 // 3)
        parts_q = [seqs[0][0][a0:], seqs[1][0]] + [s[0][-1:] for s in seqs[2:]]
        parts_r = [seqs[0][3][a0:], seqs[1][3]] + [s[3][-1:] for s in seqs[2:]]
        qm, rm = torch.cat(parts_q), torch.cat(parts_r)
        qlens = [L0 - a0, L1] + [1] * (len(seqs) - 2)
        cum = torch.tensor([0] + list(torch.cumsum(torch.tensor(qlens), 0).tolist()), **i32)
        res["vllm:mixed_batch"] = torch.equal(run_vllm(qm, kc, vc, cum, max(qlens), sk, max(Ls), bt, scale), rm)
        res["torch:mixed_batch"] = torch.equal(
            run_torch(qm, kc, vc, cum, max(qlens), sk, max(Ls), bt, scale, hq, hk), rm
        )
        del seqs, kc, vc
        torch.cuda.empty_cache()

        results[gkey] = res
        bad_v = sorted(k2 for k2, ok in res.items() if k2.startswith("vllm:") and not ok)
        bad_t = sorted(k2 for k2, ok in res.items() if k2.startswith("torch:") and not ok)
        print(
            f"{gkey}: probes={len(res)} pinned=torch_varlen_fa3_ns1_paged | vllm_flash_ns1 "
            f"{'ALL BITWISE' if not bad_v else f'RED x{len(bad_v)}: {bad_v[:6]}'} | torch_paged "
            f"{'ALL BITWISE' if not bad_t else f'RED x{len(bad_t)}: {bad_t[:6]}'}",
            flush=True,
        )

    # ------------------------------------------------------------------------------------------------
    # verdicts
    # ------------------------------------------------------------------------------------------------
    failures = []
    vllm_status = {}
    for gkey, res in results.items():
        red_t = [k2 for k2, ok in res.items() if k2.startswith("torch:") and not ok]
        if red_t:
            failures.append(f"{gkey}: the PINNED kernel (torch paged) is red at {red_t[:8]}")
        red_v = [k2 for k2, ok in res.items() if k2.startswith("vllm:") and not ok]
        vllm_status[gkey] = "bitwise" if not red_v else f"red x{len(red_v)}"
    # negative controls: every one must be red (False)
    green_controls = {g: [k2 for k2, ok in c.items() if ok] for g, c in controls.items()}
    green_controls = {g: v for g, v in green_controls.items() if v}
    if green_controls:
        failures.append(f"negative controls came back GREEN (probe has no teeth): {green_controls}")
    # the recorded red must still be red, if d=64 was probed
    d64 = [g for g in results if g.endswith("d=64")]
    if d64:
        old_red = [k2 for g in d64 for k2, ok in results[g].items() if k2.startswith("vllm:decode@") and not ok]
        if not old_red:
            failures.append("the recorded 2026-09-03 red (vllm FA3 decode, d=64, >128 keys) did not reproduce")
        else:
            print(f"control: recorded d=64 red reproduces ({len(old_red)} red decode probes)")
    print(
        "negative controls:",
        {g: {k2: ("RED" if not ok else "GREEN!") for k2, ok in c.items()} for g, c in controls.items()},
    )

    # ------------------------------------------------------------------------------------------------
    # timing (production decode shape), only if asked; the numbers are indicative when a neighbour job
    # shares the GPU -- the RATIO is what to read
    # ------------------------------------------------------------------------------------------------
    bench = {}
    if args.bench:
        import math

        g = torch.Generator(device="cpu").manual_seed(7)
        # (hq, hk, d, B, ctx_lo, ctx_hi, q_rows_per_seq, tag); q_rows 1 = decode, >1 = prefill-shaped
        shapes = [
            (2, 1, 256, 512, 128, 8192, 1, "decode_tp8_loguniform_128_8192"),
            (2, 1, 256, 512, 1024, 1024, 1, "decode_tp8_ctx1024"),
            (2, 1, 256, 512, 4096, 4096, 1, "decode_tp8_ctx4096"),
            (2, 1, 256, 64, 1024, 1024, 1, "decode_tp8_R64_ctx1024"),
            (2, 1, 256, 5, 2048, 2048, 2048, "prefill_tp8_5x2048"),
            (2, 1, 256, 1, 10240, 10240, 10240, "prefill_tp8_1x10240"),
            (2, 1, 256, 4, 6144, 6144, 2048, "continuation_tp8_4x2048_over_6144"),
        ]
        for hq, hk, d, B, lo, hi, qrows, tag in shapes:
            scale = d**-0.5
            if lo == hi:
                Ls = [lo] * B
            else:
                u = torch.rand(B, generator=g)
                Ls = [int(round(math.exp(math.log(lo) + float(u_i) * (math.log(hi) - math.log(lo))))) for u_i in u]
            total = sum(Ls)
            k = torch.randn(total, hk, d, device=dev).to(torch.bfloat16)
            v = torch.randn(total, hk, d, device=dev).to(torch.bfloat16)
            ks, vs, off = [], [], 0
            for L in Ls:
                ks.append(k[off : off + L])
                vs.append(v[off : off + L])
                off += L
            kc, vc, bt = paged(ks, vs)
            qr = [min(qrows, L) for L in Ls]
            q = torch.randn(sum(qr), hq, d, device=dev).to(torch.bfloat16)
            cuq = torch.tensor([0] + list(torch.cumsum(torch.tensor(qr), 0).tolist()), **i32)
            sk = torch.tensor(Ls, **i32)
            fns = {
                "vllm_flash_ns1": lambda: run_vllm(q, kc, vc, cuq, max(qr), sk, max(Ls), bt, scale),
                "torch_varlen_fa3_ns1_paged": lambda: run_torch(
                    q, kc, vc, cuq, max(qr), sk, max(Ls), bt, scale, hq, hk
                ),
            }
            row = {"B": B, "kv_tokens": total, "q_rows": int(sum(qr))}
            outs = {name: fn() for name, fn in fns.items() for _ in range(3)}
            torch.cuda.synchronize()
            ts = {name: [] for name in fns}
            for _ in range(30):  # interleaved, so a neighbour's load lands on both kernels alike
                for name, fn in fns.items():
                    s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s_.record()
                    fn()
                    e_.record()
                    torch.cuda.synchronize()
                    ts[name].append(s_.elapsed_time(e_) * 1000)
            for name in fns:
                row[name + "_us_median"] = round(st.median(ts[name]), 1)
                row[name + "_us_min"] = round(min(ts[name]), 1)
            row["equal"] = bool(torch.equal(outs["vllm_flash_ns1"], outs["torch_varlen_fa3_ns1_paged"]))
            row["ratio_torch_over_vllm"] = round(
                row["torch_varlen_fa3_ns1_paged_us_median"] / row["vllm_flash_ns1_us_median"], 2
            )
            bench[tag] = row
            print(f"bench {tag}: {row}", flush=True)
            del k, v, ks, vs, kc, vc, q
            torch.cuda.empty_cache()

    verdict = "PASS" if not failures else "FAIL"
    print(f"vllm_flash_ns1 status by geometry (recorded, not gated): {vllm_status}")
    print(f"PINNED KERNEL torch_varlen_fa3_ns1_paged bitwise everywhere + controls red: {verdict}")
    for f in failures:
        print("  " + f)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(
                {
                    "verdict": verdict,
                    "failures": failures,
                    "vllm_flash_ns1_status": vllm_status,
                    "block_size": BS,
                    "results": results,
                    "controls": controls,
                    "bench": bench,
                    "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                fh,
                indent=1,
            )
        print(f"wrote {args.out}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
