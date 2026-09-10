#!/usr/bin/env python
"""M7 attention-seam gate: does SGLang's FA3 (``sgl_kernel.flash_attn``) reproduce the trainer's varlen
attention BITWISE over SGLang's token-paged KV layout (page_size 1)?

Design 04 section 4 item 3 lets phase 1 ride SGLang's FA3 under ``--enable-deterministic-inference`` with a
recorded ``bitwise_equal_to: varlen_custom`` discharge. M5 found vLLM's FA3 fork diverges from the trainer
kernel decode-shaped (q_len 1) beyond 128 keys at head_dim 64; SGLang's FA3 is a different build
(sgl-kernel) and must be gated the same way. For several (q heads, kv heads, head_dim) geometries and
lengths, the trainer core (``runtimes/eager/host.attention_core_varlen`` -> torch ``varlen_attn`` on FA3,
num_splits=1, packed) is compared row by row against:

  * sgl-kernel FA3 ``flash_attn_with_kvcache`` prefill-shaped (SGLang's ``forward_extend`` call: paged
    page_size 1, ``page_table`` of token indices, ``cu_seqlens_q``, ``cache_seqlens``, ``num_splits=1``);
  * sgl-kernel FA3 ``flash_attn_with_kvcache`` decode-shaped (``forward_decode``: q_len 1) at several positions;
  * torch ``varlen_attn_out`` decode- and prefill-shaped over the SAME page_size-1 layout (the fallback the
    ``bindings.TorchVarlenOverSGLangKV`` binding pins if the SGLang kernel is red), plus over block_size 16
    pages (M5's certified layout) as a control.

Prints one line per geometry/length and a verdict per candidate; exit 0 iff at least one candidate is
bitwise everywhere. The verdict is what ``bindings.py`` records as the attention discharge.

Run (sglang venv):  source /mnt/local_store/core_model/m7/env_sglang.sh; CUDA_VISIBLE_DEVICES=2 $PYSGL \
    examples/validation/gate_sglang_attention.py --out /mnt/local_store/isoexec-results/m7_seam
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt", default=os.environ.get("ISOEXEC_CHECKPOINT", "/mnt/local_store/isoexec-fixtures/tiny_qwen35_moe")
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="37,129,140,300,600")
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    from isoexec.runtimes.eager.host import (
        apply_trainer_env,
        attention_core_varlen,
        install_trainer_kernels,
    )

    apply_trainer_env(args.ckpt)
    installs = install_trainer_kernels(args.ckpt)
    print("[seam] trainer installs:", {k: v for k, v in installs.items() if k != "env"}, flush=True)

    import torch
    import torch.nn.attention.varlen as TV
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as sgl_kvcache

    dev = torch.device("cuda", 0)
    torch.manual_seed(0)

    def paged1(k, v):
        """SGLang page_size-1 layout: buffer [N, 1, hk, d] with row 0 reserved; page_table = token indices."""
        L = k.shape[0]
        kc = torch.zeros(L + 1, 1, *k.shape[1:], dtype=k.dtype, device=dev)
        vc = torch.zeros_like(kc)
        kc[1:, 0] = k
        vc[1:, 0] = v
        bt = torch.arange(1, L + 1, dtype=torch.int32, device=dev)[None]
        return kc, vc, bt

    def paged16(k, v):
        L = k.shape[0]
        bs = 16
        nb = (L + bs - 1) // bs
        kc = torch.zeros(nb + 2, bs, *k.shape[1:], dtype=k.dtype, device=dev)
        vc = torch.zeros_like(kc)
        kc[1 : 1 + nb].view(-1, *k.shape[1:])[:L] = k
        vc[1 : 1 + nb].view(-1, *v.shape[1:])[:L] = v
        bt = torch.arange(1, 1 + nb, dtype=torch.int32, device=dev)[None]
        return kc, vc, bt

    lengths = [int(x) for x in args.lengths.split(",")]
    geoms = [(4, 2, 64), (4, 4, 64), (4, 2, 128), (8, 2, 128)]
    red: dict[str, list[str]] = {}
    rows = []
    for hq, hk, d in geoms:
        for L in lengths:
            q = torch.randn(L, hq, d, device=dev).to(torch.bfloat16)
            k = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            v = torch.randn(L, hk, d, device=dev).to(torch.bfloat16)
            scale = d**-0.5
            cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
            ref = attention_core_varlen(q, k, v, cu, L, scale)  # trainer [L, hq, d]
            kc1, vc1, bt1 = paged1(k, v)
            kc16, vc16, bt16 = paged16(k, v)
            res = {}
            # SGLang forward_extend call shape (page_size 1)
            o = sgl_kvcache(
                q=q,
                k_cache=kc1,
                v_cache=vc1,
                page_table=bt1,
                cache_seqlens=torch.tensor([L], dtype=torch.int32, device=dev),
                cu_seqlens_q=cu,
                cu_seqlens_k_new=cu,
                max_seqlen_q=L,
                softmax_scale=scale,
                causal=True,
                window_size=(-1, -1),
                num_splits=1,
                ver=3,
            )
            res["sgl_fa3_paged1_prefill"] = bool(torch.equal(o, ref))
            o = TV.varlen_attn_out(
                torch.empty_like(q),
                q,
                kc1,
                vc1,
                cu,
                None,
                L,
                L,
                scale=scale,
                window_size=(-1, 0),
                enable_gqa=hq > hk,
                seqused_k=torch.tensor([L], dtype=torch.int32, device=dev),
                block_table=bt1,
                num_splits=1,
            )
            o = o[0] if isinstance(o, tuple) else o
            res["torch_paged1_prefill"] = bool(torch.equal(o, ref))
            for t in [31, 63, 64, 127, 128, 129, 255, L - 1]:
                if t >= L:
                    continue
                cq = torch.tensor([0, 1], dtype=torch.int32, device=dev)
                sk = torch.tensor([t + 1], dtype=torch.int32, device=dev)
                # SGLang forward_decode call shape (page_size 1)
                o = sgl_kvcache(
                    q=q[t : t + 1],
                    k_cache=kc1,
                    v_cache=vc1,
                    page_table=bt1,
                    cache_seqlens=sk,
                    cu_seqlens_q=cq,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=1,
                    softmax_scale=scale,
                    causal=True,
                    window_size=(-1, -1),
                    num_splits=1,
                    ver=3,
                )
                res[f"sgl_fa3_paged1_decode@{t}"] = bool(torch.equal(o[0], ref[t]))
                o = torch.empty(1, hq, d, dtype=q.dtype, device=dev)
                r = TV.varlen_attn_out(
                    o,
                    q[t : t + 1],
                    kc1,
                    vc1,
                    cq,
                    None,
                    1,
                    t + 1,
                    scale=scale,
                    window_size=(-1, 0),
                    enable_gqa=hq > hk,
                    seqused_k=sk,
                    block_table=bt1,
                    num_splits=1,
                )
                r = r[0] if isinstance(r, tuple) else r
                res[f"torch_paged1_decode@{t}"] = bool(torch.equal(r[0], ref[t]))
                o = torch.empty(1, hq, d, dtype=q.dtype, device=dev)
                r = TV.varlen_attn_out(
                    o,
                    q[t : t + 1],
                    kc16,
                    vc16,
                    cq,
                    None,
                    1,
                    t + 1,
                    scale=scale,
                    window_size=(-1, 0),
                    enable_gqa=hq > hk,
                    seqused_k=sk,
                    block_table=bt16,
                    num_splits=1,
                )
                r = r[0] if isinstance(r, tuple) else r
                res[f"torch_paged16_decode@{t}"] = bool(torch.equal(r[0], ref[t]))
            bad = sorted(k2 for k2, v2 in res.items() if not v2)
            print(f"hq={hq} hk={hk} d={d} L={L}: {'ALL BITWISE' if not bad else 'RED: ' + str(bad)}", flush=True)
            rows.append({"hq": hq, "hk": hk, "d": d, "L": L, "red": bad, "n_checks": len(res)})
            for k2, v2 in res.items():
                fam = k2.split("@")[0].replace("_prefill", "").replace("_decode", "")
                red.setdefault(fam, [])
                if not v2:
                    red[fam].append(f"hq={hq},hk={hk},d={d},L={L}:{k2}")
    verdict = {fam: ("BITWISE everywhere" if not bads else f"RED x{len(bads)}") for fam, bads in red.items()}
    for fam, v in verdict.items():
        print(f"CANDIDATE {fam:<22} {v}", flush=True)
    with open(os.path.join(args.out, "seam.json"), "w") as fh:
        json.dump(
            {
                "rows": rows,
                "red": red,
                "verdict": verdict,
                "installs": {k: str(v) for k, v in installs.items() if k != "env"},
            },
            fh,
            indent=1,
        )
    return 0 if any(not b for b in red.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
