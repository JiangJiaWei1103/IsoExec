"""Output agreement of recipe v1, recipe v2, FA4 and a float64 oracle on the same inputs (GPU)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

PAGE, WIDTH, LATENT, PE = 64, 576, 512, 64
SCALE = 1.0 / math.sqrt(256.0)
import os
FA4_PY = os.environ.get("ISOEXEC_FA4_PYTHON", sys.executable)
FA4_REPO = os.environ.get("ISOEXEC_FA4_SOURCE", "")

_FA4_CHILD = r'''
import sys, types, os, torch
parent = types.ModuleType("flash_attn"); parent.__path__ = [os.path.join(os.environ["ISOEXEC_FA4_SOURCE"], "flash_attn")]
sys.modules.setdefault("flash_attn", parent)
from flash_attn.cute.interface import flash_attn_varlen_func as fa
d = torch.load(sys.argv[1])
q, kv = d["q"].cuda(), d["kv"].cuda()
b, q_len, k_len = d["b"], d["q_len"], d["k_len"]
cu_q = torch.arange(0, (b + 1) * q_len, q_len, dtype=torch.int32, device="cuda")
cu_k = torch.arange(0, (b + 1) * k_len, k_len, dtype=torch.int32, device="cuda")
o = fa(q[..., 512:].contiguous(), kv[..., 512:].contiguous(), kv[..., :512].contiguous(),
       qv=q[..., :512].contiguous(), cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=q_len,
       max_seqlen_k=k_len, softmax_scale=d["scale"], causal=True, num_splits=1)
out = o[0] if isinstance(o, tuple) else o
torch.save({"out": out.cpu()}, sys.argv[2])
'''


def _oracle(q, kv, b, q_len, k_len, scale):
    """float64 causal right-aligned absorbed attention: (out [T, h, 512], lse [T, h])."""
    import torch

    outs, lses = [], []
    for i in range(b):
        qi = q[i * q_len:(i + 1) * q_len].double()                     # [q_len, h, 576]
        ki = kv[i * k_len:(i + 1) * k_len, 0].double()                 # [k_len, 576]
        s = torch.einsum("thd,kd->thk", qi, ki) * scale
        pos = torch.arange(q_len, device=q.device) + (k_len - q_len)
        mask = torch.arange(k_len, device=q.device)[None, :] > pos[:, None]
        s = s.masked_fill(mask[:, None, :], float("-inf"))
        lse = torch.logsumexp(s, dim=-1)
        p = torch.exp(s - lse[..., None])
        outs.append(torch.einsum("thk,kd->thd", p, ki[:, :LATENT]))
        lses.append(lse)
    return torch.cat(outs), torch.cat(lses)


def _compare(a, ref, vmax):
    import torch

    d = (a.double() - ref.double()).abs()
    return {"max_abs_over_vmax": float(d.max() / vmax),
            "rel_fro": float(torch.linalg.norm((a.double() - ref.double()).flatten())
                             / torch.linalg.norm(ref.double().flatten()))}


def _bf16_agreement(a, b):
    import torch

    ai = a.contiguous().view(torch.int16).int()
    bi = b.contiguous().view(torch.int16).int()
    eq = float((ai == bi).float().mean())
    within1 = float(((ai - bi).abs() <= 1).float().mean())
    return {"bitwise_equal_frac": eq, "within_1ulp_frac": within1}


def run_shape(kind, b, k_len, h_q, seed, workdir):
    import torch

    from isoexec.ops.attention.mla_sm100.fwd import mla_sm100_fwd, seg_tokens_for

    q_len = 1 if kind == "decode" else k_len
    torch.manual_seed(seed)
    q = (torch.randn(b * q_len, h_q, WIDTH, device="cuda") * 0.5).bfloat16()
    kv = (torch.randn(b * k_len, 1, WIDTH, device="cuda") * 0.5).bfloat16()
    blocks = -(-k_len // PAGE)
    cache = torch.zeros(b * blocks * PAGE, 1, WIDTH, device="cuda", dtype=torch.bfloat16)
    for i in range(b):
        cache[i * blocks * PAGE: i * blocks * PAGE + k_len] = kv[i * k_len:(i + 1) * k_len]
    cache = cache.view(b * blocks, PAGE, 1, WIDTH)
    table = torch.arange(b * blocks, dtype=torch.int32, device="cuda").view(b, blocks)
    cu = torch.arange(0, (b + 1) * q_len, q_len, dtype=torch.int32, device="cuda")
    used = torch.full((b,), k_len, dtype=torch.int32, device="cuda")
    seg = seg_tokens_for(h_q, k_len)
    res = {"kind": kind, "batch": b, "kv": k_len, "heads": h_q, "seg": seg}
    outs = {}
    for r in (1, 2):
        o, lse = mla_sm100_fwd(q, cache, table, cu, used, SCALE, seg, q_len, recipe=r)
        outs[r] = (o.clone(), lse.clone())
    ref_o, ref_lse = _oracle(q, kv, b, q_len, k_len, SCALE)
    vmax = float(kv[..., :LATENT].double().abs().max())
    io = Path(workdir) / f"in_{kind}_{b}_{k_len}_{h_q}.pt"
    fo = Path(workdir) / f"fa4_{kind}_{b}_{k_len}_{h_q}.pt"
    torch.save({"q": q.cpu(), "kv": kv.cpu(), "b": b, "q_len": q_len, "k_len": k_len,
                "scale": SCALE}, io)
    p = subprocess.run([FA4_PY, "-c", _FA4_CHILD, str(io), str(fo)], capture_output=True, text=True, check=False,
                       env=dict(__import__("os").environ, PYTHONPATH=FA4_REPO),
                       timeout=900)
    fa4 = torch.load(fo)["out"].cuda() if fo.exists() else None
    if fa4 is None:
        res["fa4_error"] = (p.stderr or p.stdout)[-600:]
    for r in (1, 2):
        res[f"v{r}_vs_fp64"] = _compare(outs[r][0], ref_o, vmax)
        res[f"v{r}_lse_max_abs"] = float((outs[r][1].double() - ref_lse).abs().max())
    res["v2_vs_v1_bits"] = _bf16_agreement(outs[2][0], outs[1][0])
    res["v2_vs_v1_lse_equal_frac"] = float((outs[2][1] == outs[1][1]).float().mean())
    if fa4 is not None:
        res["fa4_vs_fp64"] = _compare(fa4, ref_o, vmax)
        for r in (1, 2):
            res[f"v{r}_vs_fa4"] = {**_compare(outs[r][0], fa4, vmax), **_bf16_agreement(outs[r][0], fa4)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="prefill:4:1024:10,prefill:4:2048:10,prefill:4:2048:20,"
                                        "prefill:4:4096:5,prefill:1:2048:10,decode:8:4096:10")
    a = ap.parse_args(argv)
    rows = []
    with tempfile.TemporaryDirectory() as wd:
        for i, spec in enumerate(a.shapes.split(",")):
            k, b, kv, h = spec.split(":")
            r = run_shape(k, int(b), int(kv), int(h), 1000 + i, wd)
            rows.append(r)
            print(json.dumps(r), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
