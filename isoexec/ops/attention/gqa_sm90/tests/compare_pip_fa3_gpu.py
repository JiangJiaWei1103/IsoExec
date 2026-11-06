"""Qualify gqa_sm90 against the pip-built FA3 wheel it replaced (``flash_attn_3`` @ the same commit).

Run once in a runtime that still has the wheel (setup before the vendoring, or any venv with
``flash_attn_interface`` built from FA3_COMMIT with the old ``[fa3.build_env]``):

    python -m isoexec.ops.attention.gqa_sm90.tests.compare_pip_fa3_gpu [--workdir DIR]

Each side runs in its own process (so neither library can resolve the other's symbols) on the same
seeded inputs and saves its tensors; the parent compares raw bits. The reference side calls FA3
exactly the way production did before the refactor:

* trainer forward/backward: ``torch.nn.attention.varlen.varlen_attn`` on torch's ``FA3`` impl
  (``num_splits=1``, window (-1, 0)), backward through torch's autograd (``deterministic`` =
  ``torch.are_deterministic_algorithms_enabled()``, False in production), plus the wheel's
  ``_flash_attn_backward(deterministic=True)`` for head dims FA3 can run deterministically;
* engine paged forward: ``varlen_attn_out`` with ``block_table``/``seqused_k`` (vLLM binding);
* absorbed MLA: ``flash_attn_with_kvcache`` with ``qv`` (the (64, 512) kernel).

The gqa side uses gqa_sm90's public functions. Exit status 1 on any bit difference.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

#: (label, total q heads, kv heads, head dim, packed sequence lengths). The Qwen3.5-35B-A3B rows are
#: its attention layers at the trainer's TP=4 (4 q heads over 1 gathered kv head), the engine's TP=8
#: (2 over 1) and TP=1 (16 over 2), on a 20480-token packed microbatch.
TRAINER_CASES = (
    ("35b-tp4 d256 pack20480", 4, 1, 256, (2049, 8190, 6000, 4241)),
    ("35b-tp8 d256", 2, 1, 256, (1, 17, 300, 2048, 3000)),
    ("35b-tp1 d256", 16, 2, 256, (513, 1700, 129)),
    ("d128 gqa8", 16, 2, 128, (1, 64, 1000, 2500)),
    ("d64 mha", 4, 4, 64, (77, 1024, 333)),
    ("mla-unabsorbed d192/v128", 4, 4, (192, 128), (5, 300, 900)),
)
#: (label, q heads, kv heads, head dim, page size, kv lengths, new query rows per sequence).
PAGED_CASES = (
    ("35b-tp8 decode", 2, 1, 256, 256, (1, 300, 2049, 8191, 10240), (1, 1, 1, 1, 1)),
    ("35b-tp8 prefill", 2, 1, 256, 256, (2048, 517, 9000), (2048, 517, 100)),
    ("35b-tp4 mixed", 4, 1, 256, 64, (40, 1500, 3000), (40, 1, 7)),
    ("d128 decode", 16, 2, 128, 16, (5, 999, 4096), (1, 1, 1)),
)
#: (label, heads, kv lengths): absorbed MLA paged decode/prefill, latent 512, rope 64, page 64.
MLA_CASES = (("mla absorbed", 16, (3, 200, 1500)),)


def _cu(lens, device):
    import torch

    out = torch.zeros(len(lens) + 1, dtype=torch.int32, device=device)
    out[1:] = torch.tensor(lens, device=device).cumsum(0)
    return out


def _trainer_inputs(case, device):
    import torch

    _, hq, hk, d, lens = case
    d, dv = d if isinstance(d, tuple) else (d, d)
    g = torch.Generator(device=device).manual_seed(zlib.crc32(case[0].encode()))
    T = sum(lens)
    q = torch.randn(T, hq, d, device=device, generator=g).to(torch.bfloat16)
    k = torch.randn(T, hk, d, device=device, generator=g).to(torch.bfloat16)
    v = torch.randn(T, hk, dv, device=device, generator=g).to(torch.bfloat16)
    do = torch.randn(T, hq, dv, device=device, generator=g).to(torch.bfloat16)
    return q, k, v, do, _cu(lens, device), max(lens), d ** -0.5


def _paged_inputs(case, device):
    import torch

    _, hq, hk, d, page, kv_lens, q_lens = case
    g = torch.Generator(device=device).manual_seed(zlib.crc32(case[0].encode()))
    pages = [(n + page - 1) // page for n in kv_lens]
    nblocks = sum(pages) + 3
    k_cache = torch.randn(nblocks, page, hk, d, device=device, generator=g).to(torch.bfloat16)
    v_cache = torch.randn(nblocks, page, hk, d, device=device, generator=g).to(torch.bfloat16)
    perm = torch.randperm(nblocks, device=device, generator=g).to(torch.int32)
    table = torch.zeros(len(kv_lens), max(pages), dtype=torch.int32, device=device)
    at = 0
    for i, n in enumerate(pages):
        table[i, :n] = perm[at:at + n]
        at += n
    q = torch.randn(sum(q_lens), hq, d, device=device, generator=g).to(torch.bfloat16)
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    return q, k_cache, v_cache, _cu(q_lens, device), seqused, table, max(q_lens), max(kv_lens), d ** -0.5


def _mla_inputs(case, device):
    import torch

    from isoexec.ops.attention.mla_absorbed import pack_latent

    _, h, lens = case
    g = torch.Generator(device=device).manual_seed(7)
    T = sum(lens)
    c = torch.randn(T, 512, device=device, generator=g).to(torch.bfloat16)
    kpe = torch.randn(T, 64, device=device, generator=g).to(torch.bfloat16)
    q_lat = torch.randn(T, h, 512, device=device, generator=g).to(torch.bfloat16)
    q_pe = torch.randn(T, h, 64, device=device, generator=g).to(torch.bfloat16)
    cache, table = pack_latent(c, kpe, lens, 64)
    lengths = torch.tensor(lens, dtype=torch.int32, device=device)
    return q_lat, q_pe, cache, table, _cu(lens, device), lengths, max(lens), 576 ** -0.5


def _run_ref(out: Path) -> None:
    import torch
    import torch.nn.attention.varlen as tv
    from flash_attn_interface import _flash_attn_backward, flash_attn_with_kvcache
    from torch.nn.attention import activate_flash_attention_impl

    activate_flash_attention_impl("FA3")
    dev = "cuda"
    res = {}
    for case in TRAINER_CASES:
        q, k, v, do, cu, m, scale = _trainer_inputs(case, dev)
        o, lse, *_ = torch.ops.aten._flash_attention_forward(q, k, v, cu, cu, m, m, 0.0, True, False, scale=scale,
                                                              window_size_left=-1, window_size_right=0, num_splits=1)
        leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
        y = tv.varlen_attn(*leaves, cu, cu, m, m, scale=scale, num_splits=1, enable_gqa=q.shape[1] != k.shape[1],
                           window_size=(-1, 0))
        y.backward(do)
        res[case[0]] = {"out": o, "lse": lse, "out_varlen": y.detach(), "dq": leaves[0].grad, "dk": leaves[1].grad,
                        "dv": leaves[2].grad}
        d = max(q.shape[-1], v.shape[-1])
        if d <= 128:
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            _flash_attn_backward(do, q, k, v, o, lse, cu, cu, None, None, m, m, dq, dk, dv, scale, True, -1, 0, 0.0,
                                 True)
            res[case[0]].update(det_dq=dq, det_dk=dk, det_dv=dv)
    for case in PAGED_CASES:
        q, kc, vc, cuq, used, table, mq, mk, scale = _paged_inputs(case, dev)
        o = torch.empty_like(q)
        tv.varlen_attn_out(o, q, kc, vc, cuq, None, mq, mk, scale=scale, window_size=(-1, 0),
                           enable_gqa=q.shape[1] != kc.shape[2], seqused_k=used, block_table=table, num_splits=1)
        res[case[0]] = {"out": o}
    for case in MLA_CASES:
        q_lat, q_pe, cache, table, cu, lengths, m, scale = _mla_inputs(case, dev)
        o = flash_attn_with_kvcache(q=q_pe, k_cache=cache[..., 512:].unsqueeze(-2), v_cache=cache[..., :512].unsqueeze(-2),
                                    qv=q_lat, cache_seqlens=lengths, page_table=table, cu_seqlens_q=cu,
                                    max_seqlen_q=m, softmax_scale=scale, causal=True, window_size=(-1, 0), num_splits=1)
        res[case[0]] = {"out": o}
    torch.save({k: {n: t.cpu() for n, t in v.items()} for k, v in res.items()}, out)


def _run_gqa(out: Path) -> None:
    import torch

    from isoexec.ops.attention.gqa_sm90 import ops

    dev = "cuda"
    res = {}
    for case in TRAINER_CASES:
        q, k, v, do, cu, m, scale = _trainer_inputs(case, dev)
        o, lse = ops.varlen_fwd(q, k, v, cu, cu, m, m, scale)
        leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
        y = ops.varlen_attention(*leaves, cu, cu, m, m, scale)
        y.backward(do)
        res[case[0]] = {"out": o, "lse": lse, "out_varlen": y.detach(), "dq": leaves[0].grad, "dk": leaves[1].grad,
                        "dv": leaves[2].grad}
    for case in PAGED_CASES:
        q, kc, vc, cuq, used, table, mq, mk, scale = _paged_inputs(case, dev)
        o = torch.empty_like(q)
        ops.paged_fwd(q, kc, vc, cuq, used, table, mq, mk, scale, out=o)
        res[case[0]] = {"out": o}
    for case in MLA_CASES:
        q_lat, q_pe, cache, table, cu, lengths, m, scale = _mla_inputs(case, dev)
        o = ops.flash_attn_paged(q=q_pe, k=cache[..., 512:].unsqueeze(-2), v=cache[..., :512].unsqueeze(-2), q_v=q_lat,
                                 max_seqlen_q=m, cu_seqlens_q=cu, max_seqlen_k=m, seqused_k=lengths, block_table=table,
                                 softmax_scale=scale, causal=True, window_size=(-1, 0), num_splits=1)
        res[case[0]] = {"out": o}
    torch.save({k: {n: t.cpu() for n, t in v.items()} for k, v in res.items()}, out)


def _bits(t):
    import torch

    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def compare(ref_path: Path, gqa_path: Path) -> bool:
    import torch

    ref, got = torch.load(ref_path), torch.load(gqa_path)
    ok = True
    for label, tensors in ref.items():
        for name, r in tensors.items():
            g = got[label][name.removeprefix("det_")]
            if name in ("dq", "dk", "dv"):
                # Production's backward (torch autograd on the wheel, deterministic=False): FA3's atomic
                # mode. Not a bitwise claim; at d <= 128 ours runs FA3's deterministic mode instead.
                diff = (r.float() - g.float()).abs().max().item()
                print(f"  {label:28s} {name:7s} vs production atomic-mode bwd: max|diff| = {diff:.3e}")
                continue
            same = r.shape == g.shape and torch.equal(_bits(r), _bits(g))
            ok &= same
            print(f"  {label:28s} {name:7s} {'BITWISE' if same else 'DIFFERENT'} {tuple(r.shape)}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--side", choices=("ref", "gqa"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.side:
        (_run_ref if args.side == "ref" else _run_gqa)(args.out)
        return 0
    work = args.workdir or Path(tempfile.mkdtemp(prefix="gqa_sm90_vs_wheel_"))
    work.mkdir(parents=True, exist_ok=True)
    for side in ("ref", "gqa"):
        subprocess.run([sys.executable, "-m", __spec__.name, "--side", side, "--out", str(work / f"{side}.pt")],
                       check=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    ok = compare(work / "ref.pt", work / "gqa.pt")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
