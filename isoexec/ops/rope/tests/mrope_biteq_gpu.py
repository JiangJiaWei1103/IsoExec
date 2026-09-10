"""Explicit MRoPE positions: eager/fused equality, text collapse and batch permutation."""

import dataclasses

import torch

from isoexec.common.rope import resolve_rope
from isoexec.ops.rope.rope_fused import engine_rope_apply
from isoexec.ops.rope.rope_reference import rope_apply_eager
from isoexec.schema import Attn, SequenceContext


@torch.no_grad()
def run():
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20260907)
    def refuse_fallback(*args, **kwargs):
        raise AssertionError("MRoPE fused battery reached the eager fallback")

    fused = engine_rope_apply(refuse_fallback)
    checks = 0
    for n in (1, 17, 67):
        for interleaved in (False, True):
            spec = Attn(
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                rope_theta=10000.0,
                partial_rotary=0.5,
                mrope_section=(11, 11, 10),
                mrope_interleaved=interleaved,
            )
            pos = torch.arange(n, dtype=torch.int64, device=device)
            positions = torch.stack((pos, pos * 3 + 5, pos * 7 + 2))
            tables = resolve_rope(spec)
            assert torch.equal(tables(pos), tables(pos.expand(3, -1)))
            q = torch.randn((n, 4, 128), dtype=torch.bfloat16, device=device, generator=gen)
            k = torch.randn((n, 2, 128), dtype=torch.bfloat16, device=device, generator=gen)
            seq = SequenceContext(positions, torch.tensor([0, n], dtype=torch.int32, device=device), n)
            angles = tables(positions)
            ref = rope_apply_eager(q, k, angles, style=spec.rope_style, rotary_dim=spec.rotary_dim, seq=seq)
            got = fused(q, k, angles, style=spec.rope_style, rotary_dim=spec.rotary_dim, seq=dataclasses.replace(seq))
            assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(ref, got))
            order = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=device)
            perm_seq = dataclasses.replace(seq, positions=positions[:, order], rope_cos_sin=None)
            perm = fused(
                q[order],
                k[order],
                tables(perm_seq.positions),
                style=spec.rope_style,
                rotary_dim=spec.rotary_dim,
                seq=perm_seq,
            )
            assert all(torch.equal(a[order].view(torch.int16), b.view(torch.int16)) for a, b in zip(got, perm))
            checks += 3
    print(f"RESULT: PASS ({checks} MRoPE text-collapse, eager/fused and permutation checks)")


if __name__ == "__main__":
    run()
