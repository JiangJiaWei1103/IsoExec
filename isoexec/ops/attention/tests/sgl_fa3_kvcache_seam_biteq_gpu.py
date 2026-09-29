"""Compare sgl_fa3_kvcache_ns1 paged decode with the trainer's last prefill row using raw bits.
At head_dim=64 every draw must match through 128 keys and at least one draw per longer length must differ;
head_dim=128 must match, while head_dim=256 is kernel evidence only and does not widen backend admission.
Exit status is 0 for expected outcomes, 1 for failed assertions and 2 when comparison is unavailable."""

from __future__ import annotations

import argparse
import sys

import torch

from isoexec.ops._testing import bitwise_equal

BF16 = torch.bfloat16
DEV = "cuda"

#: Lengths swept per arm. 128/129 straddle the boundary the archived gate recorded.
LENGTHS = (1, 16, 64, 128, 129, 256, 512, 1024, 4096)

#: Lengths at or below which the red arm must be bitwise in EVERY draw. Above it, divergence must
#: be present but need not appear in every draw -- see the docstring.
RED_SAFE_KEYS = 128

#: (label, h_q, h_kv, head_dim, divergence_expected_above_RED_SAFE_KEYS).
ARMS = (
    ("head_dim 64 (SGL_FA3_RED_HEAD_DIMS)", 8, 1, 64, True),
    ("head_dim 128 (SGL_FA3_BITWISE_HEAD_DIMS)", 8, 1, 128, False),
    ("head_dim 256 (35B engine shard; no domain evidence today)", 2, 1, 256, False),
)

#: Draws per length: every population at every seed, so "at least one draw differs" is a real sweep.
SEEDS = (0, 1, 2)

POPULATIONS = ("normal", "large", "small")


def _draw(n, h, d, seed, population):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(n, h, d, device=DEV, dtype=torch.float32, generator=g)
    if population == "large":
        x = x * 64.0
    elif population == "small":
        x = x * 2.0**-9
    else:
        x = x * 1.0
    return x.to(BF16)


def _page(k, v, length, page):
    h_kv, d = k.shape[1], k.shape[2]
    nb = (length + page - 1) // page
    kc = torch.zeros(nb, page, h_kv, d, device=DEV, dtype=k.dtype)
    vc = torch.zeros(nb, page, h_kv, d, device=DEV, dtype=v.dtype)
    for j in range(nb):
        n = min(page, length - j * page)
        kc[j, :n] = k[j * page : j * page + n]
        vc[j, :n] = v[j * page : j * page + n]
    return kc, vc, torch.arange(nb, device=DEV, dtype=torch.int32).unsqueeze(0)


def compare(length, h_q, h_kv, d, seed, pop_q, pop_kv, page):
    """``(differing_elements, max_abs_diff)`` for sgl-kernel decode vs the trainer's row L-1."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    from isoexec.ops.attention import varlen_core

    q = _draw(length, h_q, d, seed, pop_q)
    k = _draw(length, h_kv, d, seed + 1, pop_kv)
    v = _draw(length, h_kv, d, seed + 2, pop_kv)
    scale = d**-0.5
    varlen_core._VARLEN.mods.clear()
    cu = torch.tensor([0, length], dtype=torch.int32, device=DEV)
    ref = varlen_core.attention_core_varlen(q, k, v, cu, length, scale)[length - 1 : length]

    kc, vc, page_table = _page(k, v, length, page)
    got = flash_attn_with_kvcache(
        q[length - 1 : length].unsqueeze(0),
        kc,
        vc,
        cache_seqlens=torch.tensor([length], device=DEV, dtype=torch.int32),
        page_table=page_table,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, 0),
        num_splits=1,
        ver=3,
    )
    if isinstance(got, tuple):
        got = got[0]
    got = got.reshape(1, h_q, d)
    if bitwise_equal(ref, got):
        return 0, 0.0
    diff = (ref.float() - got.float()).abs()
    return int((ref.float() != got.float()).sum()), diff.max().item()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pages", type=int, nargs="+", default=[64])
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("INCOMPLETE: no CUDA device; this is a kernel claim and cannot be checked here")
        return 2
    try:
        import sgl_kernel.flash_attn  # noqa: F401
    except Exception as exc:
        print(f"INCOMPLETE: sgl_kernel is not importable here ({type(exc).__name__}); "
              "this battery compares SGLang's own FA3 kernel and needs it installed")
        return 2
    from torch.nn.attention import activate_flash_attention_impl, current_flash_attention_impl

    activate_flash_attention_impl("FA3")
    if current_flash_attention_impl() != "FA3":
        print("INCOMPLETE: FA3 could not be activated; the registered pin is FA3 (spec.FLASH_IMPL)")
        return 2

    failures = []
    checks = 0
    for page in args.pages:
        for label, h_q, h_kv, d, diverges in ARMS:
            print(f"\n{label}  (h_q={h_q}, h_kv={h_kv}, d={d}, page={page})")
            for length in LENGTHS:
                cells = []
                for population in POPULATIONS:
                    for seed in SEEDS:
                        n, worst = compare(
                            length, h_q, h_kv, d, length * 97 + seed * 13 + d, population, population, page
                        )
                        cells.append((n, worst, population, seed))
                differing = [c for c in cells if c[0] > 0]
                checks += 1
                above = diverges and length > RED_SAFE_KEYS
                if above:
                    if differing:
                        worst = max(c[1] for c in differing)
                        print(f"  PASS  L={length:5d} {len(differing)}/{len(cells)} draws differ, "
                              f"max|diff|={worst:.3e} -- the archived gate's divergence is present")
                    else:
                        failures.append(
                            f"{label} L={length}: bitwise in all {len(cells)} draws, but the archived "
                            "gate recorded a divergence past 128 keys. Either sgl-kernel changed -- so "
                            "SGL_FA3_RED_HEAD_DIMS is now wrong -- or this reproduction is not the call "
                            "that gate made, and its agreement on the other arms means nothing"
                        )
                        print(f"  FAIL  L={length:5d} bitwise in all draws; a DIVERGENCE was required")
                elif differing:
                    worst = max(c[1] for c in differing)
                    pops = sorted({c[2] for c in differing})
                    failures.append(
                        f"{label} L={length}: {len(differing)}/{len(cells)} draws differ "
                        f"({pops}), max|diff|={worst:.3e}"
                    )
                    print(f"  FAIL  L={length:5d} {len(differing)}/{len(cells)} draws differ, "
                          f"max|diff|={worst:.3e}")
                else:
                    print(f"  PASS  L={length:5d} bitwise in all {len(cells)} draws")

    print(f"\n{checks - len(failures)}/{checks} arms behaved as asserted")
    for line in failures:
        print("  - " + line)
    if not failures:
        print(
            "\nNote: head_dim 256 is bitwise at every length tried, and sgl_fa3_admissible refuses it\n"
            "today for having no evidence. This is kernel-level evidence, not backend-level: the\n"
            "binding reaches this kernel through SGLang's get_attn_backend().forward, whose argument\n"
            "mapping is not exercised here. Widening SGL_FA3_BITWISE_HEAD_DIMS needs that in the loop."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
