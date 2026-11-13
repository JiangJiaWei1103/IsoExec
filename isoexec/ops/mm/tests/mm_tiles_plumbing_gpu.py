"""Plumbing gate for mm_tiles: does the flag actually reach the kernel, and is it bitwise-neutral?

Asserts the override took by counting launches through the tiled launcher -- an offline unit test
of the flag passes happily while the live run ignores it.

POST-VENDORING (kernel-ownership.md §5.3) the seam mm_tiles wraps is
``ops/mm/mm_batch_invariant.matmul_persistent``, our byte-for-byte copy, not
``vllm...batch_invariant.matmul_persistent``. Both are asserted here, and the second is the one
that would have gone quietly wrong: vLLM's module attribute is rebound to a LATE-RESOLVING
trampoline by ``mm_runtime_seam``, precisely so that a tile install happening after the seam still
reaches a forward that entered through vLLM's own registration. A by-value bind would leave the
engine on the untiled kernel while the trainer ran the tiled one -- a split-brain that no bitwise
gate on either side alone would see.
"""

import os

import torch

if not torch.cuda.is_available():  # promoted nightly battery: needs one CUDA device
    print("SKIP: no CUDA device")
    raise SystemExit(0)

os.environ["ISOEXEC_MM_TILES"] = "1"
os.environ["ISOEXEC_MM_TILES_DECODE_BUCKET"] = "1"
from vllm.model_executor.determinism import batch_invariant as bi

from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_tiles
from isoexec.ops.moe.moe_sm90.moe_batch_invariant import (
    _install_moe_matmul_invariance,
)

# a deliberately NON-default table so a no-op install is detectable
mm_tiles._TILE_TABLE = {
    (5120, 4352, torch.bfloat16): mm_tiles._TILE_TABLE[(5120, 4352, torch.bfloat16)],
    (2048, 128, torch.bfloat16): dict(
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_stages=3, num_warps=4
    ),
    (2048, 1, torch.bfloat16): dict(
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=16, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_stages=3, num_warps=4
    ),
    (2048, 256, torch.float32): dict(
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, GROUP_SIZE_M=8, num_stages=3, num_warps=4
    ),
}
_install_moe_matmul_invariance()


# reference BEFORE the tile install, through the real aten::mm dispatch
def bits(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


cases = [
    (320, 2048, 128, torch.bfloat16),
    (320, 2048, 1, torch.bfloat16),
    (320, 2048, 256, torch.float32),
    (8192, 2048, 128, torch.bfloat16),
    (64, 2048, 256, torch.float32),
    (320, 2048, 777, torch.bfloat16),
]  # unlisted shape -> must fall through to stock
# Exercise the production 27B/35B decode entries, their trainer-bucket fallthrough,
# and actual B176 rows. Keep this gate tied to the table rather than a test copy.
decode_keys = [(5120, n, torch.bfloat16) for n in (4120, 3584, 4352, 8704)]
decode_keys += [(2048, n, torch.bfloat16) for n in (3088, 2304, 256)]
mm_tiles._DECODE_TILE_TABLE = {key: mm_tiles._DECODE_TILE_TABLE[key] for key in decode_keys}
cases += [(m, k, n, dt) for k, n, dt in decode_keys for m in (1, 176, 400, 2048)]
cases += [(m, 5120, 4352, torch.bfloat16) for m in (192, 193, 220, 383, 384, 512, 700, 1023, 1024)]
refs = {}
for M, K, N, dt in cases:
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.float32, generator=g).to(dt)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32, generator=g).to(dt)
    refs[(M, K, N, dt)] = (a, b, torch.mm(a, b).clone())

assert mm_tiles.install_mm_tiles() is True, "install_mm_tiles returned False with flag=1 and a table"
assert getattr(V.matmul_persistent, "_isoexec_tiled", False), "OVERRIDE DID NOT TAKE"
assert mm_tiles.install_mm_tiles() is True and getattr(V.matmul_persistent, "_isoexec_tiled", False), "not idempotent"

# The engine's own entry point must reach the SAME tiled chain, or the two runtimes diverge.
assert getattr(bi.matmul_persistent, "_isoexec_vendored", False), (
    "vLLM's matmul_persistent is not the vendored trampoline -- mm_runtime_seam did not install, "
    "so a forward entering through vLLM's registration would run upstream's kernel"
)
_probe = torch.randn(320, 2048, device="cuda", dtype=torch.bfloat16)
_probe_w = torch.randn(2048, 128, device="cuda", dtype=torch.bfloat16)
assert torch.equal(bi.matmul_persistent(_probe, _probe_w), V.matmul_persistent(_probe, _probe_w)), (
    "the engine entry point and the trainer entry point resolve to DIFFERENT kernels after a tile "
    "install -- the seam bound by value instead of resolving late"
)

# count how many launches actually go through the tiled branch
hits = {"tiled": 0, "fallthrough": 0}
tiled = V.matmul_persistent
actual_tiled = []
run_tiled = mm_tiles._run_tiled


def counted_launch(a, b, cfg, bias=None):
    if cfg != mm_tiles._STOCK_CFG.get(a.dtype):
        actual_tiled.append((a.shape[0], a.shape[1], b.shape[1]))
    return run_tiled(a, b, cfg, bias)


mm_tiles._run_tiled = counted_launch


def counting(a, b, bias=None):
    key = (a.shape[1], b.shape[1], a.dtype)
    takes_tile = key in mm_tiles._TILE_TABLE or (a.shape[0] < mm_tiles._DECODE_M_MAX and key in decode_keys)
    hits["tiled" if takes_tile else "fallthrough"] += 1
    return tiled(a, b, bias=bias) if bias is not None else tiled(a, b)


V.matmul_persistent = counting

bad = 0
for (M, K, N, dt), (a, b, ref) in refs.items():
    got = torch.mm(a, b)
    d = int((bits(ref) != bits(got)).sum())
    bad += d
    print(f"  [{M},{K}]@[{K},{N}] {str(dt).split('.')[-1]:<9} bitdiff={d}")
print(f"\n  dispatch: {hits['tiled']} launches took the TILED path, {hits['fallthrough']} fell through to stock")
expected_tiled = sum(k in mm_tiles._TILE_TABLE or (m < mm_tiles._DECODE_M_MAX and k in decode_keys)
                     for m, K, N, dt in cases for k in [(K, N, dt)])
assert hits["tiled"] == expected_tiled, f"expected {expected_tiled} tiled launches, got {hits['tiled']}"
assert hits["fallthrough"] == len(cases) - expected_tiled, "the unlisted shape / trainer bucket did not fall through to stock"
assert len(actual_tiled) == expected_tiled, f"only {len(actual_tiled)} actual tiled launches: an entry was rejected or bypassed"
assert bad == 0, f"{bad} bits differ -- re-tiling changed the result"

# NEGATIVE CONTROL: with the flag off, install must decline
mm_tiles._TILE_LOG_ONCE = False
os.environ["ISOEXEC_MM_TILES"] = "0"
assert mm_tiles.install_mm_tiles() is False, "install ran with the flag OFF -- default-off is broken"
print("  flag-off negative control: install declined  OK")
print("\nPLUMBING GATE PASS")
