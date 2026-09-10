"""Bitwise gate for the fused attention RoPE kernel and its cos/sin hoist.

Ten sections, each labelled where it starts: shape coverage, reference identity, hoist liveness,
FFMA contraction, FTZ, tile independence, adversarial inputs, eligibility, decode/graph replay, and
the OpTable entry point.

WHAT THE REFERENCE IS, since it moved. `rope.apply`'s eager twin is now
`ops/rope/rope_reference.rope_apply_eager` -- the VENDORED, byte-for-byte copy of megatron's stock
`_apply_rotary_pos_emb_bshd` (kernel-ownership §5 step 5). Section [2] still checks the local
transcription against the REAL megatron function when megatron is importable, because a gate for a
kernel claimed bitwise-equal to upstream must be able to see upstream.

WHAT THE SUBJECT IS, since that moved too. The bridge-era route into the engine --
`install_engine_fused_rope`, a monkeypatch on `rope_utils._apply_rotary_pos_emb_bshd` gated on a
mark the bridge stamped on `freqs` -- was deleted with the bridge model that produced the mark. The
production caller is the OpTable binding `engine_rope_apply`, so the eligibility (`[8]`) and decode
(`[9]`) sections exercise THAT, and every section that needs hoisted cos/sin either calls the live
`cos_sin_bshd` or builds the table with the two stock expressions inline.

Run: CUDA_VISIBLE_DEVICES=<gpu> uv run --isolated --extra isoexec \
        PYTHONPATH=. python isoexec/ops/rope/tests/rope_fused_gpu.py
"""

import os
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

if not torch.cuda.is_available():  # promoted nightly battery: needs one CUDA device
    print("SKIP: no CUDA device")
    raise SystemExit(0)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 7)))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ftz_check import assert_no_ftz  # noqa: E402

from isoexec.ops._testing import (
    bitwise_equal,  # noqa: E402
)
from isoexec.ops.rope import rope_fused as rf  # noqa: E402

DEV = "cuda"

# Every shape the install touches on Qwen3.5-35B-A3B: head_dim=256, rotary_dim=64, and at TP8 a
# rank sees H=2 (query) / H=1 (key). D=R is the full-rotary case other models here hit.
PROD_HEADS = (2, 1)
PROD_D, PROD_R = 256, 64
# (64, 16) is the tiny oracle model the M5 gate serves: head_dim 64, partial_rotary_factor 0.25.
SHAPES = [(D, R) for D, R in ((256, 64), (256, 256), (128, 64), (64, 64), (192, 64), (64, 16))]

_fails = []
_checks = 0


_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def check(name, a, b):
    """`torch.equal`, but on bit patterns for float dtypes.

    Plain `torch.equal` on floats says `-0.0 == +0.0` (which hides negation bugs) and `NaN != NaN`.
    """
    global _checks
    _checks += 1
    ok = a.shape == b.shape and a.dtype == b.dtype
    if ok:
        av, bv = (a.view(_BITS[a.dtype]), b.view(_BITS[b.dtype])) if a.dtype in _BITS else (a, b)
        ok = torch.equal(av, bv)
    if not ok:
        n = (a != b).sum().item() if a.shape == b.shape else -1
        _fails.append(f"{name}: {n}/{a.numel()} differ")
        print(f"  FAIL {name}: {n}/{a.numel()} differ")
    return ok


def expect_differs(name, a, b):
    """A control: these must differ, or the thing it protects is not being protected."""
    global _checks
    _checks += 1
    if torch.equal(a, b):
        _fails.append(f"{name}: identical, control is VACUOUS")
        print(f"  FAIL {name}: identical -- this control proves nothing")
        return False
    print(f"  ok   {name}: differs in {(a != b).sum().item()}/{a.numel()} (control has teeth)")
    return True


def expect(name, cond, detail=""):
    global _checks
    _checks += 1
    if not cond:
        _fails.append(f"{name}: {detail}")
        print(f"  FAIL {name}: {detail}")
    return cond


# =================================================================================================
# the reference: megatron's stock _apply_rotary_pos_emb_bshd, transcribed. Section [2] checks the
# transcription against the real thing.
# =================================================================================================
def _rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def eager_stock(t, freqs, mscale=1.0):
    rot_dim = freqs.shape[-1]
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    cos_ = (torch.cos(freqs) * mscale).to(t.dtype)
    sin_ = (torch.sin(freqs) * mscale).to(t.dtype)
    t = (t * cos_) + (_rotate_half(t) * sin_)
    return torch.cat((t, t_pass), dim=-1)


def eager_fp32_patched(t, freqs, mscale=1.0):
    """megatron_patches' variant -- the wrong reference for this kernel. Used as a control."""
    rot_dim = freqs.shape[-1]
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    in_dtype = t.dtype
    cos_ = (torch.cos(freqs) * mscale).to(in_dtype).to(torch.float32)
    sin_ = (torch.sin(freqs) * mscale).to(in_dtype).to(torch.float32)
    tf = t.to(torch.float32)
    out = (tf * cos_) + (_rotate_half(tf) * sin_)
    return torch.cat((out.to(in_dtype), t_pass), dim=-1)


def make_freqs(S, R, seed=0, device=DEV):
    """A real rotary frequency table: theta=1e7 (the model's rope_theta), positions 0..S-1."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    inv = 1.0 / (1.0e7 ** (torch.arange(0, R // 2, dtype=torch.float32) / (R // 2)))
    pos = torch.randperm(1 << 15, generator=g)[:S].float()  # ragged absolute positions, as decode has
    f = torch.outer(pos, inv)
    return torch.cat((f, f), dim=-1).to(device).view(S, 1, 1, R).contiguous()


def cos_sin_doubled(freqs, dtype, mscale=1.0):
    """Stock's two expressions on an ALREADY-DOUBLED [S,1,1,R] table, inline.

    The deleted installer had a `_cos_sin_for` helper that memoized exactly this; the live hoist
    (`rf.cos_sin_bshd`, section [3]) memoizes it from the HALF-angle table a `rope.apply` binding is
    handed. Sections that only need the values, not the memo, compute them here so they are testing
    the kernel rather than a cache.
    """
    return (torch.cos(freqs) * mscale).to(dtype), (torch.sin(freqs) * mscale).to(dtype)


def fused(t, freqs, mscale=1.0):
    cos_, sin_ = cos_sin_doubled(freqs, t.dtype, mscale)
    return rf.fused_rope_bshd(t, cos_, sin_)


def _ctx(freqs):
    """A `SequenceContext` for one forward, as a host builds it: the fields the fused rope reads are
    `rope_freqs` (already resolved -- this section hands `freqs` in directly) and `rope_cos_sin`,
    which starts empty. `positions` / `cu_seqlens` / `max_q` are the required host facts."""
    from isoexec.schema import SequenceContext

    T = int(freqs.shape[0])
    return SequenceContext(
        positions=torch.arange(T, dtype=torch.int64, device=DEV),
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device=DEV),
        max_q=T,
        rope_freqs=freqs,
    )


def half_freqs(S, R, seed=0):
    """The HALF-angle table a `rope.apply` binding is handed: [S, R//2], not megatron's doubled emb."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    inv = 1.0 / (1.0e7 ** (torch.arange(0, R // 2, dtype=torch.float32) / (R // 2)))
    pos = torch.randperm(1 << 15, generator=g)[:S].float()
    return torch.outer(pos, inv).to(DEV).contiguous()


# The eager twin is `ops/rope/rope_reference.rope_apply_eager` -- the VENDORED stock-mcore function
# the host binds since kernel-ownership §5 step 5. Imported from `ops/` rather than from the host so
# this gate does not drag a runtime host into a kernel test; it is the same callable object the host
# puts in the table.
from isoexec.ops.rope.rope_reference import (  # noqa: E402
    rope_apply_eager as _eager_rope,
)

#: The production caller: what `runtimes/vllm/wrapper.engine_op_table` binds for
#: `rope.apply`. Sections [8], [9] and [10] all exercise this, because it is the only route the
#: fused kernel has into an engine.
_table_rope = rf.engine_rope_apply(_eager_rope)


# =================================================================================================
print("[1] bitwise vs eager stock, every production shape x dtype x token count")
for D, R in SHAPES:
    for dt in (torch.bfloat16, torch.float16):
        for H in PROD_HEADS + (8,):
            for S in (1, 7, 320, 1024, 8192):
                torch.manual_seed(S * 131 + D * 7 + R + H)
                t = torch.randn(S, 1, H, D, dtype=dt, device=DEV)
                fq = make_freqs(S, R, seed=S + D)
                check(f"D={D} R={R} {str(dt)[6:]} H={H} S={S}", fused(t, fq), eager_stock(t, fq))
# batch > 1 (prefill can pack b>1 on the trainer-shaped path; the kernel indexes s = row//(B*H))
for B in (2, 3):
    torch.manual_seed(B)
    t = torch.randn(64, B, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
    fq = make_freqs(64, PROD_R, seed=B)
    check(f"B={B}", fused(t, fq), eager_stock(t, fq))
# Strided input: qkv splits are not always contiguous, and a contiguity requirement would make the
# kernel silently fall back on some shard geometries.
for nm, mk in (
    ("head-slice", lambda: torch.randn(320, 1, 6, PROD_D, dtype=torch.bfloat16, device=DEV)[:, :, 1:3]),
    ("feature-slice", lambda: torch.randn(320, 1, 2, PROD_D * 2, dtype=torch.bfloat16, device=DEV)[..., :PROD_D]),
    ("seq-slice", lambda: torch.randn(640, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)[::2]),
):
    torch.manual_seed(hash(nm) % 10000)
    ts = mk()
    fq = make_freqs(ts.shape[0], PROD_R, seed=11)
    expect(f"strided {nm} is eligible-shaped", ts.stride(-1) == 1 and not ts.is_contiguous(), f"{ts.stride()}")
    check(f"strided {nm}", fused(ts, fq), eager_stock(ts, fq))
# mscale != 1.0 (yarn concentration factor). Must be part of the cache key AND the arithmetic.
for ms in (1.0, 0.7071067811865476, 1.3):
    torch.manual_seed(int(ms * 1000))
    t = torch.randn(320, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
    fq = make_freqs(320, PROD_R, seed=9)
    check(f"mscale={ms}", fused(t, fq, ms), eager_stock(t, fq, ms))

# =================================================================================================
print("\n[2] the REFERENCE is the right one -- stock, not the fp32 patch")
torch.manual_seed(2)
t = torch.randn(512, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
fq = make_freqs(512, PROD_R, seed=2)
try:
    from megatron.core.models.common.embeddings.rope_utils import (
        _apply_rotary_pos_emb_bshd as _meg_bshd,
    )

    check("transcription == real megatron stock", eager_stock(t, fq), _meg_bshd(t, fq))
    check("kernel == real megatron stock", fused(t, fq), _meg_bshd(t, fq))
except Exception as e:  # pragma: no cover
    print(f"  SKIP megatron not importable ({type(e).__name__}: {e}) -- transcription unverified")
    _fails.append("megatron stock reference not verified")
# The control that makes [1] meaningful: the fp32 patched form must be a different function, or
# matching one says nothing about matching the other.
expect_differs("stock vs fp32-patched rope", eager_stock(t, fq), eager_fp32_patched(t, fq))
expect_differs("kernel vs fp32-patched rope", fused(t, fq), eager_fp32_patched(t, fq))

# =================================================================================================
print("\n[3] the HOIST -- and proof it is not inert")
# The live hoist is `cos_sin_bshd`: it takes the HALF-angle table a `rope.apply` binding is handed
# (`SequenceContext.rope_freqs`, ONE object per forward), doubles it exactly as stock's `get_emb`
# does, and parks the pair on `SequenceContext.rope_cos_sin` -- the same per-forward object the
# angles ride. There is no module-level entry and nothing is attached to the freqs tensor: the two
# earlier shapes of this memo (an attribute on the tensor, then a module-level weakref slot) were
# both hidden per-forward state. (The bridge installer had its own memo over the already-doubled
# table; it was deleted with the installer, and this is the one that runs.)
rf.HOIST_STATS.update(calls=0, computes=0)
hf = half_freqs(320, PROD_R, seed=3)
seq3 = _ctx(hf)
for layer in range(10):  # 10 attention layers x {query, key} = the real per-forward call count
    for H in PROD_HEADS:
        torch.manual_seed(layer * 10 + H)
        t3 = torch.randn(320, 1, H, PROD_D, dtype=torch.bfloat16, device=DEV)
        cos_, sin_ = rf.cos_sin_bshd(hf, t3.dtype, PROD_R, seq=seq3)
        fq3 = torch.cat((hf, hf), dim=-1).view(320, 1, 1, PROD_R)
        check(f"hoisted layer={layer} H={H}", rf.fused_rope_bshd(t3, cos_, sin_), eager_stock(t3, fq3))
expect(
    "hoist: 1 compute per forward",
    rf.HOIST_STATS == {"calls": 20, "computes": 1},
    f"got {rf.HOIST_STATS} -- expected 20 calls, 1 compute",
)
print(f"  ok   {rf.hoist_report()}")
expect("the pair is ON the context", seq3.rope_cos_sin is not None, "seq.rope_cos_sin was never filled")
expect(
    "and it is the pair the caller got",
    seq3.rope_cos_sin[0] is cos_ and seq3.rope_cos_sin[1] is sin_,
    "the context holds a different pair than the one returned",
)
# Positive control: a fresh CONTEXT per call must NOT hoist, or the counter is measuring nothing and
# this section would pass with the hoist deleted.
rf.HOIST_STATS.update(calls=0, computes=0)
for _i in range(20):
    rf.cos_sin_bshd(hf, torch.bfloat16, PROD_R, seq=_ctx(hf))  # same freqs OBJECT, new forward
expect(
    "hoist control: a new context does not hoist",
    rf.HOIST_STATS["computes"] == 20,
    f"got {rf.HOIST_STATS} -- the compute counter has no teeth",
)
# THE ANTI-GLOBAL CONTROL. With no context there is nowhere to park a result, so every call must
# compute. If this ever reads 1, a module-level cache has come back.
rf.HOIST_STATS.update(calls=0, computes=0)
for _i in range(20):
    rf.cos_sin_bshd(hf, torch.bfloat16, PROD_R)
expect(
    "no context, no hoist: this module keeps NO state",
    rf.HOIST_STATS["computes"] == 20,
    f"got {rf.HOIST_STATS} -- something outside the context is remembering cos/sin",
)
expect(
    "nothing is attached to the freqs tensor",
    "_ix_rope_bshd_cos_sin" not in getattr(hf, "__dict__", {}),
    "the old tensor-attribute memo is back",
)
expect(
    "no module-level cache symbol survives",
    not [n for n in ("_HOIST_ENTRY", "_BSHD_CACHE_ATTR", "_cache_key") if hasattr(rf, n)],
    "rope_fused still carries a module-level cache",
)
# dtype and rotary_dim must not collide: a second dtype on the SAME context must recompute, or a
# fp16 call would silently reuse a bf16 cos table. mscale != 1.0 is never carried at all.
rf.HOIST_STATS.update(calls=0, computes=0)
hf = half_freqs(64, PROD_R, seed=33)
seq_k = _ctx(hf)
for dt in (torch.bfloat16, torch.bfloat16, torch.float16, torch.bfloat16):
    for ms in (1.0, 1.3):
        rf.cos_sin_bshd(hf, dt, PROD_R, ms, seq=seq_k)
expect(
    "carried pair covers (dtype, mscale)",
    rf.HOIST_STATS["computes"] >= 4,
    f"got {rf.HOIST_STATS} -- a stale pair would serve the wrong angles",
)
_c16, _ = rf.cos_sin_bshd(hf, torch.float16, PROD_R, seq=seq_k)
expect("a second dtype is not served the first's table", _c16.dtype == torch.float16, f"got {_c16.dtype}")
# mscale is not recoverable from a stored pair, so an mscale != 1.0 call neither reads nor writes the
# context: it must compute, and it must leave the mscale-1.0 pair the rest of the forward is using.
seq_m = _ctx(hf)
_c1, _s1 = rf.cos_sin_bshd(hf, torch.bfloat16, PROD_R, 1.0, seq=seq_m)
_cm, _sm = rf.cos_sin_bshd(hf, torch.bfloat16, PROD_R, 1.3, seq=seq_m)
expect("mscale != 1.0 does not overwrite the context", seq_m.rope_cos_sin[0] is _c1, "the pair was replaced")
expect("mscale != 1.0 is not served the mscale-1.0 pair", not bitwise_equal(_cm, _c1), "mscale was ignored")
# The doubling is stock's, not an approximation of it: cos_sin_bshd(half) must equal the two stock
# expressions on `cat((f, f), -1)`. Without this the memo could be internally consistent and wrong.
hf = half_freqs(128, PROD_R, seed=34)
_c, _s = rf.cos_sin_bshd(hf, torch.bfloat16, PROD_R)
_fq = torch.cat((hf, hf), dim=-1).view(128, 1, 1, PROD_R)
_cd, _sd = cos_sin_doubled(_fq, torch.bfloat16)
check("cos_sin_bshd == stock cos on cat((f,f))", _c, _cd)
check("cos_sin_bshd == stock sin on cat((f,f))", _s, _sd)

# =================================================================================================
print("\n[4] FFMA contraction -- NOT immune: enable_fp_fusion=False is load-bearing")


@triton.jit
def _ffma_probe(T, C, S_, O, n, D: tl.constexpr, R: tl.constexpr, BD: tl.constexpr):
    """`x*c + r*s` kept in fp32 -- a form contraction can change. Not the production chain."""
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    m = (row < n) & (d < R)
    half: tl.constexpr = R // 2
    x = tl.load(T + row * D + d, mask=m, other=0.0)
    part = tl.where(d < half, d + half, d - half)
    xp = tl.load(T + row * D + part, mask=m, other=0.0)
    r = tl.where(d < half, -xp, xp)
    c = tl.load(C + d, mask=m, other=0.0)
    s = tl.load(S_ + d, mask=m, other=0.0)
    tl.store(O + row * D + d, x * c + r * s, mask=m)


torch.manual_seed(4)
N = 4096
tf = torch.randn(N, PROD_D, dtype=torch.float32, device=DEV)
cf = torch.randn(PROD_R, dtype=torch.float32, device=DEV)
sf = torch.randn(PROD_R, dtype=torch.float32, device=DEV)
outs = {}
for fuse in (False, True):
    o = torch.zeros_like(tf)
    _ffma_probe[(N,)](tf, cf, sf, o, N, D=PROD_D, R=PROD_R, BD=256, num_warps=4, enable_fp_fusion=fuse)
    outs[fuse] = o
# Control: on an fp32 population contraction is observable, or the check below measures nothing.
expect_differs("FFMA control: fp32 operands, fusion on vs off", outs[False], outs[True])
tfr = tf[:, :PROD_R]
rot = torch.cat((-tfr[:, PROD_R // 2 :], tfr[:, : PROD_R // 2]), dim=-1)
eager_seq = tfr * cf + rot * sf
addcmul = torch.addcmul(rot * sf, tfr, cf)
expect_differs("FFMA control: eager mul+add vs addcmul", eager_seq, addcmul)
check("FFMA control: fused kernel == addcmul", outs[True][:, :PROD_R], addcmul)
# The production chain is NOT immune: LLVM contracts one product into the add and elides that
# product's explicit `.to(bf16)`, so `enable_fp_fusion=False` is load-bearing.
torch.manual_seed(44)
t = torch.randn(2048, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
fq = make_freqs(2048, PROD_R, seed=44)
cos_, sin_ = cos_sin_doubled(fq, t.dtype, 1.0)
S, B, H, D = t.shape
got = {}
for fuse in (False, True):
    o = torch.empty_like(t)
    rf._rope_kernel[(triton.cdiv(S * B * H, 8),)](
        t,
        cos_,
        sin_,
        o,
        S * B * H,
        B * H,
        H,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        D=D,
        R=PROD_R,
        BD=256,
        MB=8,
        num_warps=4,
        enable_fp_fusion=fuse,
    )
    got[fuse] = o
expect_differs("production chain: fp_fusion ON vs OFF", got[True], got[False])
check("production chain: fp_fusion OFF == eager", got[False], eager_stock(t, fq))
# Identify what it contracts, so a future Triton that changes this is caught: fuse=True keeps p2's
# bf16 round and folds x*cos into the add.
xr = t[..., :PROD_R].float()
rot_r = torch.cat((-xr[..., PROD_R // 2 :], xr[..., : PROD_R // 2]), dim=-1)
p2_ref = (rot_r * sin_.float()).to(torch.bfloat16)
contracted = torch.addcmul(p2_ref.float(), xr, cos_.float()).to(torch.bfloat16)
check("fp_fusion ON == bf16(fma(x, cos, bf16(rot*sin)))", got[True][..., :PROD_R], contracted)

# =================================================================================================
print("\n[5] FTZ -- driven subnormal, with a positive control that must flush")


@triton.jit
def _ftz_control(X, O, n, BLOCK: tl.constexpr):
    """`libdevice.div_rn(x, 1.0)` -- a mathematical identity that FTZ turns into a zeroing op."""
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    x = tl.load(X + p, mask=m, other=0.0)
    tl.store(O + p, libdevice.div_rn(x, 1.0), mask=m)


# bf16 subnormals live in [1e-41, 1.18e-38); scale a randn population into that window so the rope
# output is subnormal too (cos/sin are O(1), so the product stays in the window).
Sf = 1024
torch.manual_seed(5)
t_sub = (torch.randn(Sf, 1, 2, PROD_D, device=DEV) * 3e-39).to(torch.bfloat16)
fq = make_freqs(Sf, PROD_R, seed=5)
ref_sub = eager_stock(t_sub, fq)
got_sub = fused(t_sub, fq)
st = assert_no_ftz("rope on bf16-subnormal activations", ref_sub.float(), got_sub.float(), fail_list=_fails)
_checks += 1
# The control: the same population through a known-FTZ'd op must flush, or the line above proves
# nothing about the population.
flat = ref_sub.float().reshape(-1).contiguous()
oc = torch.empty_like(flat)
_ftz_control[(triton.cdiv(flat.numel(), 1024),)](flat, oc, flat.numel(), BLOCK=1024, enable_fp_fusion=False)
assert_no_ftz("FTZ control: libdevice.div_rn(x, 1.0)", flat, oc, fail_list=_fails, expect_flush=True)
_checks += 1
print(f"  (population carried {st['subnormal']} subnormal reference values)")

# =================================================================================================
print("\n[6] the tile is NOT the bitwise contract (no reduction) -- proven, not assumed")
torch.manual_seed(6)
t = torch.randn(4096, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
fq = make_freqs(4096, PROD_R, seed=6)
cos_, sin_ = cos_sin_doubled(fq, t.dtype, 1.0)
S, B, H, D = t.shape
ref_tile = None
for mb, nw in ((8, 4), (1, 1), (4, 8), (16, 2)):
    o = torch.empty_like(t)
    rf._rope_kernel[(triton.cdiv(S * B * H, mb),)](
        t,
        cos_,
        sin_,
        o,
        S * B * H,
        B * H,
        H,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        D=D,
        R=PROD_R,
        BD=256,
        MB=mb,
        num_warps=nw,
        enable_fp_fusion=False,
    )
    if ref_tile is None:
        ref_tile = o
        check("tile (8,4) == eager", o, eager_stock(t, fq))
    else:
        check(f"tile ({mb},{nw}) == tile (8,4)", o, ref_tile)

# =================================================================================================
print("\n[7] unrepresentative inputs -- outlier and heavy-tailed rows, not randn")
fq = make_freqs(2048, PROD_R, seed=7)
pops = {}
torch.manual_seed(7)
x = torch.randn(2048, 1, 2, PROD_D, device=DEV)
x[:, 0, 0, 0] += 1e4  # massive activation, as real residual streams carry
pops["outlier"] = x.to(torch.bfloat16)
pops["heavy_tail"] = (
    torch.randn(2048, 1, 2, PROD_D, device=DEV) * torch.exp(torch.randn(2048, 1, 2, 1, device=DEV) * 6)
).to(torch.bfloat16)
pops["huge"] = (torch.randn(2048, 1, 2, PROD_D, device=DEV) * 3e38).to(torch.bfloat16)  # inf/nan territory
pops["zeros"] = torch.zeros(2048, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
pops["signed_zero"] = (torch.zeros(2048, 1, 2, PROD_D, device=DEV) * -1.0).to(torch.bfloat16)
for nm, p in pops.items():
    r, g = eager_stock(p, fq), fused(p, fq)
    # Bit patterns, not values: NaN != NaN, and -0.0 == +0.0 would hide a negation bug.
    check(f"pop={nm}", g.view(torch.int16), r.view(torch.int16))


# Sign of zero, with a positive control: Triton's unary `-x` lowers to `0.0 - x`, which returns
# +0.0 where torch's `neg` gives -0.0. The unfixed form below must differ from torch.
@triton.jit
def _neg_probe(X, O, n, MODE: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.arange(0, BLOCK)
    m = p < n
    x = tl.load(X + p, mask=m, other=0.0)
    o = (x.to(tl.float32) * -1.0) if MODE else -x
    tl.store(O + p, o.to(X.dtype.element_ty), mask=m)


zsig = torch.tensor([0.0, -0.0, 1.0, -1.0, 3e-39, -3e-39], dtype=torch.bfloat16, device=DEV)
neg_ref = -zsig
for mode, nm in ((1, "x * -1.0 (what the kernel uses)"), (0, "-x (the unfixed form)")):
    o = torch.empty_like(zsig)
    _neg_probe[(1,)](zsig, o, zsig.numel(), MODE=mode, BLOCK=8, enable_fp_fusion=False)
    if mode:
        check(f"neg: {nm} == torch.neg", o.view(torch.int16), neg_ref.view(torch.int16))
    else:
        expect_differs(f"neg control: {nm} != torch.neg", o.view(torch.int16), neg_ref.view(torch.int16))

# =================================================================================================
print("\n[8] eligibility / fall-through -- every guard takes the EAGER path, bitwise")
# The subject is `_table_eligible` / the OpTable binding, not the deleted bridge installer: the
# fused kernel's only route into an engine is `engine_rope_apply`, so its guards are the ones whose
# fall-through has to be bit-exact. `q`/`k` arrive [T, heads, head_dim] here (the binding's layout),
# not the installer's bshd [S, B, H, D].
torch.manual_seed(8)
q8 = torch.randn(256, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
k8 = torch.randn(256, 1, PROD_D, dtype=torch.bfloat16, device=DEV)
hf8 = half_freqs(256, PROD_R, seed=8)
# The engine runs under `torch.inference_mode()`, so grad is off there. Reproduce that here, or the
# grad guard rejects everything and the checks below silently measure the fallback.
with torch.inference_mode():
    expect("neox bf16 [T,H,D] is eligible", rf._table_eligible(q8, hf8, "neox", PROD_R), "production shape rejected")
    gq, gk = _table_rope(q8, k8, hf8, style="neox", rotary_dim=PROD_R)
    eq, ek = _eager_rope(q8, k8, hf8, style="neox", rotary_dim=PROD_R)
    check("eligible -> fused path == eager (q)", gq, eq)
    check("eligible -> fused path == eager (k)", gk, ek)

    expect(
        "interleaved is NOT eligible",
        not rf._table_eligible(q8, hf8, "interleaved", PROD_R),
        "interleaved accepted -- the kernel's gather is rotate-half and would rotate the wrong lanes",
    )
    expect("fp32 t is NOT eligible", not rf._table_eligible(q8.float(), hf8, "neox", PROD_R), "fp32 accepted")
    expect(
        "wrong freqs width is NOT eligible",
        not rf._table_eligible(q8, half_freqs(256, 128, seed=8), "neox", PROD_R),
        "freqs whose width does not match rotary_dim accepted",
    )
    expect(
        "row-count mismatch is NOT eligible",
        not rf._table_eligible(q8, half_freqs(128, PROD_R, seed=8), "neox", PROD_R),
        "a freqs table shorter than t accepted -- it would rotate by the wrong positions",
    )
    # A non-unit last stride is the one layout the kernel cannot address, and rotating the wrong
    # lanes would not fault. Non-contiguous with unit last stride IS handled (section [1]).
    _q_str = torch.randn(256, 2, PROD_D, 2, dtype=torch.bfloat16, device=DEV)[..., 0]
    expect("non-unit last stride is NOT eligible", not rf._table_eligible(_q_str, hf8, "neox", PROD_R), "accepted")
    check(
        "non-unit last stride -> eager path (q)",
        _table_rope(_q_str, k8, hf8, style="neox", rotary_dim=PROD_R)[0],
        _eager_rope(_q_str, k8, hf8, style="neox", rotary_dim=PROD_R)[0],
    )
    _q_ok = torch.randn(256, 4, PROD_D, dtype=torch.bfloat16, device=DEV)[:, :2]
    expect("non-contiguous (unit last stride) IS eligible", rf._table_eligible(_q_ok, hf8, "neox", PROD_R), "rejected")

# grad: a raw Triton call has no grad_fn, so a grad-enabled call must never reach it or the
# backward is severed. Checked as a PREDICATE here and as a live `grad_fn` in section [10].
expect("grad enabled is NOT eligible", not rf._table_eligible(q8, hf8, "neox", PROD_R), "fused path open under grad")
qg8 = q8.clone().requires_grad_(True)
with torch.no_grad():
    expect(
        "requires_grad tensor is NOT eligible", not rf._table_eligible(qg8, hf8, "neox", PROD_R), "grad tensor accepted"
    )

# =================================================================================================
print("\n[9] 150 sequential decode steps + CUDA graph replay")
bad = 0
rf.HOIST_STATS.update(calls=0, computes=0)
# Through the OpTable binding, in the engine's own mode -- otherwise every step takes the eager
# fall-through and the loop passes while measuring nothing.
with torch.inference_mode():
    for step in range(150):
        torch.manual_seed(1000 + step)
        S = 320
        q9 = torch.randn(S, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
        k9 = torch.randn(S, 1, PROD_D, dtype=torch.bfloat16, device=DEV)
        hf9 = half_freqs(S, PROD_R, seed=step)  # new positions every step
        gq9, gk9 = _table_rope(q9, k9, hf9, style="neox", rotary_dim=PROD_R)
        eq9, ek9 = _eager_rope(q9, k9, hf9, style="neox", rotary_dim=PROD_R)
        # bit patterns again: -0.0 == +0.0 would let a negation bug back through
        if not (
            torch.equal(gq9.view(torch.int16), eq9.view(torch.int16))
            and torch.equal(gk9.view(torch.int16), ek9.view(torch.int16))
        ):
            bad += 1
expect("150-step decode loop bitwise", bad == 0, f"{bad}/150 steps differed")
expect(
    "150-step loop actually took the FUSED path",
    rf.HOIST_STATS["calls"] == 150,
    f"got {rf.HOIST_STATS} -- the loop measured the eager fall-through, not the kernel",
)

torch.manual_seed(9)
S = 320
t_static = torch.randn(S, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
fq_static = make_freqs(S, PROD_R, seed=99)
ref_graph = eager_stock(t_static, fq_static)
cos_, sin_ = cos_sin_doubled(fq_static, t_static.dtype, 1.0)
out_static = torch.empty_like(t_static)
g = torch.cuda.CUDAGraph()
torch.cuda.synchronize()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        out_static.copy_(rf.fused_rope_bshd(t_static, cos_, sin_))
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g):
    out_static.copy_(rf.fused_rope_bshd(t_static, cos_, sin_))
same = 0
for rep in range(20):
    g.replay()
    torch.cuda.synchronize()
    same += int(bitwise_equal(out_static, ref_graph))
expect("CUDA graph: 20/20 replays bitwise", same == 20, f"{same}/20 replays matched")

# determinism: the same input 20x must give the same bits. This kernel has no in-place update and
# never reads memory another program writes.
torch.manual_seed(10)
t = torch.randn(4096, 1, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
fq = make_freqs(4096, PROD_R, seed=10)
first = fused(t, fq)
expect("determinism 20/20", all(bitwise_equal(fused(t, fq), first) for _ in range(20)), "output varies run to run")

# =================================================================================================
print("\n[10] the OpTable entry point -- what the UNIFIED engine binds for rope.apply")
# `engine_rope_apply` on the engine's own OpTable is the ONLY route the fused kernel has into an
# engine (the bridge-era `install_engine_fused_rope` monkeypatch was deleted with the bridge model
# whose mark it fired on). So it is the binding that has to be bitwise-equal to the eager twin it
# replaces -- not just the kernel underneath it. Sections [8] and [9] exercise the same object;
# this one covers the shape matrix and the fall-throughs end to end.
with torch.inference_mode():  # the engine's own mode: no grad, and `_version` is unavailable
    for D, R in SHAPES:
        for T in (1, 3, 37, 129, 320, 4096):
            hf = half_freqs(T, R, seed=T + D)
            torch.manual_seed(T * 7 + D)
            q = torch.randn(T, 2, D, dtype=torch.bfloat16, device=DEV)
            k = torch.randn(T, 1, D, dtype=torch.bfloat16, device=DEV)
            gq, gk = _table_rope(q, k, hf, style="neox", rotary_dim=R)
            eq, ek = _eager_rope(q, k, hf, style="neox", rotary_dim=R)
            check(f"table rope.apply q D={D} R={R} T={T}", gq, eq)
            check(f"table rope.apply k D={D} R={R} T={T}", gk, ek)

    # The hoist across a whole forward: one freqs tensor, N layers x {q, k} calls, one compute.
    rf.HOIST_STATS.update(calls=0, computes=0)
    hf = half_freqs(320, PROD_R, seed=77)
    seq10 = _ctx(hf)  # ONE context for the forward, exactly as Attention.forward threads it
    for _layer in range(12):
        t_q = torch.randn(320, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
        t_k = torch.randn(320, 1, PROD_D, dtype=torch.bfloat16, device=DEV)
        _table_rope(t_q, t_k, hf, style="neox", rotary_dim=PROD_R, seq=seq10)
    # One lookup per `rope.apply` (q and k share the table), 12 layers, one compute for the forward.
    expect(
        "table hoist: 1 cos/sin compute per forward",
        rf.HOIST_STATS == {"calls": 12, "computes": 1},
        f"got {rf.HOIST_STATS} -- expected 12 calls, 1 compute",
    )
    print(f"  ok   {rf.hoist_report()}")

    # Every guard falls through to the EAGER binding, bitwise. `interleaved` is the one that matters:
    # the kernel's gather is rotate-half and would silently rotate the wrong lanes.
    hf = half_freqs(64, PROD_R, seed=5)
    q = torch.randn(64, 2, PROD_D, dtype=torch.bfloat16, device=DEV)
    k = torch.randn(64, 1, PROD_D, dtype=torch.bfloat16, device=DEV)
    gq, gk = _table_rope(q, k, hf, style="interleaved", rotary_dim=PROD_R)
    eq, ek = _eager_rope(q, k, hf, style="interleaved", rotary_dim=PROD_R)
    check("table rope.apply interleaved falls through (q)", gq, eq)
    check("table rope.apply interleaved falls through (k)", gk, ek)
    qf = q.float()
    kf = k.float()
    check(
        "table rope.apply fp32 falls through (q)",
        _table_rope(qf, kf, hf, style="neox", rotary_dim=PROD_R)[0],
        _eager_rope(qf, kf, hf, style="neox", rotary_dim=PROD_R)[0],
    )

# grad-enabled must NOT take the fused path (it records no autograd node)
qg = torch.randn(64, 2, PROD_D, dtype=torch.bfloat16, device=DEV, requires_grad=True)
kg = torch.randn(64, 1, PROD_D, dtype=torch.bfloat16, device=DEV, requires_grad=True)
hfg = half_freqs(64, PROD_R, seed=6)
out_q, _ = _table_rope(qg, kg, hfg, style="neox", rotary_dim=PROD_R)
expect(
    "table rope.apply keeps the backward under grad",
    out_q.grad_fn is not None,
    "fused path taken with grad enabled -- the backward is severed",
)

# =================================================================================================
print(f"\n{'=' * 72}")
if _fails:
    print(f"FAILED {len(_fails)} of {_checks} checks:")
    for f in _fails:
        print(f"  - {f}")
    sys.exit(1)
print(f"ALL {_checks} CHECKS PASS (torch.equal)")
