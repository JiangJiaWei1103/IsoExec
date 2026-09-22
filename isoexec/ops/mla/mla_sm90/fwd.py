"""Forward of the deterministic absorbed-MLA op on SM90 (derived from DeepSeek FlashMLA, MIT).

Numerical program (DESIGN.md, role-free): every query row at logical position ``p`` reduces KV segments of
``seg_tokens`` anchored at key 0, ``[k*SEG, min((k+1)*SEG, p+1))``, merged by the canonical balanced tree; a row
with one segment rounds its leaf directly. Nothing about the request (prompt length, chunk, batch, phase)
selects the program, so a token's output is bitwise the same in prefill, chunked prefill, decode and the trainer.
Execution (how a tree is cut into work items, which worker runs an item, in which order, the combine worker shape)
is free and exposed through ``exec_override`` for the relation tests.

Kernels (``csrc/fwd``): the plan kernel cuts every row block's tree into runs of segments aligned to tree nodes and
orders them; the leaf kernel is FlashMLA's SM90 dense worker walking a run's segments and folding them in place with
the tree's merges; the combine kernel merges the published nodes of the trees that were split.
All three are compiled with one flag profile, which is part of the op identity.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import torch

from isoexec.ops.build_cache import sm90_build_dir

__all__ = ["MlaSm90Plan", "mla_sm90_fwd", "mla_sm90_plan", "mla_sm90_fwd_selfcheck", "PROFILES", "SEG_TABLE",
           "EXEC_OVERRIDE_VARIANTS", "profile_digest", "seg_table_digest", "seg_tokens_for"]

_SRC = Path(__file__).resolve().parent / "csrc" / "fwd"
_SOURCES = ("bindings.cpp", "leaf_bf16.cu", "plan.cu", "combine.cu")
_BUILD_LOCK = Lock()

HEAD_DIM_K = 576
HEAD_DIM_V = 512
PAGE = 64
M_BLOCK = 64
PARTIAL_WIDTH = HEAD_DIM_V + 4  # O[512], L, M, 2 pad (16-byte aligned slots)
ITEM_OVERHEAD_BLOCKS = 5  # FlashMLA's fixed_overhead_num_blocks: an item's Q copy, setup and publish, in KV blocks
FOLD_OVERHEAD_BLOCKS = 1  # an in-place segment boundary (L reduction, fold, K reload), in KV blocks
GRANULARITY = {"auto": 0, "single": 2, "whole": 3, "pairs": 4, "mixed": 5}  # csrc/fwd/params.h Granularity
_PLAN_SMEM_INTS = 160 * 1024 // 4  # dynamic shared memory the plan kernel may use (of SM90's 232 KB)
_SNAKE_ITEMS_PER_WORKER = 2  # csrc/fwd/plan.cu: above this the schedule deals whole trees out snake-wise and splits none
_MAX_WORKER_WAVES = 4  # leaf workers are capped at this many waves of SMs (each carries a fold stack)

# Execution overrides the relation tests sweep (every one of them must leave the output bits unchanged): how trees are
# cut into work items, how many workers share them, in which order a worker walks its items, the schedule's cost model,
# and the combine worker shape. See mla_sm90_plan.
EXEC_OVERRIDE_VARIANTS = [
    {"granularity": "single"},
    {"granularity": "whole"},
    {"granularity": "pairs"},
    {"granularity": "mixed"},
    {"granularity": "single", "num_parts": 1000},
    {"granularity": "pairs", "reverse": True},
    {"granularity": "mixed", "num_parts": 3},
    {"num_parts": 1},
    {"num_parts": 2},
    {"num_parts": 7},
    {"num_parts": 64},
    {"num_parts": 1000},
    {"reverse": True},
    {"reverse": True, "num_parts": 3},
    {"item_overhead": 0, "fold_overhead": 0},
    {"item_overhead": 100000},
    {"publish_rows": True},
    {"combine_single_group": True},
    {"combine_config": 1},
    {"combine_config": 3},
]
_GRAN_TARGET = 1
_NO_TARGET = 2**31 - 1
MAX_TREE_LEAVES = 1024
EMPTY_LSE = float(torch.tensor(-1e30, dtype=torch.float32) / torch.tensor(1.4426950408889634, dtype=torch.float32))

# Deployment-fixed segment size, (h_q per rank, max context) -> SEG, chosen by min-max regret over the CUDA-graph
# benchmark grid (prefill, chunked prefill and decode together; bench_mla_fa3_vs_flashmla.py cases; fast profile)
# among 1024 / 2048 / 4096 (256 / 512 lost under the strict profile). Evidence:
# /mnt/local_storage/isoexec-mla-sm90/bench/final/seg_regret_fast.md. The 10240 class (RL DAPO deployment) is chosen by
# minimax slowdown over the RL regimes (bulk/tail decode, rollout prefill, packed trainer forward) against native:
# /mnt/local_storage/isoexec-mla-sm90/bench/rl/ (workload model: scratch-fwd/rl/workload.py).
SEG_TABLE = {
    (5, 8192): 2048, (5, 10240): 2560, (5, 32768): 2048, (5, 131072): 2048,
    (10, 8192): 2048, (10, 10240): 2560, (10, 32768): 2048, (10, 131072): 2048,
    (20, 8192): 2048, (20, 10240): 2560, (20, 32768): 2048, (20, 131072): 2048,
}


def seg_tokens_for(h_q: int, max_seqlen_k: int) -> int:
    """SEG for a deployment: the smallest max-context class that covers max_seqlen_k (beyond the table: largest)."""
    classes = sorted({c for (h, c) in SEG_TABLE if h == int(h_q)})
    if not classes:
        raise KeyError(f"no SEG table entry for h_q={h_q}")
    cls = next((c for c in classes if c >= int(max_seqlen_k)), classes[-1])
    return SEG_TABLE[(int(h_q), cls)]


def seg_table_digest() -> str:
    """Digest of the SEG table, compared at bind time."""
    return hashlib.sha256(repr(sorted(SEG_TABLE.items())).encode()).hexdigest()[:16]


_COMMON_CUDA_FLAGS = (
    "-O3",
    "-std=c++20",
    "-DNDEBUG",
    "-D_USE_MATH_DEFINES",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-lineinfo",
    "--ptxas-options=-v,--register-usage-level=10,--warn-on-spills",
)

# The scalar/tensor-core profile (DESIGN.md): one profile compiles every forward kernel of the op (leaf, plan,
# combine) and is part of the identity. "fast" is the default: FlashMLA's performance flags with FMA contraction
# disabled (FTZ on, reciprocal-approximation division, no --use_fast_math). "strict" (IEEE division, denormals kept)
# is a different identity, available only behind ISOEXEC_MLA_SM90_PROFILE=strict for measurements.
PROFILES = {
    "fast": ("--fmad=false", "--ftz=true", "--prec-div=false"),
    "strict": ("--fmad=false", "--ftz=false"),
}
DEFAULT_PROFILE = "fast"


def _profile_name(profile: str | None) -> str:
    name = profile or os.environ.get("ISOEXEC_MLA_SM90_PROFILE", DEFAULT_PROFILE)
    if name not in PROFILES:
        raise ValueError(f"unknown mla_sm90 profile {name!r}; expected one of {sorted(PROFILES)}")
    return name


def profile_digest(profile: str | None = None) -> str:
    """Digest of the forward identity inputs: flag profile and kernel sources."""
    name = _profile_name(profile)
    h = hashlib.sha256()
    h.update(" ".join(_COMMON_CUDA_FLAGS + PROFILES[name]).encode())
    for path in sorted(_SRC.iterdir()):
        if path.is_file():
            h.update(path.name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


@lru_cache(None)
def extension(profile: str | None = None):
    """Build (once) and load the forward extension for a flag profile."""
    name = _profile_name(profile)
    import torch.utils.cpp_extension as cpp

    cuda_home = os.environ.get("ISOEXEC_MLA_SM90_CUDA_HOME", "/mnt/local_storage/isoexec-moe-sm90/cuda13/nvidia/cu13")
    cutlass = Path(os.environ.get("ISOEXEC_MLA_SM90_CUTLASS", "/mnt/local_storage/flashmla-build/src/csrc/cutlass"))
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}-{name}-{profile_digest(name)}"
    build = sm90_build_dir("ISOEXEC_MLA_SM90_BUILD_DIR", "mla-sm90", tag, _SRC, append_tag_to_override=True)
    build.mkdir(parents=True, exist_ok=True)
    include = [str(_SRC), str(cutlass / "include"), str(cutlass / "tools" / "util" / "include"),
               str(Path(cuda_home) / "targets" / "x86_64-linux" / "include" / "cccl"),
               str(Path(cuda_home) / "include" / "cccl")]
    env = {"TORCH_CUDA_ARCH_LIST": "9.0a", "CUDA_HOME": cuda_home,
           "PATH": f"{cuda_home}/bin:{os.environ.get('PATH', '')}"}
    with _BUILD_LOCK, patch.dict(os.environ, env), patch.object(cpp, "CUDA_HOME", cuda_home):
        return cpp.load(
            name=f"isoexec_mla_sm90_fwd_{name}",
            sources=[str(_SRC / f) for f in _SOURCES],
            build_directory=str(build),
            extra_include_paths=[p for p in include if Path(p).is_dir()],
            extra_cflags=["-O3", "-std=c++20", "-DNDEBUG", "-D_USE_MATH_DEFINES"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=list(_COMMON_CUDA_FLAGS + PROFILES[name]) + ["--threads", "16"],
            verbose=os.environ.get("ISOEXEC_MLA_SM90_BUILD_VERBOSE") == "1",
        )


def _num_sms() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)


@dataclasses.dataclass
class MlaSm90Plan:
    """Per-step plan: one work-item list per leaf worker, plus the combine rows of the trees that were split.

    All buffers are fixed-capacity device tensors filled by the plan kernel, so a plan built inside a captured region
    replays under CUDA graphs. Host fields are capacities, never data-dependent values unless ``exact``.
    """

    items: torch.Tensor  # int32 [item_cap, 8]
    heads: torch.Tensor  # int32 [workers]: first item of each worker's list
    combine_rows: torch.Tensor  # int32 [combine_cap, 4]
    counts: torch.Tensor  # int32 [8]: items, slots, combine rows, overflow, max n, total cost, cost target
    scratch: torch.Tensor  # int32 [9*mb_cap + 3*workers]: the plan kernel's records, cost order and worker heap
    h_q: int
    seg_tokens: int
    num_seqs: int
    max_seqlen_q: int
    slot_cap: int
    max_n: int
    workers: int  # leaf workers launched
    exact: bool
    combine_config: int | None = None  # None: chosen from capacities
    debug_flags: int = 0  # execution-only debug switches (publish_rows, combine_single_group)
    may_empty: bool = False  # rows without keys may occur: outputs are pre-filled with the sentinel

    @property
    def item_cap(self) -> int:
        return self.items.shape[0]

    @property
    def combine_cap(self) -> int:
        return self.combine_rows.shape[0]

    def check(self) -> None:
        """Synchronize and assert that the capacities held (debug; not for captured regions)."""
        c = self.counts.tolist()
        if c[3]:
            raise RuntimeError(f"mla_sm90 plan overflow: counts={c}, item_cap={self.item_cap}, "
                               f"slot_cap={self.slot_cap}, combine_cap={self.combine_cap}")


def _exact_sizes(cu_seqlens_q, seqused_k, seg, h_q):
    """Worst-case (one item per segment) item, slot and combine-row counts from host copies of the lengths.

    The plan kernel's schedule only ever needs fewer: it splits a tree into runs while slots and combine rows are
    available, and a whole tree needs neither. A row block whose rows have different trees (it straddles a segment
    boundary) must be split, so its slots and combine rows are mandatory and never cut by the budget.
    Returns (row blocks, items, slots, combine rows, mandatory slots, mandatory combine rows, max n, may_empty).
    """
    import numpy as np

    # One device-to-host copy for both length arrays (numpy from here: the arrays are small and torch's per-op
    # overhead would dominate the plan)
    both = torch.cat((cu_seqlens_q.reshape(-1).to(torch.int64), seqused_k.reshape(-1).to(torch.int64))).cpu().numpy()
    b = int(seqused_k.shape[0])
    cu, s = both[:b + 1], both[b + 1:]
    q_len = cu[1:] - cu[:-1]
    rows = q_len * h_q
    may_empty = bool((np.minimum(np.maximum(q_len - s, 0), q_len) > 0).any())
    nmb = (rows + M_BLOCK - 1) // M_BLOCK
    total_mb = int(nmb.sum())
    if total_mb == 0:
        return 0, 0, 0, 0, 0, 0, 1, may_empty
    req = np.repeat(np.arange(b), nmb)
    mb = np.arange(total_mb) - (np.cumsum(nmb) - nmb)[req]
    fr = mb * M_BLOCK
    nrows = np.minimum(rows[req] - fr, M_BLOCK)
    base = s[req] - q_len[req]
    p0 = base + fr // h_q
    p1 = base + (fr + nrows - 1) // h_q
    live = p1 >= 0
    nmax = np.where(live, p1 // seg + 1, 0)
    split = live & (nmax > 1)
    items = int(nmax[live].sum())
    slots = int((nrows * nmax)[split].sum())
    lo = np.maximum(np.maximum((seg - base) * h_q, 0), fr)
    rows_split = np.maximum(fr + nrows - lo, 0)
    combine = int(rows_split[split].sum())
    mandatory = split & ~((p0 >= 0) & (p0 // seg == p1 // seg))
    max_n = int(nmax[live].max()) if bool(live.any()) else 1
    return (total_mb, items, slots, combine, int((nrows * nmax)[mandatory].sum()),
            int(rows_split[mandatory].sum()), max_n, may_empty)


def _slot_budget() -> int:
    """Largest partial buffer (bytes) a plan may use for published tree nodes; the schedule splits within it."""
    return int(os.environ.get("ISOEXEC_MLA_SM90_PARTIAL_BYTES", 1 << 30)) // (PARTIAL_WIDTH * 4)


def mla_sm90_plan(cu_seqlens_q, seqused_k, seg_tokens, h_q, max_seqlen_q, capacity=None,
                  exec_override=None) -> MlaSm90Plan:
    """Build the per-step plan.

    capacity: None -> exact sizes (synchronizes once to read the lengths). Otherwise fixed capacities for a captured
    region: an int ``max_seqlen_k`` bound, or a dict with ``max_seqlen_k`` and optionally ``num_tokens``, ``workers``,
    ``items``, ``slots``, ``combine_rows``, ``null_lanes`` (default True: rows without keys may occur, e.g. padded
    decode lanes; outputs are pre-filled with the sentinel).
    exec_override (debug; execution only, never bits): ``granularity`` ("auto" | "single" | "whole" | "pairs" |
    "mixed": how trees are cut into work items), ``num_parts`` (leaf workers), ``reverse`` (workers walk their items
    in the reverse order), ``item_overhead`` / ``fold_overhead`` (the schedule's cost model), ``combine_config``
    (0..3, see csrc/fwd/combine.cu), ``publish_rows`` (publish partials row by row), ``combine_single_group``
    (evaluate each tree as one streaming group).
    """
    seg = int(seg_tokens)
    if seg <= 0 or seg % 128:
        raise ValueError("seg_tokens must be a positive multiple of 128")
    h_q = int(h_q)
    max_seqlen_q = int(max_seqlen_q)
    ov = dict(exec_override or {})
    dev = cu_seqlens_q.device
    b = int(seqused_k.shape[0])
    gran_name = ov.pop("granularity", "auto")
    if gran_name not in GRANULARITY:
        raise ValueError(f"exec_override granularity must be one of {sorted(GRANULARITY)}, got {gran_name!r}")
    granularity = GRANULARITY[gran_name]
    reverse = bool(ov.pop("reverse", False))
    item_overhead = int(ov.pop("item_overhead", ITEM_OVERHEAD_BLOCKS))
    fold_overhead = int(ov.pop("fold_overhead", FOLD_OVERHEAD_BLOCKS))
    workers_override = ov.pop("num_parts", None)
    combine_config = ov.pop("combine_config", None)
    debug_flags = (1 if ov.pop("publish_rows", False) else 0) | ((4 << 16) if ov.pop("combine_single_group", False) else 0)
    if ov:
        raise ValueError(f"unknown exec_override keys {sorted(ov)}")
    workers = int(workers_override) if workers_override is not None else _num_sms()
    if workers <= 0:
        raise ValueError("num_parts must be positive")
    # Workers cost a fold stack (2^depth records of 64 rows each), and nothing is gained past a few waves
    workers = min(workers, _MAX_WORKER_WAVES * _num_sms())
    budget = _slot_budget()
    if capacity is None:
        mblocks, items, slots, combine, mand_slots, mand_comb, max_n, may_empty = _exact_sizes(
            cu_seqlens_q, seqused_k, seg, h_q)
        exact = True
        workers = workers if workers_override is not None else max(1, min(workers, items))
        if granularity == GRANULARITY["auto"] and mblocks >= _SNAKE_ITEMS_PER_WORKER * workers:
            # The plan kernel splits no tree when whole trees already saturate the workers (csrc/fwd/plan.cu)
            slots, combine = mand_slots, mand_comb
        else:
            slots = min(slots, max(budget, mand_slots))
            combine = min(combine, max(slots // 2, mand_comb))
    else:
        cap = {"max_seqlen_k": int(capacity)} if isinstance(capacity, int) else dict(capacity)
        max_k = int(cap["max_seqlen_k"])
        tokens = int(cap.get("num_tokens", b * max_seqlen_q))
        rows = tokens * h_q
        mblocks = min(b * math.ceil(max_seqlen_q * h_q / M_BLOCK), math.ceil(rows / M_BLOCK) + b)
        n_bound = max(1, math.ceil(max_k / seg))
        items = int(cap.get("items", mblocks * n_bound))
        # A decode step's row block is one token (no m_block padding); longer queries pad up to 64 rows per block
        slots = int(cap.get("slots", (rows + (M_BLOCK * b if max_seqlen_q > 1 else 0)) * n_bound if n_bound > 1 else 0))
        # Row blocks that straddle a segment boundary must be split, and only queries longer than one token can:
        # a decode step's slots are the schedule's choice and the budget may cut them.
        if max_seqlen_q == 1:
            slots = min(slots, budget)
        may_empty = bool(cap.get("null_lanes", True))  # rows with no keys (padded lanes) get the sentinel
        combine = int(cap.get("combine_rows", rows if n_bound > 1 else 0))
        max_n = n_bound
        exact = False
        workers = int(cap.get("workers", workers))

    if max_n > MAX_TREE_LEAVES and combine > 0:
        raise ValueError(f"{max_n} segments per row exceed the combine kernel's {MAX_TREE_LEAVES}; raise seg_tokens")

    plan = MlaSm90Plan(
        items=torch.zeros(max(items, 1), 8, dtype=torch.int32, device=dev),
        heads=torch.zeros(workers, dtype=torch.int32, device=dev),
        combine_rows=torch.zeros(combine, 4, dtype=torch.int32, device=dev),
        counts=torch.zeros(8, dtype=torch.int32, device=dev),
        scratch=torch.zeros(9 * max(mblocks, 1) + 3 * workers, dtype=torch.int32, device=dev),
        h_q=h_q, seg_tokens=seg, num_seqs=b, max_seqlen_q=max_seqlen_q, slot_cap=slots, max_n=max_n,
        workers=workers, exact=exact,
        combine_config=combine_config, debug_flags=debug_flags, may_empty=may_empty,
    )
    if b > 0:
        # Shared memory for the plan kernel: the staged lengths and (if they fit) the row-block records
        if 2 * b + 1 > _PLAN_SMEM_INTS:
            raise ValueError(f"{b} requests exceed the plan kernel's shared-memory staging ({_PLAN_SMEM_INTS} ints)")
        smem_ints = min(2 * b + 1 + 9 * max(mblocks, 1) + 3 * workers, _PLAN_SMEM_INTS)
        cost_cap = (max_n * seg + PAGE - 1) // PAGE + item_overhead + max_n * fold_overhead
        extension().plan(_i32(cu_seqlens_q), _i32(seqused_k), plan.items, plan.heads, plan.combine_rows, plan.counts,
                         plan.scratch, h_q, seg, workers, granularity, 0, item_overhead, fold_overhead, slots,
                         max(mblocks, 1), cost_cap, reverse, smem_ints)
    return plan


def _combine_config(entries: int, max_n: int) -> int:
    """Combine worker shape from host capacities (execution only; every shape evaluates the same tree).

    Measured on H100 (logs/combine_configs.txt): a few rows with deep trees want 4 grouped workers per row
    (config 1); many rows want one worker per 2 rows (config 2), or per 8 rows when trees are shallow (config 3).
    """
    if entries <= 16 and max_n >= 16:
        return 1
    if entries >= 1024 and max_n <= 64:
        return 3
    return 2


def _i32(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dtype == torch.int32 and t.is_contiguous()) else t.to(torch.int32).contiguous()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    if t.data_ptr() % 16 == 0 and t.is_contiguous():
        return t
    out = torch.empty(t.numel() + 16, dtype=t.dtype, device=t.device)
    off = (-out.data_ptr()) % 16 // t.element_size()
    view = out[off: off + t.numel()].view(t.shape)
    view.copy_(t)
    return view


def mla_sm90_fwd(q, kv_cache, block_table, cu_seqlens_q, seqused_k, softmax_scale, seg_tokens, max_seqlen_q,
                 plan=None, out=None, exec_override=None):
    """Deterministic absorbed-MLA forward.

    q: bf16 [T, h_q, 576] packed varlen (rows of request b are cu_seqlens_q[b]:cu_seqlens_q[b+1]).
    kv_cache: bf16 [num_blocks, 64, 1, 576]; block_table: int32 [B, max_blocks]; seqused_k: int32 [B] (includes the
    queries). out: optional preallocated ``(out bf16 [T, h_q, 512], lse float32 [T, h_q])``.
    Returns ``(out, lse)``. Rows without keys (seqused_k - q_len + i < 0) get out = 0 and a finite lse sentinel.
    """
    if q.dim() != 3 or q.shape[-1] != HEAD_DIM_K or q.dtype != torch.bfloat16:
        raise ValueError(f"q must be bf16 [T, h_q, {HEAD_DIM_K}], got {tuple(q.shape)} {q.dtype}")
    if kv_cache.dim() != 4 or tuple(kv_cache.shape[1:]) != (PAGE, 1, HEAD_DIM_K) or kv_cache.dtype != torch.bfloat16:
        raise ValueError(f"kv_cache must be bf16 [num_blocks, {PAGE}, 1, {HEAD_DIM_K}], got {tuple(kv_cache.shape)}")
    t, h_q = int(q.shape[0]), int(q.shape[1])
    seg = int(seg_tokens)
    if out is None:
        o = torch.empty(t, h_q, HEAD_DIM_V, dtype=torch.bfloat16, device=q.device)
        lse = torch.empty(t, h_q, dtype=torch.float32, device=q.device)
    else:
        o, lse = out
        if tuple(o.shape) != (t, h_q, HEAD_DIM_V) or o.dtype != torch.bfloat16 or not o.is_contiguous():
            raise ValueError("out[0] must be contiguous bf16 [T, h_q, 512]")
        if tuple(lse.shape) != (t, h_q) or lse.dtype != torch.float32 or not lse.is_contiguous():
            raise ValueError("out[1] must be contiguous float32 [T, h_q]")
    if t == 0 or int(seqused_k.shape[0]) == 0:
        return o, lse
    if exec_override is not None or plan is None:
        plan = mla_sm90_plan(cu_seqlens_q, seqused_k, seg, h_q, max_seqlen_q, exec_override=exec_override)
    if plan.h_q != h_q or plan.seg_tokens != seg or plan.num_seqs != int(seqused_k.shape[0]):
        raise ValueError(f"plan (h_q={plan.h_q}, seg={plan.seg_tokens}, B={plan.num_seqs}) does not match the call "
                         f"(h_q={h_q}, seg={seg}, B={int(seqused_k.shape[0])})")

    return _run(q, kv_cache, block_table, cu_seqlens_q, seqused_k, softmax_scale, seg, plan, o, lse)


def _run(q, kv_cache, block_table, cu_seqlens_q, seqused_k, softmax_scale, seg, plan, o, lse):
    h_q = int(q.shape[1])
    q = _aligned(q)
    if o.data_ptr() % 16:
        raise ValueError("out tensor must be 16-byte aligned")
    partials = torch.empty(max(plan.slot_cap, M_BLOCK), PARTIAL_WIDTH, dtype=torch.float32, device=q.device)
    # Pending tree nodes of the in-place folds: [workers, levels, 64 rows + 2 (per-thread L and M), record]. A run of
    # 2^d segments keeps at most d nodes pending, and any plan may run a whole tree as one item.
    stack = torch.empty(plan.workers, max(1, (plan.max_n - 1).bit_length()), M_BLOCK + 2,
                        PARTIAL_WIDTH, dtype=torch.float32, device=q.device)
    if plan.may_empty:
        # Rows without keys are published by no kernel: out = 0 and lse = the empty-state sentinel. Real rows are
        # overwritten by the kernels.
        o.zero_()
        lse.fill_(EMPTY_LSE)
    combine_entries = plan.combine_cap
    combine_config = plan.combine_config if plan.combine_config is not None else _combine_config(combine_entries, plan.max_n)
    extension().fwd(q, kv_cache, _i32(block_table), _i32(cu_seqlens_q), _i32(seqused_k),
                    plan.items, plan.heads, plan.counts, plan.combine_rows, o, lse, partials, _aligned(stack),
                    float(softmax_scale), h_q, seg, plan.workers, combine_entries, plan.max_n,
                    combine_config, plan.debug_flags, int(q.shape[0]) == plan.num_seqs * plan.max_seqlen_q)
    return o, lse


def mla_sm90_fwd_selfcheck(seg_tokens: int, h_q: int, lengths=None, seed: int = 0, device="cuda",
                           softmax_scale: float = 256 ** -0.5) -> dict:
    """Role-free logprob contract self-check (bitwise). For the same KV and logical position:
    decode row == full-prefill row == chunked-prefill row (several chunk splits, rows beyond SEG included) ==
    MTP-verify rows, and the full prefill is invariant to execution overrides and page permutation.
    Returns {check_name: bool}; raises AssertionError listing the failures.
    """
    seg = int(seg_tokens)
    lengths = list(lengths or (seg - 1, seg + 1, 3 * seg + 37))
    g = torch.Generator().manual_seed(seed)
    results = {}

    def call(q_rows, kv_rows, spans, perm_seed, ov=None):
        # spans: list of (start, end, used) over one logical sequence per request
        B = len(spans)
        blocks = [-(-u // PAGE) for (_, _, u) in spans]
        nb = sum(blocks) + 2
        cache = torch.full((nb, PAGE, HEAD_DIM_K), float("nan"), dtype=torch.bfloat16, device="cpu")
        pg = torch.Generator().manual_seed(perm_seed)
        perm = torch.randperm(nb, generator=pg)
        table = torch.zeros(B, max(blocks), dtype=torch.int32, device="cpu")
        cur = 0
        for i, (a, e, u) in enumerate(spans):
            ids = perm[cur:cur + blocks[i]]
            cur += blocks[i]
            table[i, : blocks[i]] = ids.to(torch.int32)
            flat = cache[ids].reshape(-1, HEAD_DIM_K)
            flat[:u] = kv_rows[:u]
            cache[ids] = flat.view(-1, PAGE, HEAD_DIM_K)
        q = torch.cat([q_rows[a:e] for (a, e, _) in spans]).to(device)
        cu = torch.tensor([0] + list(torch.tensor([e - a for (a, e, _) in spans]).cumsum(0)), dtype=torch.int32,
                          device=device)
        used = torch.tensor([u for (_, _, u) in spans], dtype=torch.int32, device=device)
        o, l = mla_sm90_fwd(q, cache.unsqueeze(2).to(device), table.to(device), cu, used, softmax_scale, seg,
                            max(e - a for (a, e, _) in spans), exec_override=ov)
        torch.cuda.synchronize()
        res, off = [], 0
        for (a, e, _) in spans:
            res.append((o[off:off + e - a].cpu(), l[off:off + e - a].cpu()))
            off += e - a
        return res

    def same(x, y):
        return torch.equal(x[0].view(torch.int16), y[0].view(torch.int16)) and torch.equal(x[1], y[1])

    for L in lengths:
        kv = (torch.randn(L, HEAD_DIM_K, generator=g) * 0.6).to(torch.bfloat16)
        qr = (torch.randn(L, h_q, HEAD_DIM_K, generator=g) * 0.6).to(torch.bfloat16)
        full = call(qr, kv, [(0, L, L)], 1)[0]
        for ov in ({"granularity": "single", "num_parts": 4096}, {"num_parts": 3, "reverse": True, "granularity": "pairs"},
                   {"granularity": "whole", "num_parts": 1}, {"granularity": "mixed"}):
            results[f"L={L} prefill exec_override {ov}"] = same(full, call(qr, kv, [(0, L, L)], 2, ov)[0])
        for bounds in ([0, seg - 1, seg + 1, L], [0, 1, L // 2, L], [0, L - 1, L]):
            bounds = sorted({min(max(b, 0), L) for b in bounds})
            parts = [call(qr, kv, [(a, e, e)], 3 + e)[0] for a, e in zip(bounds[:-1], bounds[1:]) if e > a]
            chunked = (torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))
            results[f"L={L} chunked {bounds} == prefill"] = same(full, chunked)
        for p in sorted({0, seg - 1, seg, L - 1} & set(range(L))):
            d = call(qr, kv, [(p, p + 1, p + 1)], 7 + p)[0]
            results[f"L={L} decode p={p} == prefill"] = same((full[0][p:p + 1], full[1][p:p + 1]), d)
        k = min(3, L)
        v = call(qr, kv, [(L - k, L, L)], 11)[0]
        results[f"L={L} verify {k} rows == prefill"] = same((full[0][L - k:], full[1][L - k:]), v)
    bad = [k for k, ok in results.items() if not ok]
    if bad:
        raise AssertionError(f"mla_sm90 forward self-check failed: {bad}")
    return results
