"""Deterministic all-reduce: the upper levels of the same combine tree."""

from __future__ import annotations

import logging
import os
from typing import NamedTuple
from weakref import ref

import torch
import torch.distributed as dist

from .codegen import (
    fused_p2p_allreduce_kernel,
    persistent_fused_p2p_allreduce_kernel,
    p2p_allreduce_kernel,
    tree_reduce_kernel,
)
from .fastlaunch import launch as fastlaunch
from .fastlaunch import launch_runtime as fastlaunch_runtime

logger = logging.getLogger(__name__)

# Use one-shot gathering for small payloads to avoid an extra collective.
ONESHOT_MAX_BYTES = int(os.environ.get("ISOEXEC_PIK_ONESHOT_MB", "2")) << 20

# Switch large P2P payloads to owned-slice reduction and peer writes.
P2P_ONESHOT_MAX_BYTES = int(os.environ.get("ISOEXEC_PIK_ONESHOT_MB", "2")) << 20


_SYM: dict = {}
_SYM_IN: dict = {}
_SYM_OUT: dict = {}
# Geometric growth bounds retained buffers while keeping captured pointers valid.
_CAPTURED_POOLS: list = []
_GROUP_METADATA: dict = {}


class _GroupMetadata(NamedTuple):
    world: int
    rank: int
    ranks: tuple[int, ...]
    reference: object


def _group_metadata(group):
    g = group if group is not None else getattr(getattr(dist, "group", None), "WORLD", None)
    key = id(g)
    found = _GROUP_METADATA.get(key)
    if found is not None and found[0]() is g:
        return found[1]
    if not isinstance(g, getattr(dist, "ProcessGroup", ())):
        return None
    metadata = (dist.get_world_size(g), dist.get_rank(g), tuple(dist.get_process_group_ranks(g)))

    def remove(reference):
        cached = _GROUP_METADATA.get(key)
        if cached is not None and cached[0] is reference:
            del _GROUP_METADATA[key]

    reference = ref(g, remove)
    found = _GroupMetadata(*metadata, reference)
    _GROUP_METADATA[key] = (reference, found)
    return found


def _world(group=None):
    info = _group_metadata(group)
    return info[0] if info is not None else dist.get_world_size(group)


def _rank(group=None):
    info = _group_metadata(group)
    return info[1] if info is not None else dist.get_rank(group)


def _get_sym_pool(registry, key, n, device, group, dtype, pool_type):
    """Keep captured symmetric pointers alive across later eager pool growth."""
    pool = registry.get(key)
    if pool is None or pool.cap < n:
        if _capturing():
            raise RuntimeError(
                f"symmetric_pool.cap: need {n} elements during CUDA capture; warm this shape eagerly first"
            )
        capacity = max(n, 2 * pool.cap if pool is not None else 0)
        previous = pool
        pool = pool_type(capacity, device, group, dtype)
        pool._captured = False
        registry[key] = pool
        if previous is not None and previous._captured:
            _CAPTURED_POOLS.append(previous)
    if not pool._captured and _capturing():
        pool._captured = True
    return pool


class _SymInPool(torch.nn.Module):
    """Double-buffer symmetric inputs; the leading barrier protects outstanding peer reads."""

    def __init__(self, n: int, device, group, dtype=torch.float32):
        super().__init__()
        from torch.distributed import _symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        cap = max(n, 1 << 20)
        self.cap = cap
        self.dtype = dtype
        self.inp = [symm_mem.empty(cap, dtype=dtype, device=device) for _ in range(2)]
        for index, tensor in enumerate(self.inp):
            self.register_buffer(f"input_{index}", tensor, persistent=False)
        self.h_in = [symm_mem.rendezvous(b, g) for b in self.inp]
        self.phase = 0

    def stage(self):
        return self.inp[self.phase], self.h_in[self.phase]

    def flip(self):
        self.phase ^= 1


class _SymOutPool(torch.nn.Module):
    """Store symmetric outputs separately from input buffers, keyed by root dtype."""

    def __init__(self, n: int, device, group, out_dtype=torch.float32):
        super().__init__()
        from torch.distributed import _symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        cap = max(n, 1 << 20)
        self.cap = cap
        self.out_dtype = out_dtype
        self.register_buffer("out", symm_mem.empty(cap, dtype=out_dtype, device=device), persistent=False)
        self.h_out = symm_mem.rendezvous(self.out, g)


class _SymPool(torch.nn.Module):
    """Self-contained pool: double-buffered staging plus an output buffer."""

    def __init__(self, n: int, device, group, dtype=torch.float32, out_dtype=None):
        super().__init__()
        from torch.distributed import _symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        cap = max(n, 1 << 20)
        self.cap = cap
        self.dtype = dtype
        self.out_dtype = out_dtype if out_dtype is not None else dtype
        self.inp = [symm_mem.empty(cap, dtype=dtype, device=device) for _ in range(2)]
        for index, tensor in enumerate(self.inp):
            self.register_buffer(f"input_{index}", tensor, persistent=False)
        self.h_in = [symm_mem.rendezvous(b, g) for b in self.inp]
        self.register_buffer("out", symm_mem.empty(cap, dtype=self.out_dtype, device=device), persistent=False)
        self.h_out = symm_mem.rendezvous(self.out, g)
        self.phase = 0

    def stage(self):
        return self.inp[self.phase], self.h_in[self.phase]

    def flip(self):
        self.phase ^= 1


class _PoolView:
    """A view pairing one staging pool with one output pool."""

    def __init__(self, inp: _SymInPool, outp: _SymOutPool):
        self._in = inp
        self._out = outp

    @property
    def cap(self):
        return min(self._in.cap, self._out.cap)

    @property
    def dtype(self):
        return self._in.dtype

    @property
    def out_dtype(self):
        return self._out.out_dtype

    @property
    def out(self):
        return self._out.out

    @property
    def h_out(self):
        return self._out.h_out

    @property
    def inp(self):
        return self._in.inp

    @property
    def phase(self):
        return self._in.phase

    def stage(self):
        return self._in.stage()

    def flip(self):
        self._in.flip()


def _sym_in_pool(n: int, device, group, dtype, *, world=None) -> _SymInPool:
    key = (device, _world(group) if world is None else world, dtype)
    return _get_sym_pool(_SYM_IN, key, n, device, group, dtype, _SymInPool)


def _sym_out_pool(n: int, device, group, out_dtype, *, world=None) -> _SymOutPool:
    key = (device, _world(group) if world is None else world, out_dtype)
    return _get_sym_pool(_SYM_OUT, key, n, device, group, out_dtype, _SymOutPool)


def _sym_pool(n: int, device, group, dtype=torch.float32, out_dtype=None) -> _PoolView:
    # Default the root dtype to the input dtype.
    if out_dtype is None:
        out_dtype = dtype
    world = _world(group)
    inp = _sym_in_pool(n, device, group, dtype, world=world)
    outp = _sym_out_pool(n, device, group, out_dtype, world=world)
    key = (device, world, dtype, out_dtype)
    view = _SYM.get(key)
    if view is None or view._in is not inp or view._out is not outp:
        view = _PoolView(inp, outp)
        _SYM[key] = view
    return view


def p2p_available(group=None) -> bool:
    try:
        from torch.distributed import _symmetric_memory  # noqa: F401

        return dist.is_initialized() and _world(group) > 1
    except Exception:  # noqa: BLE001
        return False


def sym_partial(shape, device, group=None, dtype=torch.float32, out_dtype=None) -> torch.Tensor:
    """A view of the requested shape into this rank's current symmetric staging buffer."""
    n = 1
    for s in shape:
        n *= s
    inp, _ = _sym_pool(n, device, group, dtype, out_dtype).stage()
    return inp[:n].view(*shape)


def _p2p_shot(n: int, elt: int, world: int) -> bool:
    """Select two-shot slice reduction or one-shot full reduction."""
    from .ar_branch import two_shot

    return two_shot(n, elt, world, P2P_ONESHOT_MAX_BYTES)


# Admit each vector layout only after bitwise validation for its kernel specialization.
_AR_VEC_ENV = "ISOEXEC_PIK_AR_VEC"


def _ar_vec() -> int:
    try:
        v = int(os.environ.get(_AR_VEC_ENV, "4").strip() or "1")
    except ValueError:
        return 1
    return v if v in (2, 4, 8) else 1


_VEC_ADMIT: dict = {}
_VEC_COUNTS = {"calls": 0, "admitted": 0, "rejected": 0, "errors": 0, "capture_skips": 0, "peer_vetoes": 0}
_VEC_FIRST_REJECT: dict = {}


def vec_counts() -> dict:
    """Per-process tally of the vec-layout admission."""
    return {
        **_VEC_COUNTS,
        "vec": _ar_vec(),
        "shapes": {str(k): v for k, v in _VEC_ADMIT.items()},
        "first_reject": dict(_VEC_FIRST_REJECT) or None,
    }


def _vec_reject(key, reason: str, detail: str = "") -> None:
    global _VEC_FIRST_REJECT
    _VEC_ADMIT[key] = 1
    _VEC_COUNTS["rejected"] += 1
    if _VEC_FIRST_REJECT:
        return
    _VEC_FIRST_REJECT = {"key": str(key), "reason": reason, "detail": detail}
    msg = (
        f"[ISOEXEC-PIK] WARNING: the vec element-to-thread layout was REFUSED at {key} -- "
        f"{reason}. {detail} The result is unaffected (this shape runs the vec=1 reference "
        "layout, which every frozen bit was proven against); only the ~2 us/site store-side "
        "saving is not taken here. Read pik.allreduce.vec_counts()."
    )
    print(msg, flush=True)
    logger.warning(msg)


def _vec_admit(key, partial: torch.Tensor, group, root_dtype, want: int) -> int:
    """Admit vectorization only after a group-wide bitwise comparison on live operands."""
    device = partial.device
    reason = detail = ""
    ref = _p2p_unfused(partial, group, None, root_dtype, _vec=1).clone()
    local_ok = True
    try:
        got = _p2p_unfused(partial, group, None, root_dtype, _vec=want).clone()
    except Exception as e:  # noqa: BLE001
        if _persistent_failfast(group):
            raise
        _VEC_COUNTS["errors"] += 1
        local_ok, reason, detail = False, "the vec kernel raised", repr(e)
    else:
        if not torch.equal(_bits(ref), _bits(got)):
            local_ok, reason = False, "BIT PATTERNS DIFFER"
            detail = f"{int((_bits(ref) != _bits(got)).sum().item())}/{ref.numel()} elements"
    agreed = _agree(local_ok, group, device)
    if not agreed:
        if local_ok:
            _VEC_COUNTS["peer_vetoes"] += 1
            reason = "a PEER rank refused it"
            detail = "this rank's own compare passed; the group runs vec=1 together"
        _vec_reject(key, reason, detail)
        return 1
    _VEC_ADMIT[key] = want
    _VEC_COUNTS["admitted"] += 1
    if _VEC_COUNTS["admitted"] == 1:
        msg = (
            f"[ISOEXEC-PIK] AR vec layout ADMITTED (first shape {key}, vec={want}): bit patterns "
            "equal the vec=1 reference on live operands, agreed across the group. "
            "Read pik.allreduce.vec_counts() for the per-shape verdicts."
        )
        print(msg, flush=True)
        logger.warning(msg)
    return want


def _vec_resolved(world, n, dt_in, dt_out, branch_push, partial, group, root_dtype) -> int:
    want = _ar_vec()
    if want == 1:
        return 1
    # base/n are runtime int scalars in the unchanged generated kernel. Triton
    # specializes them on ABI width, equality to 1 and divisibility by 16.
    # Keep count % 16 so every rank's base = rank * count has the same
    # specialization too; no rank-local condition may change admission order.
    count = n // world if branch_push else n
    if not 0 < n < 2**31:
        return 1
    metadata = _group_metadata(group)
    # Identity, deliberately not ranks: new communicators need their own vote.
    group_key = metadata.reference if metadata is not None else _group_key(group)
    key = (partial.device, group_key, world, str(dt_in), str(dt_out),
           "push" if branch_push else "local", want, count == 1, count % 16)
    verdict = _VEC_ADMIT.get(key)
    if verdict is not None:
        return verdict
    if _capturing():
        # A compare needs a host sync; the shape gets another chance when seen eagerly.
        _VEC_COUNTS["capture_skips"] += 1
        return 1
    return _vec_admit(key, partial, group, root_dtype, want)


def _p2p_unfused(partial: torch.Tensor, group, out: torch.Tensor | None, root_dtype=None, _vec=None,
                 _complete_oneshot=False):
    """One kernel: read every rank's partial over NVLink, apply the tree, and write back."""
    import triton

    world = _world(group)
    rank = _rank(group)
    n = partial.numel()
    shape = partial.shape
    dt_in = partial.dtype
    dt_out = root_dtype if root_dtype is not None else dt_in
    in_bf16 = dt_in == torch.bfloat16
    out_bf16 = dt_out == torch.bfloat16
    pool = _sym_pool(n, partial.device, group, dt_in, dt_out)
    inp, h_in = pool.stage()

    push = _p2p_shot(n, partial.element_size(), world)
    if _vec is None:
        _vec = _vec_resolved(world, n, dt_in, dt_out, push, partial, group, root_dtype)
        _VEC_COUNTS["calls"] += 1
        # Admission ran both paths and flipped the pool twice (net zero); re-resolve the staging view.
        inp, h_in = pool.stage()

    if partial.data_ptr() != inp.data_ptr():
        inp[:n].copy_(partial.view(-1))  # caller didn't stage; see sym_partial
    h_in.barrier()  # every rank's partial is now visible to every peer

    peers_in = [h_in.get_buffer(r, (n,), dt_in) for r in range(world)]

    if not push:
        # One-shot: each rank reads all peers and computes the whole tensor. Double-buffering makes the
        # trailing barrier unnecessary.
        dst = out.view(-1) if out is not None else torch.empty(n, device=partial.device, dtype=dt_out)
        k = p2p_allreduce_kernel(world, push=False, in_bf16=in_bf16, out_bf16=out_bf16, vec=_vec)
        fastlaunch(k, (triton.cdiv(n, 1024),), *peers_in, dst, 0, n,
                   _specialized_indices=(world + 1, world + 2), _strict_errors=_persistent_failfast(group),
                   BLOCK=1024, num_warps=4)
        if _complete_oneshot:
            # A one-call graph can replay the same Python-selected staging
            # phase. Finish every peer read before its next staging copy.
            h_in.barrier()
        pool.flip()
        return dst.view(*shape)

    # Two-shot: rank r owns slice r and pushes it into every peer's out. The trailing barrier is unavoidable
    # here, because the caller reads slices that peers wrote.
    assert n % world == 0, f"two-shot P2P needs numel {n} divisible by world {world}"
    chunk = n // world
    peers_out = [pool.h_out.get_buffer(r, (n,), dt_out) for r in range(world)]
    k = p2p_allreduce_kernel(world, push=True, in_bf16=in_bf16, out_bf16=out_bf16, vec=_vec)
    fastlaunch(k, (triton.cdiv(chunk, 1024),), *peers_in, *peers_out, rank * chunk, chunk,
               _specialized_indices=(2 * world, 2 * world + 1), _strict_errors=_persistent_failfast(group),
               BLOCK=1024, num_warps=4)
    pool.h_out.barrier()  # every slice has landed on every rank
    pool.flip()
    if out is not None:
        out.view(-1).copy_(pool.out[:n])
        return out.view(*shape)
    return pool.out[:n].view(*shape)  # no copy-out: hand back the symmetric buffer


# Fuse barriers with the fixed reduction tree only after numerical qualification.
_FUSED_ENV = "ISOEXEC_PIK_FUSED_BARRIER"


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


_FUSED_ON = _env_on(_FUSED_ENV)
_PERSISTENT_ENV = "ISOEXEC_PIK_FUSED_PERSISTENT"
_PERSISTENT_ON = _env_on(_PERSISTENT_ENV)
_PERSISTENT_GRID = 36
_PERSISTENT_GROUP: dict = {}
_FUSED_BLOCK = 2048
# One bound shared by every rank. The first compiled variant must separately
# prove that this entire grid can be resident on every participating device.
_FUSED_MAX_GRID = 256
_CUDA_OCCUPANCY = None

# Cache the group-agreed fused-kernel verdict for each shape and dtype combination.
_FUSED_ADMIT: dict = {}
_FUSED_COUNTS = {"calls": 0, "admitted": 0, "rejected": 0, "errors": 0, "capture_skips": 0, "peer_vetoes": 0,
                 "bounded_fallbacks": 0, "persistent_calls": 0, "persistent_admitted": 0}
_FUSED_FIRST_REJECT: dict = {}
# Per process group: has this group AGREED that the fused path may be attempted at all?
_FUSED_GROUP: dict = {}


def fused_enabled() -> bool:
    """Whether this process is allowed to try the fused single-launch collective."""
    return _FUSED_ON


def set_fused_enabled(on: bool) -> None:
    """Test/bench hook; flipping this does not bypass admission."""
    global _FUSED_ON
    _FUSED_ON = bool(on)


def set_fused_persistent_enabled(on: bool) -> None:
    """Test hook; group agreement and numerical/occupancy admission still apply."""
    global _PERSISTENT_ON
    _PERSISTENT_ON = bool(on)


def fused_counts() -> dict:
    """Per-process tally of the fused collective, plus the first rejection if any."""
    return {
        **_FUSED_COUNTS,
        "enabled": _FUSED_ON,
        "persistent_enabled": _PERSISTENT_ON,
        "shapes": {str(k): v for k, v in _FUSED_ADMIT.items()},
        "first_reject": dict(_FUSED_FIRST_REJECT) or None,
    }


def _group_key(group):
    info = _group_metadata(group)
    if info is not None:
        return info.reference
    try:
        return tuple(dist.get_process_group_ranks(group))
    except Exception:  # noqa: BLE001
        return id(group)


def _agree(local_ok: bool, group, device) -> bool:
    """Require every rank to agree before selecting a collective implementation."""
    if not dist.is_initialized() or _world(group) < 2:
        return local_ok
    t = torch.tensor([1 if local_ok else 0], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _fused_group_on(group, device) -> bool:
    """Has this group agreed the fused path may be attempted?"""
    key = _group_key(group)
    got = _FUSED_GROUP.get(key)
    if got is not None:
        return got
    if _capturing():
        _FUSED_COUNTS["capture_skips"] += 1
        return False
    got = _agree(_FUSED_ON, group, device)
    _FUSED_GROUP[key] = got
    if got != _FUSED_ON:
        msg = (
            f"[ISOEXEC-PIK] the FUSED single-launch all-reduce is DISABLED for process group "
            f"{key}: this rank has {_FUSED_ENV}={'on' if _FUSED_ON else 'off'} but at least one "
            "peer disagrees, and running the two launch structures side by side would deadlock. "
            "Set the flag identically on every rank of a TP group."
        )
        print(msg, flush=True)
        logger.warning(msg)
    elif got:
        msg = (
            f"[ISOEXEC-PIK] FUSED single-launch tree all-reduce ENABLED and agreed by all "
            f"{_world(group) if dist.is_initialized() else 1} ranks of group {key}. "
            "Each shape still has to prove itself bitwise against the reference path before it "
            "is used. Read pik.allreduce.fused_counts()."
        )
        print(msg, flush=True)
        logger.info(msg)
    return got


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001
        return False


def _persistent_group_on(group, device) -> bool:
    """Settle the optional launch protocol once; all ranks retain one sequence."""
    key = _group_key(group)
    if key in _PERSISTENT_GROUP:
        return _PERSISTENT_GROUP[key]
    if _capturing():
        return False
    agreed = _agree(_PERSISTENT_ON, group, device)
    _PERSISTENT_GROUP[key] = agreed
    return agreed


def _persistent_failfast(group) -> bool:
    """No rank-local fallback when peers may already be in the new handshake.

    Cached group decisions take precedence over local requests. If negotiation
    itself failed, a pending opt-in is treated conservatively as active. This
    helper performs no collective and must stay usable in exception paths.
    """
    if not _PERSISTENT_ON and not _PERSISTENT_GROUP:
        return False
    key = _group_key(group)
    return (_FUSED_GROUP.get(key, _FUSED_ON)
            and _PERSISTENT_GROUP.get(key, _PERSISTENT_ON))


def _bits(t: torch.Tensor) -> torch.Tensor:
    """A tensor's bit pattern as an integer tensor."""
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float16:
        return t.view(torch.int16)
    return t


def flag_slot(region: int, world: int, rank: int, nb: int) -> int:
    """Where rank ``rank`` publishes its arrival in ANY rank's flag array, for ``region``."""
    return (region * world + rank) * nb


def flag_wait_base(region: int, world: int, nb: int) -> int:
    """Start of ``region`` in a rank's OWN flag array; the spin adds ``lane*nb + block``."""
    return region * world * nb


class _FlagPool:
    """Symmetric int32 flag matrix plus local epoch counters for the in-kernel barrier."""

    def __init__(self, nb: int, device, group):
        from torch.distributed import _symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        world = _world(g)
        rank = _rank(g)
        self.nb = nb
        self.world = world
        self.rank = rank
        self.flags = symm_mem.empty(2 * world * nb, dtype=torch.int32, device=device)
        self.flags.zero_()
        self.h = symm_mem.rendezvous(self.flags, g)
        self.peers = [self.h.get_buffer(r, (2 * world * nb,), torch.int32) for r in range(world)]
        # The same address with a distinct Tensor object keeps launch memo
        # rebinding unambiguous when peer[rank] is also a kernel argument.
        self.mine = self.peers[rank].view(-1)
        self.epoch = torch.zeros(2 * nb, dtype=torch.int32, device=device)
        # rendezvous is collective, so ranks agree on when; this barrier makes them agree that the zeroing
        # landed before the first publish. Once per allocation, never in the hot path.
        self.h.barrier()

    # Slot a peer writes this rank's arrival into, and where this rank looks for theirs.
    def my_slot(self, region: int) -> int:
        return flag_slot(region, self.world, self.rank, self.nb)

    def wait_base(self, region: int) -> int:
        return flag_wait_base(region, self.world, self.nb)


_FLAGS: dict = {}
_FLAG_KEEP: list = []
_PERSISTENT_FLAGS: dict = {}


class _PersistentFlagPool(_FlagPool):
    """Block-major flags keep a CTA's peer words contiguous, with one writer per word."""

    def my_slot(self, region: int) -> int:
        return region * self.world * self.nb + self.rank


def _persistent_flag_pool(device, group):
    key = (device, _group_key(group), _world(group))
    pool = _PERSISTENT_FLAGS.get(key)
    if pool is None:
        if _capturing():
            raise RuntimeError("persistent fused flags require eager warmup before graph capture")
        pool = _PersistentFlagPool(_PERSISTENT_GRID, device, group)
        _PERSISTENT_FLAGS[key] = pool
    return pool


def _fused_grid(count: int, *, persistent=False) -> int:
    grid = (count + _FUSED_BLOCK - 1) // _FUSED_BLOCK
    return min(grid, _PERSISTENT_GRID) if persistent else grid


def _flag_pool(nb: int, device, group) -> _FlagPool:
    key = (device, _group_key(group), _world(group) if dist.is_initialized() else 1)
    pool = _FLAGS.get(key)
    if pool is None or pool.nb < nb:
        if _capturing():
            # Allocating and rendezvous-ing inside a capture is illegal, and a half-built symmetric
            # allocation hangs rather than erroring, so refuse visibly instead.
            raise RuntimeError(
                f"pik fused collective: the flag pool must grow to {nb} blocks, but this is "
                "inside a CUDA graph capture. Run every shape once EAGERLY before capturing "
                "(a warmup pass), so the pools are sized before the graph is recorded."
            )
        want = max(nb, 2 * pool.nb if pool is not None else 0, 1024)
        if pool is not None:
            _FLAG_KEEP.append(pool)  # a launched kernel may still hold the old pointers
        pool = _FlagPool(want, device, group)
        _FLAGS[key] = pool
    return pool


def _p2p_fused(partial: torch.Tensor, group, out: torch.Tensor | None, root_dtype=None, *, persistent=False):
    """Fuse synchronization into the peer reduction kernel."""
    import triton

    world = _world(group)
    rank = _rank(group)
    n = partial.numel()
    shape = partial.shape
    dt_in = partial.dtype
    dt_out = root_dtype if root_dtype is not None else dt_in
    in_bf16 = dt_in == torch.bfloat16
    out_bf16 = dt_out == torch.bfloat16
    pool = _sym_pool(n, partial.device, group, dt_in, dt_out)
    inp, h_in = pool.stage()

    if partial.data_ptr() != inp.data_ptr():
        inp[:n].copy_(partial.view(-1))  # caller didn't stage; see sym_partial
    # The kernel barrier runs after the staging copy; no separate input barrier is needed.

    peers_in = [h_in.get_buffer(r, (n,), dt_in) for r in range(world)]
    push = _p2p_shot(n, partial.element_size(), world)

    if not push:
        grid = triton.cdiv(n, _FUSED_BLOCK)
        base, count = 0, n
        dst = out.view(-1) if out is not None else torch.empty(n, device=partial.device, dtype=dt_out)
        outs = [dst]
    else:
        assert n % world == 0, f"two-shot P2P needs numel {n} divisible by world {world}"
        chunk = n // world
        grid = triton.cdiv(chunk, _FUSED_BLOCK)
        base, count = rank * chunk, chunk
        outs = [pool.h_out.get_buffer(r, (n,), dt_out) for r in range(world)]

    grid = _fused_grid(count, persistent=persistent)
    fp = (_persistent_flag_pool(partial.device, group) if persistent else
          _flag_pool(grid, partial.device, group))
    vec = _fused_vec(push, count)
    factory = persistent_fused_p2p_allreduce_kernel if persistent else fused_p2p_allreduce_kernel
    k = factory(world, push, in_bf16, out_bf16, vec)
    fastlaunch_runtime(k, (grid,),
        *peers_in,
        *outs,
        *fp.peers,
        fp.mine,
        fp.epoch,
        fp.my_slot(0),
        fp.my_slot(1),
        fp.wait_base(1),
        fp.nb,
        base,
        count,
        BLOCK=_FUSED_BLOCK,
        WORLD=world,
        num_warps=4,
        _strict_errors=persistent,
    )
    pool.flip()
    if not push:
        return dst.view(*shape)
    if out is not None:
        out.view(-1).copy_(pool.out[:n])
        return out.view(*shape)
    return pool.out[:n].view(*shape)


def _fused_resident_grid(partial: torch.Tensor, world: int, root_dtype, push: bool, *, persistent=False) -> int:
    """Query CUDA occupancy for the actual compiled kernel, without executing it."""
    import ctypes

    global _CUDA_OCCUPANCY
    if _CUDA_OCCUPANCY is None:
        driver = ctypes.CDLL("libcuda.so.1")
        query = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
        query.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        query.restype = ctypes.c_int
        _CUDA_OCCUPANCY = query
    dtype = root_dtype if root_dtype is not None else partial.dtype
    with torch.cuda.device(partial.device):
        inp = torch.empty(1, device=partial.device, dtype=partial.dtype)
        out = torch.empty(1, device=partial.device, dtype=dtype)
        flags = torch.empty(1, device=partial.device, dtype=torch.int32)
        count = partial.numel() // world if push else partial.numel()
        vec = _fused_vec(push, count)
        factory = persistent_fused_p2p_allreduce_kernel if persistent else fused_p2p_allreduce_kernel
        kernel = factory(world, push, partial.dtype == torch.bfloat16, dtype == torch.bfloat16, vec)
        metadata = ([0, world * _PERSISTENT_GRID, world * _PERSISTENT_GRID, _PERSISTENT_GRID]
                    if persistent else [0, 1024, world * 1024, 1024])
        args = ([inp] * world + [out] * (world if push else 1) + [flags] * world
                + [flags, flags, *metadata, 0, 16])
        compiled = kernel.warmup(*args, grid=(1,), BLOCK=_FUSED_BLOCK, WORLD=world, num_warps=4)
        compiled._init_handles()
        blocks = ctypes.c_int()
        status = _CUDA_OCCUPANCY(ctypes.byref(blocks), ctypes.c_void_p(compiled.function),
                                  128, compiled.metadata.shared)
        if status:
            raise RuntimeError(f"CUDA occupancy query failed with status {status}")
        return blocks.value * torch.cuda.get_device_properties(partial.device).multi_processor_count


def _fused_plan(n: int, element_size: int, world: int):
    """Rank-invariant bound before admission, with no collective or host/device sync."""
    if world < 2 or world & (world - 1) or n <= 0 or n >= 2**31:
        return None
    push = _p2p_shot(n, element_size, world)
    if push and n % world:
        return None
    count = n // world if push else n
    if count > _FUSED_BLOCK * _FUSED_MAX_GRID:
        return None
    return push, count


def _fused_vec(push: bool, count: int) -> int:
    # Aligned counts prove both n and base (zero or rank*count) are multiples
    # of four, including the final mask's boundary. Unaligned tails keep vec1.
    return 4 if count % 16 == 0 else 1


def _fused_key(partial, group, root_dtype, plan, *, persistent=False):
    push, count = plan
    dtype = root_dtype if root_dtype is not None else partial.dtype
    key = (_group_key(group), partial.device, _world(group), partial.dtype, dtype,
           push, _FUSED_BLOCK, _fused_vec(push, count), count == 1, count % 16)
    return (*key, "persistent", _PERSISTENT_GRID) if persistent else key


def _fused_other_grid(partial, world, plan, *, persistent=False):
    """A live-word probe with the same integer/tail class but another CTA count."""
    push, count = plan
    if count == 1:
        return None
    grid = _fused_grid(count, persistent=persistent)
    for other in (grid + 1, grid - 1):
        limit = _PERSISTENT_GRID if persistent else _FUSED_MAX_GRID
        if not 1 <= other <= limit:
            continue
        size = (other - 1) * _FUSED_BLOCK + (count % 16 or 16)
        n = size * world if push else size
        other_plan = _fused_plan(n, partial.element_size(), world)
        if other_plan is not None and other_plan[0] == push and size > 1:
            source = partial.reshape(-1)
            return source.repeat((n + source.numel() - 1) // source.numel())[:n].contiguous()
    return None


def _fused_reference(partial, group, out, root_dtype):
    # Only fused-enabled groups use this wrapper. Its one-shot fallback must
    # also finish reads, since graph capture fixes Python's staging phase.
    if partial.is_cuda:
        return _p2p_unfused(partial, group, out, root_dtype, _complete_oneshot=True)
    return _p2p_unfused(partial, group, out, root_dtype)


def _fused_reject(key, reason: str, detail: str = "") -> None:
    """Refuse the fused path for this shape, once and loudly."""
    global _FUSED_FIRST_REJECT
    _FUSED_ADMIT[key] = False
    _FUSED_COUNTS["rejected"] += 1
    if _FUSED_FIRST_REJECT:
        return
    _FUSED_FIRST_REJECT = {"key": str(key), "reason": reason, "detail": detail}
    msg = (
        f"[ISOEXEC-PIK] WARNING: the FUSED single-launch tree all-reduce was REFUSED at "
        f"{key} -- {reason}. {detail} The result is unaffected (this shape falls back to "
        "the reference barrier+kernel path, which is what every frozen bit was proven "
        "against), but the launch-count saving is not being taken here. Read "
        "pik.allreduce.fused_counts()."
    )
    print(msg, flush=True)
    logger.warning(msg)


def _fused_admit(key, partial: torch.Tensor, group, root_dtype, *, persistent=False) -> bool:
    """Qualify one compiled variant and tail class across distinct CTA grids."""
    device = partial.device
    world = _world(group)
    plan = _fused_plan(partial.numel(), partial.element_size(), world)
    if plan is None:
        return False
    if partial.is_cuda:
        try:
            resident = (_fused_resident_grid(partial, world, root_dtype, plan[0], persistent=True)
                        if persistent else _fused_resident_grid(partial, world, root_dtype, plan[0]))
            limit = _PERSISTENT_GRID if persistent else _FUSED_MAX_GRID
            local_ok, detail = resident >= limit, f"resident={resident}, bound={limit}"
        except Exception as exc:  # noqa: BLE001
            if persistent:
                raise
            local_ok, detail = False, repr(exc)
        # This vote is per compiled variant, never per new serving token count.
        if not _agree(local_ok, group, device):
            _fused_reject(key, "compiled kernel cannot prove the resident grid bound", detail)
            return False
    probes = [partial]
    if partial.is_cuda:
        other = _fused_other_grid(partial, world, plan, persistent=persistent)
        if other is not None:
            probes.append(other)
    reason = detail = ""
    local_ok = True
    for probe in probes:
        ref = _fused_reference(probe, group, None, root_dtype).clone()
        try:
            got = (_p2p_fused(probe, group, None, root_dtype, persistent=True)
                   if persistent else _p2p_fused(probe, group, None, root_dtype)).clone()
        except Exception as exc:  # noqa: BLE001
            if persistent:
                raise
            _FUSED_COUNTS["errors"] += 1
            local_ok, reason, detail = False, "the fused kernel raised", repr(exc)
        else:
            if ref.shape != got.shape or ref.dtype != got.dtype:
                local_ok, reason = False, "shape/dtype mismatch"
                detail = f"ref={ref.shape}/{ref.dtype} got={got.shape}/{got.dtype}"
            elif not torch.equal(_bits(ref), _bits(got)):
                local_ok, reason = False, "BIT PATTERNS DIFFER"
                detail = f"{int((_bits(ref) != _bits(got)).sum().item())}/{ref.numel()} elements"
        # Do not stop early after a local mismatch: peers still run the same
        # probe sequence before the final group-wide agreement.
    agreed = _agree(local_ok, group, device)
    if not agreed:
        if local_ok:
            _FUSED_COUNTS["peer_vetoes"] += 1
            reason = "a PEER rank refused it"
            detail = "this rank's own compare passed; the group runs the reference path together"
        _fused_reject(key, reason, detail)
        return False
    _FUSED_ADMIT[key] = True
    _FUSED_COUNTS["admitted"] += 1
    if persistent:
        _FUSED_COUNTS["persistent_admitted"] += 1
    if _FUSED_COUNTS["admitted"] == 1:
        msg = (
            f"[ISOEXEC-PIK] FUSED barrier+reduce ADMITTED (first variant {key}): bounded grids now run "
            f"as ONE launch with peer-read completion. Raw bits were compared against the reference "
            f"on live words and another grid of the same tail class, then agreed across the group. "
            f"BLOCK={_FUSED_BLOCK}, max_grid={_PERSISTENT_GRID if persistent else _FUSED_MAX_GRID}; "
            f"persistent={persistent}; read pik.allreduce.fused_counts()."
        )
        print(msg, flush=True)
        logger.warning(msg)
    return True


def _tree_all_reduce_p2p(partial: torch.Tensor, group, out: torch.Tensor | None, root_dtype=None):
    """Use one qualified kernel for bounded grids; new token counts do not re-admit."""
    world = _world(group)
    if not _fused_group_on(group, partial.device):
        return _p2p_unfused(partial, group, out, root_dtype)
    persistent = _persistent_group_on(group, partial.device)
    if world < 2 or world & (world - 1):
        key = (_group_key(group), world, "unsupported_world")
        if key not in _FUSED_ADMIT:
            _fused_reject(key, "world size is not a power of two", f"world={world}")
        return _fused_reference(partial, group, out, root_dtype)
    plan = _fused_plan(partial.numel(), partial.element_size(), world)
    if plan is None:
        _FUSED_COUNTS["bounded_fallbacks"] += 1
        return _fused_reference(partial, group, out, root_dtype)
    key = _fused_key(partial, group, root_dtype, plan, persistent=persistent)
    verdict = _FUSED_ADMIT.get(key)
    if verdict is None:
        if _capturing():
            _FUSED_COUNTS["capture_skips"] += 1
            return _fused_reference(partial, group, out, root_dtype)
        verdict = (_fused_admit(key, partial, group, root_dtype, persistent=True)
                   if persistent else _fused_admit(key, partial, group, root_dtype))
    if not verdict:
        return _fused_reference(partial, group, out, root_dtype)
    _FUSED_COUNTS["calls"] += 1
    if persistent:
        _FUSED_COUNTS["persistent_calls"] += 1
    return (_p2p_fused(partial, group, out, root_dtype, persistent=True)
            if persistent else _p2p_fused(partial, group, out, root_dtype))


# Qualify the fused FP32-to-BF16 root cast against the separate cast.
_ROOT_CAST_ENV = "ISOEXEC_PIK_FUSED_ROOT_CAST"
# Default on: with the staging/output pools split by dtype the copy-in this used to reintroduce is gone.
# Admission is unchanged, and a refusal simply leaves the round where it was.
_ROOT_CAST_ON = _env_on(_ROOT_CAST_ENV, "1")
_ROOT_CAST_ADMIT: dict = {}
_ROOT_CAST_COUNTS = {"absorbed": 0, "admitted": 0, "rejected": 0, "capture_skips": 0}


def set_root_cast_enabled(on: bool) -> None:
    """Test/bench hook for the root-round absorption. Admission still applies per shape."""
    global _ROOT_CAST_ON
    _ROOT_CAST_ON = bool(on)


def root_cast_counts() -> dict:
    return {**_ROOT_CAST_COUNTS, "enabled": _ROOT_CAST_ON, "shapes": {str(k): v for k, v in _ROOT_CAST_ADMIT.items()}}


def _root_cast_key(partial, group, world):
    """Reuse only the same P2P integer specialization and communicator."""
    if not partial.is_cuda:
        return (world, partial.numel(), str(partial.dtype))
    n = partial.numel()
    if not 0 < n < 2**31 or not p2p_available(group):
        return None
    push = _p2p_shot(n, partial.element_size(), world)
    count = n // world if push else n
    metadata = _group_metadata(group)
    identity = metadata.reference if metadata is not None else _group_key(group)
    # Every element executes the same fixed FP32 tree followed by one BF16
    # store. Size changes only base/count and the grid, never that arithmetic.
    return (partial.device, identity, world, str(partial.dtype), push,
            _ar_vec(), _FUSED_ON, count == 1, count % 16)


def tree_all_reduce_rounded(
    partial: torch.Tensor,
    group=None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fuse the output cast only for shapes with proven bitwise equivalence."""
    want_narrow = partial.dtype == torch.float32 and out_dtype == torch.bfloat16
    world = _world(group) if dist.is_initialized() else 1
    if not (_ROOT_CAST_ON and want_narrow and world > 1):
        return tree_all_reduce(partial, group=group).to(out_dtype)

    key = _root_cast_key(partial, group, world)
    if key is None:
        return tree_all_reduce(partial, group=group).to(out_dtype)
    verdict = _ROOT_CAST_ADMIT.get(key)
    if verdict is None:
        if _capturing():
            _ROOT_CAST_COUNTS["capture_skips"] += 1
            return tree_all_reduce(partial, group=group).to(out_dtype)
        verdict = _root_cast_admit(key, partial, group)
    if not verdict:
        return tree_all_reduce(partial, group=group).to(out_dtype)
    _ROOT_CAST_COUNTS["absorbed"] += 1
    # reduce(...).to(BF16) owns its result. Returning the reusable symmetric
    # output would let a later projection overwrite residuals or saved tensors.
    out = torch.empty_like(partial, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    return tree_all_reduce(partial, group=group, out=out, root_dtype=torch.bfloat16)


def _root_cast_admit(key, partial: torch.Tensor, group) -> bool:
    """Verify the fused cast against the separate cast on live operands."""
    ref = tree_all_reduce(partial, group=group).to(torch.bfloat16).clone()
    try:
        got = tree_all_reduce(partial, group=group, root_dtype=torch.bfloat16).clone()
    except Exception as e:  # noqa: BLE001
        if _persistent_failfast(group):
            raise
        local_ok, why = False, f"the narrowing-root path raised: {e!r}"
    else:
        local_ok = torch.equal(_bits(ref), _bits(got))
        why = (
            ""
            if local_ok
            else (
                f"{int((_bits(ref) != _bits(got)).sum().item())}/{ref.numel()} elements differ -- "
                "the in-kernel round is NOT the same rounding as torch's"
            )
        )
    agreed = _agree(local_ok, group, partial.device)
    if not agreed:
        _ROOT_CAST_ADMIT[key] = False
        _ROOT_CAST_COUNTS["rejected"] += 1
        msg = (
            f"[ISOEXEC-PIK] WARNING: absorbing the ROOT's fp32->bf16 round into the reduce "
            f"kernel was REFUSED at {key} -- "
            f"{why or 'a PEER rank refused it'}. The result is unaffected (the round happens "
            "in its own kernel, as it always has) but the launch is not being saved here. "
            "Read pik.allreduce.root_cast_counts()."
        )
        print(msg, flush=True)
        logger.warning(msg)
        return False
    _ROOT_CAST_ADMIT[key] = True
    _ROOT_CAST_COUNTS["admitted"] += 1
    return True


def _tree_reduce(stacked: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Combine rank-ordered bf16 leaves or fp32 nodes into an fp32 root."""
    import triton

    c = stacked.shape[0]
    n = out.numel()
    # Through the memoized launcher; with ISOEXEC_PIK_FASTLAUNCH off this is the plain bracket call.
    fastlaunch(
        tree_reduce_kernel(c, in_bf16=stacked.dtype == torch.bfloat16),
        (triton.cdiv(n, 1024),), stacked, out, n, stacked.stride(0), BLOCK=1024, num_warps=4
    )
    return out


# Report the transport actually used, including P2P fallbacks.
_TRANSPORT_COUNTS = {"p2p_calls": 0, "nccl_calls": 0, "p2p_fallbacks": 0}
_FIRST_FALLBACK: dict = {}
_TRANSPORT_HOOKS: list = []
_LAST_STATE: str = "none"


def transport_state() -> str:
    """Which transport this process's tree all-reduce has actually been running on."""
    c = _TRANSPORT_COUNTS
    if c["p2p_fallbacks"]:
        return "p2p_fallback"
    if c["p2p_calls"] and c["nccl_calls"]:
        return "p2p_and_nccl"
    if c["p2p_calls"]:
        return "p2p"
    if c["nccl_calls"]:
        return "nccl"
    return "none"


def transport_counts() -> dict:
    """Per-process call counts plus the first fallback's exception, if any."""
    return {**_TRANSPORT_COUNTS, "state": transport_state(), "first_fallback": dict(_FIRST_FALLBACK) or None}


def register_transport_hook(fn) -> None:
    """Notify registered hooks when the active collective transport changes."""
    _TRANSPORT_HOOKS.append(fn)
    if _LAST_STATE != "none":
        impl = _tree_all_reduce_p2p if _LAST_STATE == "p2p" else _tree_reduce
        try:
            fn(_LAST_STATE, impl)  # catch-up, this hook only
        except Exception as e:  # noqa: BLE001
            logger.warning("[pik] transport hook %r failed: %r", fn, e)


def _fire_transport_hooks(state: str, impl_fn) -> None:
    for fn in list(_TRANSPORT_HOOKS):
        try:
            fn(state, impl_fn)
        except Exception as e:  # noqa: BLE001
            logger.warning("[pik] transport hook %r failed: %r", fn, e)


def _note_transport(kind: str, impl_fn) -> None:
    global _LAST_STATE
    _TRANSPORT_COUNTS[f"{kind}_calls"] += 1
    state = transport_state()
    if state != _LAST_STATE:
        _LAST_STATE = state
        _fire_transport_hooks(state, impl_fn)


def _note_p2p_fallback(
    exc: BaseException, partial: torch.Tensor, world: int, *, operation: str = "all-reduce"
) -> None:
    """Count the fallback and report it once per process, naming the exception."""
    global _FIRST_FALLBACK
    _TRANSPORT_COUNTS["p2p_fallbacks"] += 1
    if _FIRST_FALLBACK:
        return
    _FIRST_FALLBACK = {
        "exception": repr(exc),
        "shape": tuple(partial.shape),
        "dtype": str(partial.dtype),
        "world": world,
    }
    msg = (
        f"[ISOEXEC-PIK] WARNING: pik symmetric-memory P2P {operation} FAILED and fell back to the "
        f"NCCL transport -- {exc!r} (first seen at shape={tuple(partial.shape)} "
        f"dtype={partial.dtype} world={world}). The RESULT is unaffected (both transports "
        "preserve the contracted values), but this collective pays NCCL latency. Read "
        "pik.allreduce.transport_counts() for the running tally."
    )
    print(msg, flush=True)
    logger.warning(msg)


def tree_all_reduce(
    partial: torch.Tensor,
    group=None,
    out: torch.Tensor | None = None,
    backend: str | None = None,
    root_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Combine per-rank subtree partials into the full tree, on every rank."""
    # Keep internal FP32 tree nodes on an FP32 wire.
    assert partial.dtype in (
        torch.float32,
        torch.bfloat16,
    ), f"partial must be fp32 (internal node) or bf16 (leaf, m=1), got {partial.dtype}"
    # Validate input and root dtypes before selecting the reduction path.
    assert root_dtype in (None, partial.dtype, torch.float32, torch.bfloat16), (
        f"root_dtype={root_dtype} with partial dtype {partial.dtype}: the root may be the "
        "partial's dtype, fp32 (widened bf16 leaf wire), or bf16 (narrowed root round)"
    )
    world = _world(group) if dist.is_initialized() else 1
    if world == 1:
        # No reduce: the root is the partial itself. The bf16 -> fp32 upcast is exact.
        return partial.to(root_dtype) if root_dtype is not None else partial

    partial = partial.contiguous()

    backend = backend or ("p2p" if p2p_available(group) else "nccl")
    if backend == "p2p":
        try:
            # Do not pre-allocate `out`: the two-shot P2P path can hand back its symmetric output buffer
            # directly, and forcing a destination reintroduces a copy-out.
            res = _tree_all_reduce_p2p(partial, group, out, root_dtype)
        except Exception as e:  # noqa: BLE001
            if _persistent_failfast(group):
                raise
            # Report it once, naming `e`: a silent fallback is what makes the transport unobservable.
            _note_p2p_fallback(e, partial, world)
        else:
            _note_transport("p2p", _tree_all_reduce_p2p)
            return res

    _note_transport("nccl", _tree_reduce)
    return _tree_all_reduce_nccl(partial, group, out, root_dtype)


def _tree_all_reduce_nccl(partial: torch.Tensor, group, out: torch.Tensor | None, root_dtype) -> torch.Tensor:
    """The NCCL transport: all_gather / all_to_all move bytes, ``_tree_reduce`` does the arithmetic."""
    world = _world(group)

    # Evaluate the tree in FP32 and round only at the requested root.
    want_bf16_root = (root_dtype or partial.dtype) == torch.bfloat16
    if partial.dtype == torch.bfloat16:
        partial = partial.to(torch.float32)
    if out is None or out.dtype != torch.float32:
        out = torch.empty_like(partial)

    if partial.numel() * 4 <= ONESHOT_MAX_BYTES:
        # One-shot: every rank gathers every partial and evaluates the whole tree.
        buf = torch.empty((world, *partial.shape), device=partial.device, dtype=torch.float32)
        dist.all_gather_into_tensor(buf, partial, group=group)
        res = _tree_reduce(buf, out)
        return res.to(torch.bfloat16) if want_bf16_root else res

    # Two-shot: all-to-all the slices, tree-reduce the slice this rank owns, all-gather back. Same bytes on
    # the wire as a ring all-reduce, but the arithmetic is ours.
    n = partial.numel()
    assert n % world == 0, (
        f"two-shot needs numel {n} divisible by world {world}; pad M or N, or lower ONESHOT_MAX_BYTES"
    )
    chunk = n // world
    flat = partial.view(-1)

    recv = torch.empty((world, chunk), device=partial.device, dtype=torch.float32)
    dist.all_to_all_single(recv.view(-1), flat, group=group)  # recv[r] = rank r's slice `me`

    mine = torch.empty(chunk, device=partial.device, dtype=torch.float32)
    _tree_reduce(recv, mine)

    dist.all_gather_into_tensor(out.view(-1), mine, group=group)
    return out.to(torch.bfloat16) if want_bf16_root else out


def _tree_reduce_scatter_p2p(partial: torch.Tensor, group) -> torch.Tensor:
    """Reduce this rank's slice with the scalar tree and an FP32 root; keep the final cast separate."""
    import triton

    world, rank = _world(group), _rank(group)
    n = partial.numel()
    chunk = n // world
    pool = _sym_in_pool(n, partial.device, group, partial.dtype)
    inp, handle = pool.stage()
    if partial.data_ptr() != inp.data_ptr():
        inp[:n].copy_(partial.view(-1))
    handle.barrier()
    peers = [
        handle.get_buffer(r, (n,), partial.dtype).narrow(0, rank * chunk, chunk)
        for r in range(world)
    ]
    out = torch.empty(chunk, device=partial.device, dtype=torch.float32)
    kernel = p2p_allreduce_kernel(
        world, push=False, in_bf16=partial.dtype == torch.bfloat16, out_bf16=False, vec=1
    )
    kernel[(triton.cdiv(chunk, 1024),)](*peers, out, 0, chunk, BLOCK=1024, num_warps=4)
    pool.flip()
    return out


def tree_reduce_scatter(
    partial: torch.Tensor,
    group=None,
    root_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return this rank's equal row slice of the fixed-tree reduction, using P2P when available."""
    assert partial.dtype in (
        torch.float32,
        torch.bfloat16,
    ), f"partial must be fp32 (internal node) or bf16 (leaf, m=1), got {partial.dtype}"
    assert root_dtype in (None, partial.dtype, torch.float32), (
        f"root_dtype={root_dtype} with partial dtype {partial.dtype}: the only decoupled "
        "combination is bf16 partial (leaf wire) + fp32 root"
    )
    world = _world(group) if dist.is_initialized() else 1
    if world == 1:
        # No reduce and no scatter: the whole tensor is this rank's slice. The bf16 -> fp32 upcast is exact.
        return partial.to(root_dtype) if root_dtype is not None else partial

    # Require equal first-dimension slices so flat splitting preserves token ownership.
    assert partial.shape[0] % world == 0, (
        f"tree_reduce_scatter: first dim {partial.shape[0]} not divisible by world {world} "
        f"(shape {tuple(partial.shape)}). Megatron sequence parallelism requires the sequence "
        "dim to divide the TP size; pad the sequence (or run SP off for this shape)."
    )

    partial = partial.contiguous()
    out_shape = (partial.shape[0] // world, *partial.shape[1:])
    if partial.is_cuda and partial.numel() and p2p_available(group):
        try:
            mine = _tree_reduce_scatter_p2p(partial, group)
        except Exception as exc:  # noqa: BLE001 -- same visible fallback as all-reduce
            _note_p2p_fallback(exc, partial, world, operation="reduce-scatter")
        else:
            _note_transport("p2p", _tree_reduce_scatter_p2p)
            res = mine.view(out_shape)
            return res.to(torch.bfloat16) if (root_dtype or partial.dtype) == torch.bfloat16 else res

    # Send BF16 leaves unchanged and widen inside the tree; internal nodes stay FP32.

    n = partial.numel()
    chunk = n // world  # first-dim divisibility above implies numel divisibility
    flat = partial.view(-1)

    # Exchange owned slices, reduce each with the fixed tree, and omit the final gather.
    recv = torch.empty((world, chunk), device=partial.device, dtype=partial.dtype)
    dist.all_to_all_single(recv.view(-1), flat, group=group)  # recv[r] = rank r's slice `me`

    mine = torch.empty(chunk, device=partial.device, dtype=torch.float32)
    _tree_reduce(recv, mine)

    _note_transport("nccl", _tree_reduce)
    res = mine.view(out_shape)
    return res.to(torch.bfloat16) if (root_dtype or partial.dtype) == torch.bfloat16 else res
