"""SM90 fp32 log-softmax: engine full rows and trainer sampled-token logprobs (TP-sharded vocab).

Arithmetic version 1 (the numerical recipe; all execution plans and both runtimes evaluate exactly this
for one logical row, so a row's bits never depend on batchmates, row count, chunking, or TP degree):

* The full vocabulary ``V`` (``V % 64 == 0``) is cut into ``G = 8`` contiguous leaves of ``L = V / 8``
  columns. A TP rank at degree ``tp | 8`` owns ``8 / tp`` whole leaves; the engine's full row owns all 8.
* A leaf is cut into strips of 8 columns; strip ``q`` belongs to lane ``q % 256``. Each lane runs the
  fp32 online normalizer over its strips ascending, columns ascending::

      v > m           : s = s * expf(m - v) + 1;  m = v
      v != -inf else  : s = s + expf(v - m)

  (``add.rn``/``mul.rn``/``sub.rn``, CUDA libdevice ``expf``, no FMA, no FTZ; ``m = -inf, s = +0``
  initially.) ``M_g = max_l m_l`` (exact); ``S_g`` = ascending fp32 chain over the 256 lanes of
  ``s_l * expf(m_l - M_g)``, a lane with ``m_l = -inf, s_l = +0`` contributing ``+0``.
* Row merge (double): ``M = max_g M_g``; ``w_g = S_g * exp(M_g - M)`` (``+0`` for an empty leaf, NaN for
  a leaf of NaNs); balanced tree ``((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))``; ``logS = log(w)`` (NaN if
  ``M = -inf``); ``L32 = RN32(logS)``.
* Output: ``logprob = (v - M) - L32`` in fp32 for every column (full row) and for the sampled column
  (trainer), so the engine's full row gathered at the target equals the trainer's sampled logprob.
* Temperature (optional): ``v = __fdiv_rn(x, t)`` (bitwise ATen true divide by an fp32 tensor) for an fp32 scalar ``t``.

TP: ranks compute their local leaf states, ``all_gather`` them (bytes only) and merge the full ``G``
leaves; the sampled raw logit is gathered on its owner and summed with ``-0.0`` fills (exact). There is
no max all-reduce and no cross-rank float reduction.

Backward: ``dlogits = g * (onehot - exp(x - lse))`` with ``lse = M + logS`` (double) saved from the
forward; one read and one write per column, no intermediate. It owes no bitwise contract.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from ._extension import extension

RECIPE_VERSION = 1
LEAVES = 8
STRIP = 8
LANES = 256
_FLOATS = (torch.float32, torch.bfloat16)


def _check(x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("logprobs_sm90 requires CUDA tensors")
    if x.dtype not in _FLOATS:
        raise ValueError(f"logprobs_sm90: logits dtype {x.dtype} is not fp32/bf16")


def _rows(x: torch.Tensor) -> torch.Tensor:
    """[rows, V] with stride(1) == 1 on a 16-byte aligned base (copies only if necessary)."""
    x = x.reshape(-1, x.shape[-1])
    if (x.shape[0] > 1 and x.stride(1) != 1) or x.data_ptr() % 16 or (x.shape[0] > 1 and (x.stride(0) * x.element_size()) % 16):
        x = x.clone(memory_format=torch.contiguous_format)
    return x


def _temperature(t, device) -> torch.Tensor | None:
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        if t.numel() != 1:
            raise ValueError("logprobs_sm90: temperature must be a scalar")
        return t.reshape(1).to(device=device, dtype=torch.float32)
    return torch.tensor([float(t)], device=device, dtype=torch.float32)


def supports(vocab: int, world: int = 1) -> bool:
    return vocab % (LEAVES * STRIP) == 0 and world >= 1 and LEAVES % world == 0


def full_logprobs(logits: torch.Tensor, *, temperature=None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Engine: full-row fp32 logprobs of ``logits [..., V]`` (world 1). No autograd."""
    x = logits
    # Fast path (the engine's steady state): aligned 2-D fp32/bf16 rows, tensor or no temperature.
    if (
        out is None
        and x.ndim == 2
        and x.is_cuda
        and (x.dtype is torch.float32 or x.dtype is torch.bfloat16)
        and (x.shape[0] <= 1 or x.stride(1) == 1)
        and x.data_ptr() % 16 == 0
        and x.shape[1] % (LEAVES * STRIP) == 0
        and (temperature is None or (isinstance(temperature, torch.Tensor) and temperature.dtype is torch.float32
                                     and temperature.is_cuda and temperature.numel() == 1))
    ):
        return extension().full_rows(x, temperature)
    _check(logits)
    shape = logits.shape
    V = shape[-1]
    if not supports(V):
        raise ValueError(f"logprobs_sm90: vocab {V} is not a multiple of {LEAVES * STRIP}")
    y = extension().full_rows(_rows(logits), _temperature(temperature, logits.device)).reshape(shape)
    if out is None:
        return y
    out.copy_(y)
    return out


def leaf_states(logits: torch.Tensor, leaves_local: int = LEAVES, *, temperature=None):
    """``(M_g, S_g)`` fp32 ``[rows, leaves_local]`` for a row block holding ``leaves_local`` whole leaves."""
    _check(logits)
    x = _rows(logits)
    rows = x.shape[0]
    m = torch.empty(rows, leaves_local, device=x.device, dtype=torch.float32)
    s = torch.empty_like(m)
    extension().leaf_states(x, leaves_local, m, s, _temperature(temperature, x.device))
    return m, s


@torch.no_grad()
def full_logprobs_sharded(logits: torch.Tensor, *, group) -> torch.Tensor:
    """Full logprob columns owned by this TP rank, using the sampled path's global leaf merge.

    Only leaf states are gathered. The output stays vocabulary-sharded, and the CUDA merge and
    subtraction are the same expressions used by the production full and sampled kernels.
    """
    _check(logits)
    world = 1 if group is None else dist.get_world_size(group=group)
    vocab = logits.shape[-1] * world
    if not supports(vocab, world):
        raise ValueError(f"logprobs_sm90: vocab {vocab} / world {world} unsupported")
    if world == 1:
        return full_logprobs(logits)
    x = _rows(logits)
    if x.shape[0] == 0:
        return torch.empty(logits.shape, device=x.device, dtype=torch.float32)
    m, s = leaf_states(x, LEAVES // world)
    parts_m = [torch.empty_like(m) for _ in range(world)]
    parts_s = [torch.empty_like(s) for _ in range(world)]
    dist.all_gather(parts_m, m, group=group)
    dist.all_gather(parts_s, s, group=group)
    rM = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    rL = torch.empty_like(rM)
    ext = extension()
    ext.merge_rows(
        torch.cat(parts_m, dim=1), torch.cat(parts_s, dim=1), rM, rL,
        None, None, None, None, None, vocab, None,
    )
    # Two eager fp32 subtracts reproduce the CUDA __fsub_rn chain. The full-row writer
    # requires eight local leaves, which a TP shard need not contain.
    out = (x.float() - rM.unsqueeze(1)) - rL.unsqueeze(1)
    return out.reshape(logits.shape)


class _SampledFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target, vocab_start, world, group):
        x = _rows(logits)
        t = target.reshape(-1).to(torch.int64).contiguous()
        rows, V_local = x.shape
        vocab = V_local * world
        leaves_local = LEAVES // world
        dev = x.device
        m = torch.empty(rows, leaves_local, device=dev, dtype=torch.float32)
        s = torch.empty_like(m)
        ext = extension()
        if rows:
            ext.leaf_states(x, leaves_local, m, s, None)
        valid = (t >= 0) & (t < vocab)
        in_shard = valid & (t >= vocab_start) & (t < vocab_start + V_local)
        local_t = torch.where(in_shard, t - vocab_start, torch.full_like(t, -1))
        if world > 1:
            parts_m = [torch.empty_like(m) for _ in range(world)]
            parts_s = [torch.empty_like(s) for _ in range(world)]
            dist.all_gather(parts_m, m, group=group)
            dist.all_gather(parts_s, s, group=group)
            mg = torch.cat(parts_m, dim=1)
            sg = torch.cat(parts_s, dim=1)
            raw = torch.gather(x, 1, local_t.clamp(min=0).unsqueeze(1)).squeeze(1).float()
            raw = torch.where(in_shard, raw, torch.full_like(raw, -0.0))
            dist.all_reduce(raw, op=dist.ReduceOp.SUM, group=group)
        else:
            mg, sg, raw = m, s, None
        rM = torch.empty(rows, device=dev, dtype=torch.float32)
        rL = torch.empty_like(rM)
        lse = torch.empty(rows, device=dev, dtype=torch.float64)
        out = torch.empty_like(rM)
        if rows:
            if world > 1:
                ext.merge_rows(mg, sg, rM, rL, lse, out, None, t, raw, vocab, None)
            else:
                ext.merge_rows(mg, sg, rM, rL, lse, out, x, t, None, vocab, None)
        ctx.save_for_backward(x, lse, local_t, valid)
        ctx.shape = logits.shape
        ctx.dtype = logits.dtype
        ctx.leaves_local = leaves_local
        return out.reshape(target.shape)

    @staticmethod
    def backward(ctx, grad_out):
        x, lse, local_t, valid = ctx.saved_tensors
        g = grad_out.reshape(-1).to(torch.float32)
        g = torch.where(valid, g, torch.zeros_like(g)).contiguous()
        dx = torch.empty(x.shape, device=x.device, dtype=ctx.dtype)
        if x.shape[0]:
            extension().grad_rows(dx, x, lse, g, local_t, ctx.leaves_local)
        return dx.reshape(ctx.shape), None, None, None, None


def sampled_logprobs(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    vocab_start_index: int = 0,
    group=None,
) -> torch.Tensor:
    """Trainer: logprob of ``target`` under ``logits [..., V_local]`` (this rank's contiguous vocab shard).

    Differentiable (fast VJP). Invalid targets (outside ``[0, V)``) yield 0 and no gradient.
    """
    _check(logits)
    world = 1 if group is None else dist.get_world_size(group=group)
    V_local = logits.shape[-1]
    if not supports(V_local * world, world):
        raise ValueError(f"logprobs_sm90: vocab {V_local * world} / world {world} unsupported")
    if target.shape != logits.shape[:-1]:
        raise ValueError("logprobs_sm90: target must match logits[..., :-1]")
    return _SampledFn.apply(logits, target, int(vocab_start_index), world, group)
