"""The trainer backward's FLA building blocks: the one place this family touches FLA internals.

The backward (integration.py) runs FLA's chunked GDN backward kernels on this family's saved forward
intermediates. FLA does not export the pieces it needs -- the backward's stages, and the two Triton kernels
launched without their wrappers' per-value-head group sums (``csrc/backward.cu`` does those) -- so they are
taken from the namespaces of the FLA functions that use them. That couples this module to one FLA revision:
the certified one named in the repository README ('Framework use'), loaded through ``gdn_sm90``'s loader
(the owner of the ``fla`` import, which swaps the trainer's shim out of ``sys.modules`` around it).
:func:`load` checks every name and every kernel parameter this module relies on and names what moved.

Loading is lazy on purpose: importing FLA is slow, needs the checkout, and only a backward needs it (an
engine never does).
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from types import SimpleNamespace

import torch

from isoexec.ops.gdn.gdn_sm90.gdn_fla_backward import get_fla_chunk_backward

#: Stages of ``chunk_gated_delta_rule_bwd`` and helpers, read from ``fla.ops.gated_delta_rule.chunk``.
_CHUNK_NAMES = ("fused_beta_sigmoid", "fused_beta_sigmoid_bwd", "prepare_chunk_indices", "gdn_gate_chunk_cumsum",
                "gdn_gate_bwd", "chunk_local_cumsum", "recompute_w_u_fwd", "chunk_gated_delta_rule_fwd_h",
                "chunk_bwd_dv_local", "chunk_gated_delta_rule_bwd_dhu", "chunk_bwd_dqkwg", "prepare_wy_repr_bwd",
                "RCP_LN2")
#: The Triton kernels launched directly, with the parameters passed to them.
_KERNELS = {
    ("chunk_bwd_dqkwg", "chunk_bwd_kernel_dqkwg"): {
        "q", "k", "v", "g", "g_gamma", "h", "do", "dh", "dw", "dq", "dk", "dv", "dg", "cu_seqlens", "chunk_indices",
        "scale", "B", "T", "H", "HV", "K", "V", "BT", "BK", "BV", "STATE_V_FIRST"},
    ("prepare_wy_repr_bwd", "prepare_wy_repr_bwd_kernel"): {
        "k", "v", "beta", "g", "A", "dw", "du", "dk", "dv", "db", "dg", "cu_seqlens", "chunk_indices", "T", "H", "HV",
        "K", "V", "BT", "BK", "BV"},
}
#: Keyword arguments integration.py passes to the stages.
_STAGE_KWARGS = {
    "chunk_bwd_dv_local": {"q", "k", "g", "do", "scale", "cu_seqlens", "chunk_indices", "chunk_size"},
    "chunk_gated_delta_rule_bwd_dhu": {"q", "k", "w", "g", "h0", "dht", "do", "dv", "scale", "cu_seqlens",
                                       "chunk_indices", "state_v_first", "chunk_size"},
    "chunk_gated_delta_rule_fwd_h": {"k", "w", "u", "g", "initial_state", "output_final_state", "cu_seqlens",
                                     "chunk_indices", "state_v_first", "chunk_size"},
    "recompute_w_u_fwd": {"k", "v", "beta", "A", "g", "cu_seqlens", "chunk_indices"},
    "gdn_gate_chunk_cumsum": {"g", "A_log", "chunk_size", "scale", "dt_bias", "cu_seqlens", "chunk_indices"},
    "gdn_gate_bwd": {"g", "A_log", "dt_bias", "dyg"},
    "chunk_local_cumsum": {"chunk_size", "reverse", "cu_seqlens", "chunk_indices"},
}


class FlaMoved(RuntimeError):
    """The FLA checkout does not provide what this backward was written against."""


def _params(fn) -> set:
    return set(inspect.signature(inspect.unwrap(fn)).parameters)


@lru_cache(None)
def load() -> SimpleNamespace:
    """FLA's backward building blocks, loaded and checked once."""
    chunk_ns = inspect.unwrap(get_fla_chunk_backward()).__globals__
    missing = [name for name in _CHUNK_NAMES if name not in chunk_ns]
    ns = SimpleNamespace(**{name: chunk_ns[name] for name in _CHUNK_NAMES if name in chunk_ns})
    problems = [f"fla.ops.gated_delta_rule.chunk has no {name!r}" for name in missing]
    for (owner, kernel), passed in _KERNELS.items():
        if owner not in chunk_ns:
            continue
        glb = inspect.unwrap(chunk_ns[owner]).__globals__
        jit = glb.get(kernel)
        names = set(getattr(jit, "arg_names", ()) or ())
        if jit is None:
            problems.append(f"{owner}'s module has no kernel {kernel!r}")
        elif not passed <= names:
            problems.append(f"{kernel} lost parameters {sorted(passed - names)}")
        else:
            setattr(ns, kernel, jit)
        for helper in ("check_shared_mem", "triton"):
            if helper not in glb:
                problems.append(f"{owner}'s module has no {helper!r}")
            else:
                setattr(ns, helper, glb[helper])
    for stage, kwargs in _STAGE_KWARGS.items():
        fn = chunk_ns.get(stage)
        if fn is not None and not kwargs <= _params(fn):
            problems.append(f"{stage} lost keyword arguments {sorted(kwargs - _params(fn))}")
    if problems:
        raise FlaMoved(
            "gdn_cpr_sm90's trainer backward was written against the flash-linear-attention revision the "
            "repository README names ('Framework use'); the checkout found differs:\n  - " + "\n  - ".join(problems))
    return ns


def _tiling(ns, arch_levels, device: torch.device) -> int:
    for arch, size in arch_levels:
        if ns.check_shared_mem(arch, device.index or 0):
            return size
    return 32


def dqkwg(ns, q, k, v, w, g, h, dv, do, dh, scale, cu, chunks):
    """FLA's ``chunk_bwd_dqkwg`` (state_v_first, its own grid and block sizes) returning dq, dk per value head
    [1, T, HV, K] -- without the wrapper's sums over each key head's value heads."""
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    tiling = _tiling(ns, (("hopper", 128), ("ada", 64)), k.device)
    BK = min(max(ns.triton.next_power_of_2(K), 16), tiling)
    BV = min(max(ns.triton.next_power_of_2(V), 16), tiling)
    NK = ns.triton.cdiv(K, BK)
    dq, dk = q.new_empty(B, T, HV, K), k.new_empty(B, T, HV, K)
    dg = torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device)
    dw = torch.empty_like(w)
    ns.chunk_bwd_kernel_dqkwg[(NK, len(chunks), B * HV)](
        q=q, k=k, v=v, g=g, g_gamma=None, h=h, do=do, dh=dh, dw=dw, dq=dq, dk=dk, dv=dv, dg=dg, cu_seqlens=cu,
        chunk_indices=chunks, scale=scale, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=64, BK=BK, BV=BV, STATE_V_FIRST=True)
    return dq, dk, dw, dg.sum(0)


def wy_bwd(ns, k, v, beta, A, dw, du, g, cu, chunks):
    """FLA's ``prepare_wy_repr_bwd`` (its grid and block sizes) returning dk per value head [1, T, HV, K] --
    without the wrapper's sum over each key head's value heads."""
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    tiling = _tiling(ns, (("none", 64),), k.device)
    BK = min(max(ns.triton.next_power_of_2(K), 16), tiling)
    BV = min(max(ns.triton.next_power_of_2(V), 16), tiling)
    dk, dv = k.new_empty(B, T, HV, K), torch.empty_like(v)
    dg, db = torch.empty_like(g), torch.empty_like(beta)
    ns.prepare_wy_repr_bwd_kernel[(len(chunks), B * HV)](
        k=k, v=v, beta=beta, g=g, A=A, dw=dw, du=du, dk=dk, dv=dv, db=db, dg=dg, cu_seqlens=cu, chunk_indices=chunks,
        T=T, H=H, HV=HV, K=K, V=V, BT=A.shape[-1], BK=BK, BV=BV)
    return dk, dv, db, dg
