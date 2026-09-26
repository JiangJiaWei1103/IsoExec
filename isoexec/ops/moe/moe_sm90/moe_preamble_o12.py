"""Engine MoE preamble kernels and the shared+routed owner handoff.

The O12 path fuses the shared-expert SwiGLU and gate-scale elementwise chains while preserving their bf16
rounding boundaries. Installation is instance-scoped to engine modules so a colocated trainer keeps its
autograd-owned forwards; unsupported dtype, layout, activation, gate, or collective conditions delegate to
the captured Megatron forward.


WHAT IS LEFT HERE IS TWO KERNELS -- AND, SINCE 2026-09-06, THE ENGINE TABLE'S GLU SEAM
(kernel-ownership.md §5.2, 2026-09-04; ``engine_shared_glu_epilogue`` below).
``install_engine_moe_preamble`` rebound the unified MoE layer's forward preamble and
``SharedExpertMLP.forward`` on the ENGINE model's instances, and ``_fused_shared_expert_forward`` /
``_shared_owner_expert_forward`` were the replacements it installed. The unified model builds
neither class, the installer had zero callers, and all of it is deleted along with the last megatron
imports in this file.

``fused_shared_glu`` STAYS and is live: ``engine_shared_glu_epilogue`` below binds it as
``shared_expert_glu``'s epilogue on the vLLM host (see ``runtimes/vllm/wrapper.py:450``).

``fused_gate_scale`` had exactly one binder, ``autofuse/sites.py``, which bound it by STRING target
(``...moe_preamble_o12:fused_gate_scale``) -- which is why no import-graph walk or call-site grep
found it. v4 M1 deleted that installer, so as of M1 the function has NO caller. It is left here
rather than removed in the same change that removed its binder: retiring a kernel is an ops/
decision with its own bitwise gate, not a rider on a deletion. Recorded in M1-REPORT.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

from ....core.triton_nonftz import div_rn as _nonftz_div_rn
from ....core.triton_nonftz import sigmoid as _nonftz_sigmoid

# Pinned tiles, never autotuned.
_GLU_BLOCK_T = 32
# BLOCK_F=64 because the production shared FFN is 512/TP8 = 64 wide; a wider tile masks off half of
# every tile and costs more than eager. A model with a wider shared expert should re-tune this -- the
# kernel is pure elementwise, so it is bitwise-safe -- but the value must stay a PINNED per-process
# constant, never derived from a token count.
_GLU_BLOCK_F = 64
_GLU_WARPS = 4
_GATE_BLOCK_T = 16
_GATE_BLOCK_H = 256
_GATE_WARPS = 4


if HAVE_TRITON:

    @triton.jit
    def _glu_kernel(
        x_ptr,  # [T, 2F] bf16, contiguous
        out_ptr,  # [T, F] bf16, contiguous
        T,
        F,
        OFFSET,  # fp32 scalar, config.glu_linear_offset
        BLOCK_T: tl.constexpr,
        BLOCK_F: tl.constexpr,
        # GATE-ONLY TOGGLES; production always runs (0, 0). They exist so the FTZ controls run through
        # THIS kernel rather than a synthetic stand-in. DIV_FTZ=1 selects the flushing libdevice divide;
        # DIV_FORM=1 selects the SIGMOID-shaped numerator, which is the form that can actually go
        # subnormal.
        DIV_FTZ: tl.constexpr = False,
        DIV_FORM: tl.constexpr = 0,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_f = tl.program_id(1).to(tl.int64)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
        cols = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)[None, :]
        mask = (rows < T) & (cols < F)

        two_f = 2 * F
        g = tl.load(x_ptr + rows * two_f + cols, mask=mask, other=0.0).to(tl.float32)
        lin = tl.load(x_ptr + rows * two_f + F + cols, mask=mask, other=0.0).to(tl.float32)

        # 1. F.silu on bf16: fp32 x / (1 + exp(-x)), then round. `g * -1.0`, never `-g`.
        num = g if DIV_FORM == 0 else 1.0
        den = 1.0 + libdevice.exp(g * -1.0)
        if DIV_FTZ:
            s = libdevice.div_rn(num, den).to(tl.bfloat16)
        else:
            s = _nonftz_div_rn(num, den).to(tl.bfloat16)
        # 2. x_linear + offset: fp32 add, then round. NOT a no-op at 0.0: (-0.0)+0.0 == +0.0.
        lb = (lin + OFFSET).to(tl.bfloat16)
        # 3. the product: both bf16 operands promote to fp32, multiply, round.
        h = (s.to(tl.float32) * lb.to(tl.float32)).to(tl.bfloat16)

        tl.store(out_ptr + rows * F + cols, h, mask=mask)


def fused_shared_glu(
    x: torch.Tensor, offset: float, *, _div_ftz: bool = False, _div_form: int = 0, _fp_fusion: bool = False
) -> torch.Tensor:
    """``silu(x[..., :F]) * (x[..., F:] + offset)`` in one launch, bitwise-equal to the eager chain.

    ``x`` is ``linear_fc1``'s contiguous ``[..., 2F]`` bf16 output. The underscored keywords are
    GATE-ONLY controls (see ``_glu_kernel``); production never passes them.
    """
    assert x.is_contiguous(), "the chunk halves are read by stride; a non-contiguous fc1 output must fall back"
    assert x.dtype == torch.bfloat16
    lead = x.shape[:-1]
    two_f = x.shape[-1]
    assert two_f % 2 == 0
    f = two_f // 2
    x2 = x.view(-1, two_f)
    t = x2.shape[0]
    out = torch.empty((t, f), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(t, _GLU_BLOCK_T), triton.cdiv(f, _GLU_BLOCK_F))
    _glu_kernel[grid](
        x2,
        out,
        t,
        f,
        float(offset),
        BLOCK_T=_GLU_BLOCK_T,
        BLOCK_F=_GLU_BLOCK_F,
        DIV_FTZ=bool(_div_ftz),
        DIV_FORM=int(_div_form),
        num_warps=_GLU_WARPS,
        enable_fp_fusion=bool(_fp_fusion),
    )
    return out.view(*lead, f)


if HAVE_TRITON:

    @triton.jit
    def _gate_kernel(
        out_ptr,  # [T, H] bf16 -- the shared expert output
        logit_ptr,  # [T] bf16 -- the pre-sigmoid gate logit, one per token
        dst_ptr,  # [T, H] bf16
        T,
        H,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        # GATE-ONLY. DIV_FTZ=1 swaps in the flushing libdevice divide; this site's numerator IS 1.0, so
        # it is genuinely exposed and the control must show a flush.
        DIV_FTZ: tl.constexpr = False,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
        cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
        rmask = rows < T
        mask = rmask & (cols < H)

        # ATen's bf16 sigmoid: promote, 1/(1+exp(-x)) -- the SIGMOID shape, so the quotient can be
        # subnormal and the non-FTZ divide is mandatory here (unlike O12-A's silu shape).
        lg = tl.load(logit_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
        if DIV_FTZ:
            gs = libdevice.div_rn(1.0, 1.0 + libdevice.exp(lg * -1.0)).to(tl.bfloat16)
        else:
            gs = _nonftz_sigmoid(lg).to(tl.bfloat16)  # eager rounds BEFORE the multiply

        o = tl.load(out_ptr + rows * H + cols, mask=mask, other=0.0).to(tl.float32)
        r = (o * gs.to(tl.float32)).to(tl.bfloat16)
        tl.store(dst_ptr + rows * H + cols, r, mask=mask)


def fused_gate_scale(
    output: torch.Tensor, logits: torch.Tensor, *, _div_ftz: bool = False, _fp_fusion: bool = False
) -> torch.Tensor:
    """``output * torch.sigmoid(logits)`` in one launch, bitwise-equal to the eager pair.

    ``output`` is ``[..., H]`` bf16 contiguous; ``logits`` is ``[..., 1]`` bf16 with the same
    leading shape (``F.linear(hidden, gate_weight)``).
    """
    assert output.is_contiguous() and output.dtype == torch.bfloat16
    assert logits.dtype == torch.bfloat16
    lead = output.shape[:-1]
    h = output.shape[-1]
    o2 = output.view(-1, h)
    lg = logits.reshape(-1)
    assert lg.numel() == o2.shape[0] and lg.is_contiguous()
    t = o2.shape[0]
    dst = torch.empty_like(o2)
    grid = (triton.cdiv(t, _GATE_BLOCK_T), triton.cdiv(h, _GATE_BLOCK_H))
    _gate_kernel[grid](
        o2,
        lg,
        dst,
        t,
        h,
        BLOCK_T=_GATE_BLOCK_T,
        BLOCK_H=_GATE_BLOCK_H,
        DIV_FTZ=bool(_div_ftz),
        num_warps=_GATE_WARPS,
        enable_fp_fusion=bool(_fp_fusion),
    )
    return dst.view(*lead, h)


# =================================================================================================
# The unified engine's glu seam: ``fused_shared_glu`` as ``shared_expert_glu``'s ``epilogue``.
# =================================================================================================
#
# The bridge ran ``_glu_kernel`` on every shared-expert forward (MOE_PREAMBLE_O12=1 in the recipe);
# the unified host's ``moe.shared_expert`` binding ran the three-launch eager chain, because the
# installer that reached the kernel rebound ``SharedExpertMLP.forward`` on mcore instances and died
# with the bridge. The KEYWORD is the seam now: ``ops/moe/eager.shared_expert_glu`` takes its glu
# epilogue as one, and :func:`engine_shared_expert_owner` below is what hands it in -- the engine
# recipe ``ops/moe/resolve.py`` selects for ``moe.shared_expert`` at ``side="engine"``, which is the
# production caller the paragraph that stood here said did not exist. Same ``moe.shared_expert``
# impl id (``eager``): the rounding schedule is the eager
# chain's -- silu rounded, offset add rounded, product rounded -- and every width is ADMITTED by an
# int16 bit compare against the eager function on the live operand before the kernel serves it. A
# refused width runs the eager chain forever, loudly once. Elementwise, so the verdict is per
# (width, dtype) and needs no group agreement: no collective depends on which launch computed it.
_GLU_ADMIT: dict = {}
_GLU_COUNTS = {"calls": 0, "served": 0, "admitted": 0, "rejected": 0, "eager": 0, "capture_skips": 0}
_GLU_OFFSET = 0.0  # mcore glu_linear_offset on every target profile; the eager chain spells it `+ 0.0`


def engine_glu_counts() -> dict:
    return {**_GLU_COUNTS, "widths": {str(k): v for k, v in _GLU_ADMIT.items()}}


def _bits16(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def engine_shared_glu_epilogue(eager_epilogue):
    """``fused_shared_glu`` with ``eager_epilogue`` (``host.shared_glu_epilogue``) as reference and
    fallback. Takes the kernel only for a contiguous bf16 ``[..., 2F]`` CUDA operand without grad,
    and only after the width's admission compare passed; under CUDA-graph capture an unadmitted
    width runs eager (the compare needs a host sync) and is admitted the next time it is seen
    eagerly, which vLLM's per-size warmup guarantees before capture."""

    def epilogue(inter: torch.Tensor) -> torch.Tensor:
        _GLU_COUNTS["calls"] += 1
        if (
            not HAVE_TRITON
            or not inter.is_cuda
            or inter.dtype != torch.bfloat16
            or not inter.is_contiguous()
            or inter.shape[-1] % 2
            or (torch.is_grad_enabled() and inter.requires_grad)
        ):
            _GLU_COUNTS["eager"] += 1
            return eager_epilogue(inter)
        key = (int(inter.shape[-1]) // 2, str(inter.dtype).split(".")[-1])
        verdict = _GLU_ADMIT.get(key)
        if verdict is False:
            _GLU_COUNTS["eager"] += 1
            return eager_epilogue(inter)
        if verdict is None:
            if torch.cuda.is_current_stream_capturing():
                _GLU_COUNTS["capture_skips"] += 1
                _GLU_COUNTS["eager"] += 1
                return eager_epilogue(inter)
            ref = eager_epilogue(inter)
            try:
                got = fused_shared_glu(inter, _GLU_OFFSET)
                ok = got.shape == ref.shape and got.dtype == ref.dtype and bool(torch.equal(_bits16(ref), _bits16(got)))
                why = "" if ok else "BIT PATTERNS DIFFER"
            except Exception as exc:  # noqa: BLE001 -- the eager chain is always the answer
                ok, why = False, f"kernel raised {exc!r}"
            _GLU_ADMIT[key] = ok
            if ok:
                _GLU_COUNTS["admitted"] += 1
                print(
                    f"[ISOEXEC-MOE] fused shared-expert glu ADMITTED at F={key[0]} ({key[1]}): int16 bit patterns "
                    "of silu(x_glu) * (x_linear + 0.0) (3 ATen launches) == fused_shared_glu (1 launch) on the live "
                    "operand. Served from here on for this width; moe_preamble_o12.engine_glu_counts().",
                    flush=True,
                )
            else:
                _GLU_COUNTS["rejected"] += 1
                print(
                    f"[ISOEXEC-MOE] fused shared-expert glu REFUSED at F={key[0]} ({key[1]}): {why}. This width "
                    "runs the eager chain from now on -- the result is unaffected, the two launches are not saved.",
                    flush=True,
                )
            _GLU_COUNTS["eager"] += 1
            return ref  # bit-identical to `got` when admitted; the reference either way
        _GLU_COUNTS["served"] += 1
        return fused_shared_glu(inter, _GLU_OFFSET)

    epilogue.__name__ = epilogue.__qualname__ = "engine_shared_glu_epilogue"
    return epilogue


# =================================================================================================
# The engine's ``moe.shared_expert``: the eager region, able to hand its fc2 tree to the combine.
# =================================================================================================


def engine_shared_expert_owner(eager_fn):
    """``moe.shared_expert`` for the engine: the family's own ``shared_expert_megatron`` (impl id
    ``eager``, unchanged -- every GEMM of the region is still the eager one) that can hand its fc2
    K-reduction to the owner combine instead of running a tree all-reduce of its own.

    ``row_parallel`` is the seam the mixture fills (``nn/moe.py::_install_shared_seams``). Given the
    ordinary tree (``make_row_parallel``, or the TP=1 default) this IS ``eager_fn``. Given
    ``make_row_parallel_partial`` -- marked ``partial_only``, what the component hands out when the
    combine owns the reductions -- it runs the same fc1 + glu, the same fc2 leaf GEMM over this
    rank's K-shard with the store aimed at the owner combine's symmetric buffer, and the same bf16
    sigmoid gate, and returns a :class:`~isoexec.ops.moe.carriers.SharedExpertPartial` carrying the
    seam's own ``finish`` -- so ``.eager()`` is the eager answer bit for bit, and the combine either
    executes that tree per owned token or calls ``finish``. The ``accepts_partial_row_parallel``
    mark is what the component checks before it defers the tree; a combine that owns the reductions
    without it would run the shared expert's fc2 tree twice.

    Both paths fill ``shared_expert_glu``'s ``epilogue`` seam with the one-launch glu
    (:func:`engine_shared_glu_epilogue`: ``fused_shared_glu`` admitted per width by an int16 compare
    against the eager chain, eager on refusal and under capture-before-admission), so the fusion is
    live at TP=1 and at the owner placement alike.

    ``tp_copy`` is forwarded rather than dropped, under the same name and with the same default the
    eager stage uses, so the two are one function at every placement and not two that agree where
    they have been run. An engine holds no gradients and never supplies it; a caller that does gets
    the eager stage's arithmetic, fc1 input wrapped and the replicated gate GEMM reading the raw
    stream.
    """
    import inspect

    from ...collectives.trainer import _identity, row_parallel_trainer
    from ..carriers import SharedExpertPartial
    from ..eager import shared_expert_gate_score, shared_expert_glu, shared_glu_epilogue

    glu = engine_shared_glu_epilogue(shared_glu_epilogue)
    try:
        eager_takes_glu = "glu_epilogue" in inspect.signature(eager_fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - a callable with no introspectable signature
        eager_takes_glu = False

    def shared(x, gate, up, down, expert_gate, *, row_parallel=row_parallel_trainer, tp_copy=_identity):
        if not getattr(row_parallel, "partial_only", False):
            kw = {"row_parallel": row_parallel, "tp_copy": tp_copy}
            if eager_takes_glu:
                kw["glu_epilogue"] = glu
            return eager_fn(x, gate, up, down, expert_gate, **kw)
        from .moe_pik_combine_owner import stage_shared_partial

        h = shared_expert_glu(tp_copy(x), gate, up, epilogue=glu)
        T, H = int(h.shape[0]), int(down.shape[0])
        # ``out=`` is the combine's own symmetric staging when it grants one, and ``None`` -- the
        # allocating path -- whenever it cannot prove the bytes are the ones it would have copied.
        dst = stage_shared_partial(T, H, row_parallel.wire_dtype(), row_parallel.group, x.device)
        part = row_parallel(h, down, out=dst)
        # The gate GEMM contracts the FULL hidden width on every rank and reads the raw stream, the
        # same line ``shared_expert_megatron`` draws: its input gradient is already complete.
        g = shared_expert_gate_score(x, expert_gate) if expert_gate is not None else None
        return SharedExpertPartial(partial=part, gate=g, finish=row_parallel.finish)

    shared.__name__ = shared.__qualname__ = "engine_shared_expert_owner"
    shared.accepts_partial_row_parallel = True  # type: ignore[attr-defined]
    return shared
