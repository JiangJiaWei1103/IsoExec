"""Fused-MoE expert GEMMs: vLLM's Triton MoE kernel in the ROLLOUT ENGINE ONLY.

The fused kernel reads an expert-block map and skips the padding the trainer's ``bmm`` pair pays for, but
that padding-free forward has no cheap bmm-shaped backward, so it is installed only in the engine and the
trainer keeps ``moe_batched_experts``' forward AND backward. That makes the two forwards different code,
which means they must be BITWISE-EQUAL: ``_fused_forward`` mirrors ``_batched_experts_forward`` op for op,
including applying the router weight to the intermediate BEFORE fc2 with the same ``.to(dtype)``
round-trip. The IsoExec gate compares exactly the fused rollout against the bmm scoring forward, so a
broken equality shows up on step 1.

The kernel must also be batch-invariant. The stock MoE kernel is not -- ``try_get_optimal_moe_config``
picks BLOCK_SIZE_M/N/K from the token count -- but under ``VLLM_BATCH_INVARIANT=1`` vLLM skips that lookup
and pins ``BLOCK_M 64 / BLOCK_N 64 / BLOCK_K 32, SPLIT_K 1``, so each (block, row) program reduces its own
row over K in a fixed order and the M axis never enters a reduction.

The hook is the INNER GEMM (``invoke_fused_moe_triton_kernel``) rather than vLLM's whole-layer
``fused_experts``, so megatron's dispatcher, permute and combine stay in place and ``A`` is the
already-expert-grouped permuted buffer with ``top_k = 1``. The epilogue collapses to ``silu(gate) * up``
only when ``glu_linear_offset == 0`` and there is no clamp value; that is asserted rather than assumed, and
a model setting either falls back.

SHAPE-STATIC AND SYNC-FREE outranks the speedup: a D2H readback to size the launch grid would trade the
GEMM win for the much larger CUDA-graph win on decode. The block map is built entirely on device and the
grid is sized from the host-known bound ``ceil(T / BLOCK_M) + E``; blocks past the real count early-return
against the device scalar ``num_tokens_post_padded``. The engine-only install lives in
``moe_batch_invariant.prepare_isoexec_moe``.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``moe.expert_mlp:fused``
    ENGINE-ONLY, by OpTable construction (engine_fused_moe): only the vLLM / SGLang wrapper builds the table
    this is bound into, so it cannot leak onto the trainer -- which matters because these kernels have no
    autograd.Function and a class-level rebind would sever the MoE backward while the forward-only gate stayed
    green. It shares the region PROLOGUE (dispatch index build, permute, probs gather) verbatim with batched_bmm
    -- one transcription, in moe_fused_permute.route_to_permuted_rows -- and differs only in the GEMM pair.
    Bitwise-equal to batched_bmm's forward (moe_fused_vs_bmm_gpu.py max|diff|=0.0 at the 35B ETP=8 shard dims;
    gate_vllm_engine.py measures the composed equality on every run, engine vs trainer_score, and the
    [ISOEXEC-MOE-FUSED] served= census is what proves the fused path ran rather than declining to the twin). The
    router prob is applied to the intermediate before fc2 with the same .to(dtype) round. Engine-only because
    fusing the trainer side too LOSES on the backward (padding-free forward, but every bmm-shaped backward
    rebuilds the padding -> net slower); the rollout has no backward. Batch-invariance from
    VLLM_BATCH_INVARIANT=1 pinning BLOCK_M/N/K + SPLIT_K=1 (no tuned-config lookup, no split-K). Under pik-fc2
    the fc2 leaf tree runs in-kernel (moe_fused_leaftree), which is ~1.9-2.4x native BY CONSTRUCTION -- the fp32
    partial store + tree liveness ARE the ETP-invariance contract, not a perf bug; the ratio is
    routing-dependent.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

# The batch-invariant config vLLM pins under VLLM_BATCH_INVARIANT=1 (fused_moe.py). We must build the
# block map at the SAME BLOCK_SIZE_M the kernel will use, so read it from vLLM rather than duplicating
# the constant -- if vLLM ever changes it, the map must follow or the kernel reads the wrong rows.
_BLOCK_M_FALLBACK = 64

# Bumped on every fused expert forward. The install banner is not a usable check -- Ray does not capture
# these prints reliably -- so this counter is how the split is verified: after a run the ENGINE ranks must
# report CALL_COUNT > 0 and the TRAINER ranks CALL_COUNT == 0. A nonzero count on a trainer rank means
# fused leaked into training.
CALL_COUNT = 0


# Log the fused-weights alias state exactly ONCE, at the first forward that runs under the flag. See
# _log_fused_weights_state_once.
_LOGGED_FW_STATE = False


def _log_fused_weights_state_once(alias_active: bool) -> None:
    """Surface, once, whether the fused-weight alias is LIVE at forward time -- a capture-time check.

    CUDA-graph capture bakes whatever address the fc1/fc2 GEMM reads. If the forward being captured has
    the alias ACTIVE, the graph bakes the persistent ``[E, ...]`` buffer, and the sync-boundary eager
    refresh (moe_fused_weights.refresh_all_fused) keeps every subsequent replay reading fresh weights.
    If instead the alias is INACTIVE (torch.stack fallback -- a broken alias, or the module could not be
    fused), the graph bakes a per-forward temporary that the eager refresh CANNOT reach, so a
    capture-with-broken-alias is a silent stale-weights bug. Logging the state once makes that visible
    in the engine logs (Ray drops actor stdout otherwise, so this is a ``print``, not a logger call).
    """
    global _LOGGED_FW_STATE
    if _LOGGED_FW_STATE:
        return
    _LOGGED_FW_STATE = True
    if alias_active:
        msg = "ACTIVE (fc1/fc2 GEMMs read the persistent [E,...] buffer; a graph captured here stays refreshable)"
    else:
        msg = (
            "INACTIVE (torch.stack fallback; a CUDA graph captured NOW bakes a per-forward temp that the "
            "sync-boundary eager refresh CANNOT keep fresh)"
        )
    print(f"[ISOEXEC-MOE-FW] fused expert-weight alias at first forward: {msg}", flush=True)


_EPILOGUE_LOGGED = False


def _fused_epilogue_on() -> bool:
    """ISOEXEC_MOE_FUSED_EPILOGUE: fold the glu+probs epilogue into the fc1 GEMM (default OFF).

    Read at CALL time, not install time, so a live A/B can flip it between forwards. The kernel is
    bitwise-equal to the torch chain it replaces (moe_epilogue_kernel), which is why it may be
    ENGINE-ONLY: a bitwise-equal replacement needs no partner on the other side.

    Logs its value ONCE per process on first use, so a live A/B is falsifiable from the child's log --
    an env var that never reached the actor otherwise compares a baseline against itself.
    """
    on = os.environ.get("ISOEXEC_MOE_FUSED_EPILOGUE", "0") == "1"
    global _EPILOGUE_LOGGED
    if not _EPILOGUE_LOGGED:
        _EPILOGUE_LOGGED = True
        print(
            f"[isoexec-moe] fused fc1+glu+probs epilogue (O9): ISOEXEC_MOE_FUSED_EPILOGUE={int(on)}", flush=True
        )
    return on


def fused_blockmap_enabled() -> bool:
    """ISOEXEC_MOE_FUSED_BLOCKMAP: build the expert block map in one Triton launch (default OFF).

    Re-exported from moe_blockmap_kernel so `_block_map` can gate without importing triton when the
    flag is off (the import cost is real on the dense path, which never reaches this module's kernels).
    """
    return os.environ.get("ISOEXEC_MOE_FUSED_BLOCKMAP", "0") == "1"


def _bi_config(E: int, N: int, K: int) -> dict:
    """The kernel config. MUST be the batch-invariant one, and must not depend on the token count."""
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

    if not envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError(
            "[isoexec-moe] fused MoE requires VLLM_BATCH_INVARIANT=1. Without it vLLM picks "
            "BLOCK_SIZE_M/N/K from the TOKEN COUNT, so the K-tiling -- and the fp32 accumulation "
            "order -- changes with the batch. That is not a rounding difference; it is exactly the "
            "batch-variance IsoExec exists to eliminate."
        )
    cfg = get_default_config(M=1, E=E, N=N, K=K, topk=1, dtype=None)
    if cfg.get("SPLIT_K", 1) != 1:
        raise RuntimeError(
            f"[isoexec-moe] fused MoE needs SPLIT_K=1 (a split-K reduction is order-dependent), got {cfg}"
        )

    # BLOCK_M OVERRIDE (ISOEXEC_MOE_BLOCK_M) -- the decode lever, and the one tile that is safe to
    # move. vLLM's batch-invariant default is 64, which at many local experts makes every expert holding
    # even ONE row cost a full 64-row block, so decode computes padding rather than tokens.
    #
    # WHY M IS THE SAFE ONE. BLOCK_SIZE_K sets the fp32 accumulation ORDER and BLOCK_SIZE_N is only an
    # output-column split; M is neither -- each output element runs its own K-loop, so moving M relabels
    # which program owns a row and nothing else. The tuning harness still VERIFIES that with torch.equal
    # against the BLOCK_M=64 result, because Triton picks its warp-level tile split from the whole config
    # and a small M could in principle push it to split along K.
    #
    # A FIXED PER-PROCESS CONSTANT, read once from the env and applied to every token count in this
    # process. It must NEVER be selected from the runtime token count -- that is precisely the
    # batch-variance IsoExec exists to eliminate. Trainer and engine may legitimately differ, since the
    # fused path is proven bitwise against the trainer's bmm path at every M this gate accepts.
    override = os.environ.get("ISOEXEC_MOE_BLOCK_M")
    if override:
        m = int(override)
        if m not in (16, 32, 64, 128) or m & (m - 1):
            raise RuntimeError(f"[isoexec-moe] ISOEXEC_MOE_BLOCK_M must be 16/32/64/128, got {m}")
        cfg = dict(cfg, BLOCK_SIZE_M=m)
    return cfg


@torch.no_grad()
def _block_map(counts: torch.Tensor, T: int, E: int, block_m: int, *, fused: bool | None = None):
    """Expert-block map for tokens ALREADY grouped by expert. All on-device; no host readback.

    ``counts[e]`` rows of expert ``e`` sit contiguously at ``cu[e] ..``. The kernel wants:

      * ``sorted_token_ids [max_blocks * block_m]`` -- for each slot of each block, the row of ``A``
        it holds. Padding slots get ``T``, which is >= ``num_valid_tokens``, so the kernel masks them.
      * ``expert_ids [max_blocks]`` -- which expert each block belongs to.
      * ``num_tokens_post_padded`` -- a device scalar; the kernel early-returns any program above it,
        which is what lets us launch a STATICALLY sized grid.

    ``max_blocks = ceil(T / block_m) + E`` is a host-known BOUND: each expert wastes at most one
    partial block. Nothing here reads a count back to the host, so the layer stays capturable.

    Under ISOEXEC_MOE_FUSED_BLOCKMAP this whole function collapses into ONE Triton launch
    (moe_blockmap_kernel). The dozen torch ops below are individually trivial but their launch latency is
    flat in the row count, which dominates the expert forward at decode. The kernel computes no floating
    point; its output is the same integer tensors, asserted elementwise-identical by the tuning gate.
    """
    if fused_blockmap_enabled() if fused is None else fused:
        from .moe_blockmap_kernel import fused_block_map

        return fused_block_map(counts, T, E, block_m)

    dev = counts.device
    max_blocks = (T + block_m - 1) // block_m + E

    cu = torch.cumsum(counts, 0) - counts  # exclusive start row of each expert
    nb = (counts + block_m - 1) // block_m  # blocks per expert
    bcu = torch.cumsum(nb, 0) - nb  # first block index of each expert

    blk = torch.arange(max_blocks, device=dev)
    # which expert owns block b: the last expert whose first block is <= b. searchsorted, not
    # repeat_interleave -- the latter's output size is data-dependent and would sync.
    expert_ids = torch.searchsorted(bcu, blk, right=True) - 1
    expert_ids = expert_ids.clamp_(0, E - 1)

    j = blk - bcu[expert_ids]  # this block's index WITHIN its expert
    rows = cu[expert_ids].unsqueeze(1) + j.unsqueeze(1) * block_m + torch.arange(block_m, device=dev)
    valid = rows < (cu[expert_ids] + counts[expert_ids]).unsqueeze(1)
    sorted_token_ids = torch.where(valid, rows, torch.full_like(rows, T)).reshape(-1)

    num_tokens_post_padded = (nb.sum() * block_m).reshape(1)
    return (
        sorted_token_ids.to(torch.int32),
        expert_ids.to(torch.int32),
        num_tokens_post_padded.to(torch.int32),
        max_blocks,
    )


# Leaftree wire-stage: per-geometry admission for storing the fc2 leaf value (bf16) straight into the owner
# combine's symmetric wire buffer. The claim is an identity -- truncf(extf(truncf(acc))) == truncf(acc),
# the RNE round-trip through the wider type -- but no geometry runs a new store path without re-proving it
# on ITS OWN live operands first: reference fp32 store + RNE cast vs the wire store, compared as int16 bit
# patterns, host-synced, eagerly, never under capture. A verdict is remembered per geometry; False is a
# loud permanent fallback to the fp32 path (bit-identical, it just pays the stage copy). RANK-LOCAL on
# purpose: the choice alters no rendezvous structure, so a disagreeing rank cannot hang the group.
_WIRE_ADMIT: dict = {}
_WIRE_ADMIT_COUNTS = {"served": 0, "admitted": 0, "rejected": 0, "capture_skips": 0, "errors": 0}


def leaftree_wire_counts() -> dict:
    """For the A/B arm's own log. ``served`` counts wire-path dispatches (capture/warmup entries
    under CUDA graphs -- replays are a trace question, same as fused_owner_counts)."""
    return {**_WIRE_ADMIT_COUNTS, "shapes": {str(k): v for k, v in _WIRE_ADMIT.items()}}


def _leaftree_wire_dispatch(launch, wire_c, x, P: int, H: int, E: int, K: int):
    """Store the fc2 leaf partial straight to the wire, iff this geometry is admitted.

    Returns the bf16 [P,H] wire view (already holding proven bytes), or None -- in which case the
    caller runs the fp32 path exactly as if the sink had never granted."""
    key = (P, H, E, K)
    verdict = _WIRE_ADMIT.get(key)
    if verdict is False:
        return None
    from ..collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik.allreduce import _capturing  # type: ignore

    if verdict is None:
        if _capturing():
            # A bit compare needs a host sync; a geometry first seen under capture keeps the fp32
            # path and gets another chance eagerly (vLLM's warmup pass runs every size eagerly).
            _WIRE_ADMIT_COUNTS["capture_skips"] += 1
            return None
        ref = x.new_empty(P, 1, H, dtype=torch.float32)
        try:
            launch(ref, False)
            launch(wire_c.view(P, 1, H), True)
            same = torch.equal(
                ref.view(P, H).to(torch.bfloat16).view(torch.int16),
                wire_c.view(torch.int16),
            )
        except Exception as e:  # noqa: BLE001
            _WIRE_ADMIT_COUNTS["errors"] += 1
            _WIRE_ADMIT[key] = False
            print(
                f"[ISOEXEC-MOE] WARNING: leaftree wire-store admission RAISED at {key}: {e!r}. "
                "This geometry permanently falls back to the fp32 store + stage copy "
                "(bit-identical; the wire-stage saving is not taken here).",
                flush=True,
            )
            return None
        _WIRE_ADMIT[key] = same
        if not same:
            _WIRE_ADMIT_COUNTS["rejected"] += 1
            diff = int((ref.view(P, H).to(torch.bfloat16).view(torch.int16) != wire_c.view(torch.int16)).sum().item())
            print(
                f"[ISOEXEC-MOE] WARNING: leaftree wire-store REFUSED at {key}: BIT PATTERNS DIFFER "
                f"{diff}/{P * H} elements against the reference fp32 store + RNE cast. Permanent "
                "per-geometry fallback to the fp32 path; the result is unaffected.",
                flush=True,
            )
            return None
        _WIRE_ADMIT_COUNTS["admitted"] += 1
        if _WIRE_ADMIT_COUNTS["admitted"] == 1:
            print(
                f"[ISOEXEC-MOE] leaftree WIRE-STORE ADMITTED (first geometry {key}): the fc2 "
                "leaf-tree now stores the wire bytes straight into the owner combine's symmetric "
                "staging buffer -- bit patterns matched the reference fp32 store + RNE cast on live "
                "operands. A decode trace should lose the [P,H] cast-copy before the owner "
                "combine's lead barrier. Read moe_fused_experts.leaftree_wire_counts().",
                flush=True,
            )
        _WIRE_ADMIT_COUNTS["served"] += 1
        return wire_c  # admission's own wire launch already staged these proven bytes
    _WIRE_ADMIT_COUNTS["served"] += 1
    launch(wire_c.view(P, 1, H), True)
    return wire_c


@torch.no_grad()
def _fused_forward(
    x,
    w1,
    w2,
    probs,
    counts,
    E: int,
    *,
    pik_fc2: bool | None = None,
    n_leaves: int | None = None,
    fused_epilogue: bool | None = None,
    fused_blockmap: bool | None = None,
    in_kernel_leaftree: bool | None = None,
):
    """The rollout forward: two fused Triton MoE GEMMs over the expert-grouped rows.

    ``x [T, H]`` expert-grouped, ``w1 [E, 2I, H]``, ``w2 [E, H, I]``, ``probs [T]``.

    BITWISE-EQUAL to ``moe_batched_experts._batched_experts_forward`` for the same inputs -- that equality
    is the whole license for the rollout-only split -- so the epilogue mirrors the bmm path OP FOR OP:
    ``silu(gate) * up``, then the router probs applied to the intermediate BEFORE fc2 with a
    ``.to(dtype)`` round-trip, NOT after. Applying them after is mathematically identical (the prob is a
    per-row scalar and factors out of the fc2 contraction) but bitwise different, because the bf16
    rounding lands at a different point.

    ETP-INVARIANT fc2 (``pik_fc2``, from ISOEXEC_MOE_PIK_FC2). A single fc2 call reduces this rank's
    whole moe_intermediate shard contiguously inside the kernel, which is a different fp expression at
    every ETP. The leaf tree does not care which GEMM computes a leaf: cut fc2 into ``n_leaves``
    K-slices, run the SAME fused kernel on each (the block map is K-independent and the batch-invariant
    config is pinned), round each leaf where the single call rounds, promote to fp32 (lossless) and fold
    with the balanced tree, mirroring ``moe_batched_experts._leaftree_fc2`` op for op. The K-slices are
    strided VIEWS, so there are no copies, no syncs and no shape changes, and CUDA-graph capture is
    unaffected. Returns fp32 ``[T, H]``: this rank's leaf-subtree partial, which the dispatcher's pik
    tree all-reduce combines across ranks.
    """
    import triton.language as tl
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_triton_kernel,
    )

    if pik_fc2 is None:
        from .moe_batched_experts import _moe_pik_fc2_on

        pik_fc2 = _moe_pik_fc2_on()
    if n_leaves is None:
        from .moe_batched_experts import _fc2_n_leaves

        n_leaves = _fc2_n_leaves() if pik_fc2 else 1

    # One-time visibility of the operating point: the in-kernel leaf-tree tax appears only at
    # n_leaves >= 8, and the shipped engine (ETP=TP) runs n_leaves=1, which is parity. If this ever logs
    # n_leaves >= 2 on the engine, the tax is back on the decode path -- ISOEXEC_MOE_BLOCK_M=16 is
    # bitwise-equal and collapses it.
    if not getattr(_fused_forward, "_leaves_logged", False):
        _fused_forward._leaves_logged = True
        print(
            f"[ISOEXEC-MOE-LEAFTREE] engine fused fc2 n_leaves={n_leaves} "
            f"({'parity operating point' if n_leaves == 1 else 'in-kernel tree tax regime -- consider ISOEXEC_MOE_BLOCK_M=16'})",
            flush=True,
        )

    T, H = x.shape
    two_i = w1.shape[1]
    inter_dim = two_i // 2
    cfg = _bi_config(E, two_i, H)
    block_m = cfg.get("BLOCK_SIZE_M", _BLOCK_M_FALLBACK)

    sti, eids, ntpp, _ = _block_map(counts, T, E, block_m, fused=fused_blockmap)
    compute_type = tl.bfloat16 if x.dtype is torch.bfloat16 else tl.float16

    # FUSED fc1+EPILOGUE (ISOEXEC_MOE_FUSED_EPILOGUE, default OFF). The fc1 GEMM is re-tiled over the
    # OUTPUT half-width so one program holds the gate and up tiles of the same output element in registers;
    # silu, the `* up`, the probs multiply and the bf16 round-trip all run on the accumulators, and `inter`
    # is never written. BITWISE-equal to the torch chain below -- the kernel rounds at exactly the three
    # points torch rounds (fc1 C-store, silu, the mul) -- so this is a drop-in for the `hc` fc2 consumes.
    #
    # The preconditions are the ones the kernel cannot express its way around: a [T] probs vector it can
    # index by permuted row (stride 1) and a bf16/fp16 compute dtype. Anything else falls through to the
    # torch chain rather than computing something subtly different. The activation itself (silu, no clamp,
    # offset 0) is already gated upstream in `_fused_experts_forward`.
    use_fused_epi = (
        (_fused_epilogue_on() if fused_epilogue is None else fused_epilogue)
        and probs is not None
        and probs.dim() == 1
        and probs.numel() == T
        and probs.stride(0) == 1
        and x.dtype in (torch.bfloat16, torch.float16)
    )

    if use_fused_epi:
        from .moe_epilogue_kernel import invoke_fused_moe_fc1_glu_kernel

        # `hc` directly: [T, f] in the compute dtype, router weight already folded in. This IS the
        # tensor the torch chain produces at `h.contiguous()`, so every fc2 branch below (single call,
        # in-kernel leaf tree, per-leaf fallback) is untouched and consumes it unchanged.
        hc = x.new_empty(T, inter_dim)
        invoke_fused_moe_fc1_glu_kernel(
            A=x,
            B=w1,
            C=hc,
            probs=probs,
            sorted_token_ids=sti,
            expert_ids=eids,
            num_tokens_post_padded=ntpp,
            config=cfg,
            compute_type=compute_type,
        )
    else:
        # fc1: C is [M, top_k, N]; the kernel indexes it with C.stride(1)/C.stride(2). With top_k = 1
        # that is just our [T, N] output wearing a middle axis.
        inter = x.new_empty(T, 1, two_i)
        invoke_fused_moe_triton_kernel(
            A=x,
            B=w1,
            C=inter,
            A_scale=None,
            B_scale=None,
            topk_weights=None,
            sorted_token_ids=sti,
            expert_ids=eids,
            num_tokens_post_padded=ntpp,
            mul_routed_weight=False,
            top_k=1,  # each row is already one (token, expert) pair
            config=cfg,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )

        # swiglu, then the router weight, EXACTLY as _batched_experts_forward does it:
        #     inter = act(x_glu) * (x_linear + offset)      # offset 0 for swiglu
        #     inter = (inter * probs.unsqueeze(-1)).to(inter.dtype)   # probs BEFORE fc2, round-trip
        # gate is the first half, up the second (torch.chunk order), matching the bmm path.
        gate, up = inter.reshape(T, two_i).chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate) * up
        h = (h * probs.unsqueeze(-1)).to(h.dtype)  # probs keeps its dtype so the promote+round matches

        # fc2: the router weight is already folded into `h`, so mul_routed_weight stays False.
        hc = h.contiguous()

    def _fc2(a, b, k):
        o = x.new_empty(T, 1, H)
        invoke_fused_moe_triton_kernel(
            A=a,
            B=b,
            C=o,
            A_scale=None,
            B_scale=None,
            topk_weights=None,
            sorted_token_ids=sti,
            expert_ids=eids,
            num_tokens_post_padded=ntpp,
            mul_routed_weight=False,
            top_k=1,
            config=_bi_config(E, H, k),
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        return o.reshape(T, H)

    if not pik_fc2:
        return _fc2(hc, w2, inter_dim)

    # pik-fc2: leaf-tree fc2, mirroring _leaftree_fc2 -- the moe_intermediate reduction is cut into
    # fixed leaves, each rounded to bf16 exactly where the single call rounds, promoted fp32
    # (lossless) and folded with the balanced tree, so the fc2 expression is the same G-leaf tree at
    # every ETP. n_leaves == 1 (ETP == G) still promotes fp32: this rank's shard IS one leaf and the
    # dispatcher's pik tree reduces across ranks.
    if inter_dim % n_leaves != 0:
        raise RuntimeError(
            f"[isoexec-moe] pik-fc2 fused: moe_intermediate shard {inter_dim} not divisible by "
            f"n_leaves={n_leaves} (G must divide the full moe_intermediate; check ISOEXEC_PIK_LEAVES)"
        )

    if (
        in_kernel_leaftree
        if in_kernel_leaftree is not None
        else os.environ.get("ISOEXEC_MOE_FUSED_LEAFTREE", "1") == "1"
    ):
        # IN-KERNEL leaf tree (moe_fused_leaftree): one launch, the fold in registers, one fp32 store.
        # The python per-leaf variant below is bitwise-identical but pays n_leaves extra [T, H] memory
        # sweeps. `=0` falls back to the per-leaf calls for A/B and debugging.
        from .moe_fused_leaftree import invoke_fused_moe_leaftree_kernel

        def _launch(C, wire: bool):
            invoke_fused_moe_leaftree_kernel(
                A=hc,
                B=w2,
                C=C,
                sorted_token_ids=sti,
                expert_ids=eids,
                num_tokens_post_padded=ntpp,
                n_leaves=n_leaves,
                config=_bi_config(E, H, inter_dim),
                compute_type=compute_type,
                wire_store=wire,
            )

        # Wire-stage: at n_leaves == 1 the fp32 C is a lossless promotion of the bf16 leaf value, and the
        # owner combine's next act is to round it straight back while copying it into symmetric memory.
        # Store the wire bytes there directly instead, if the sink grants a buffer and this geometry has
        # proven itself on live operands. Every refusal falls open to the fp32 path.
        if n_leaves == 1 and compute_type == tl.bfloat16:
            from .moe_pik_combine_owner import owner_wire_sink

            wire_c = owner_wire_sink(T, H, x.device)
            if wire_c is not None:
                out = _leaftree_wire_dispatch(_launch, wire_c, x, T, H, E, inter_dim)
                if out is not None:
                    return out

        out = x.new_empty(T, 1, H, dtype=torch.float32)
        _launch(out, False)
        return out.reshape(T, H)

    # python per-leaf fallback: the SAME kernel once per K-slice (strided views -- the wrapper
    # passes A/B strides, so no copy), then promote + tree-fold in torch.
    from .moe_batched_experts import _tree_sum

    lf = inter_dim // n_leaves
    nodes = [_fc2(hc[:, i * lf : (i + 1) * lf], w2[:, :, i * lf : (i + 1) * lf], lf).float() for i in range(n_leaves)]
    return _tree_sum(nodes)


class _FusedExpertsAutograd(torch.autograd.Function):
    """Fused kernel forward + a reference VJP, so the fused path stays autograd-safe if ever imported into
    a grad context.

    THE BACKWARD IS NOT ON THE HOT PATH: the fused kernel runs ROLLOUT-ONLY, under ``no_grad``, and
    training keeps the batched-bmm ``SequentialMLP`` for both directions. This wrapper exists to keep the
    module importable in a grad context without autograd raising on the backward-less Triton kernel, and
    to hand back a correct gradient if it is ever exercised, so the backward simply differentiates the
    fp32 reference (:func:`_ref_forward`) of the same function.
    """

    @staticmethod
    def forward(ctx, x, w1, w2, probs, counts, E):
        with torch.no_grad():
            out = _fused_forward(x, w1, w2, probs, counts, E)
        ctx.save_for_backward(x, w1, w2, probs, counts)
        ctx.E = E
        return out

    @staticmethod
    def backward(ctx, dout):
        x, w1, w2, probs, counts = ctx.saved_tensors
        names = ("x", "w1", "w2", "probs")
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_(True) for t in (x, w1, w2, probs)]
            out = _ref_forward(*leaves, counts, ctx.E)
            # allow_unused ONLY so a missing grad RAISES with the numbers instead of dying at "index 0".
            # Never zero-fill a missing grad -- that turns "this tensor left the graph" into a silent
            # zero gradient, the failure mode this stack keeps paying for.
            # dout may be fp32 (the pik-fc2 forward emits the fp32 leaf-subtree partial) while the
            # reference computes in the model dtype -- match it; the VJP is fp-accurate, not bitwise.
            grads = torch.autograd.grad(out, leaves, dout.to(out.dtype), allow_unused=True)
        missing = [n for n, g in zip(names, grads) if g is None]
        if missing:
            raise RuntimeError(
                f"[isoexec-moe] fused-MoE reference VJP produced NO gradient for {missing}. "
                f"T={x.shape[0]} n_routed={int(counts.sum())} cap={int(counts.max())} E={ctx.E}"
            )
        return (*grads, None, None)


def _fused_experts_forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
    """Drop-in ``SequentialMLP.forward``: the same math, two fused MoE GEMMs instead of a bmm pair.

    Contract is unchanged from the bmm path -- the dispatcher hands us tokens already grouped by
    expert and owns the combine (``explicit_expert_comm``), so we return the local per-expert output
    and no bias.
    """
    global CALL_COUNT
    CALL_COUNT += 1

    x = permuted_local_hidden_states  # [T, h], expert-grouped
    if x.shape[0] == 0:
        return x.new_zeros(0, x.shape[-1]), None

    E = self.num_local_experts
    counts = tokens_per_expert.to(device=x.device, dtype=torch.long)

    # Stacked in-graph, exactly as the bmm path does, so autograd routes the expert weight grads back
    # to each linear_fc1/linear_fc2.weight. Note NO transpose here: the fused kernel wants B as
    # [E, N, K], which is the parameter's own layout -- the bmm path transposed only because a bmm
    # wants [E, K, N].
    #
    # The stack is FREE: each expert's .weight is already a view into one contiguous [E, ...] buffer, so
    # the "stack" IS that buffer. fused_expert_weights returns None the moment the alias is broken (a
    # Parameter object replaced by weight sync, a .data rebind, a cumem sleep) -- then we fall back to the
    # real stack rather than serve a stale weight.
    # ENGINE-ONLY, and that is load-bearing: a broken alias on the trainer can mean the distributed
    # optimizer re-pointed the param into its own buffer, where re-fusing would sever that aliasing. The
    # engine has no optimizer -- a break there is weight sync materialising a param -- so re-fusing is
    # unambiguously right. This function is installed only on the engine, so we inherit that scope for
    # free; the trainer's batched path keeps torch.stack.
    w1 = w2 = None
    if not getattr(self, "_ix_fw_giveup", False):
        from .moe_fused_weights import fused_expert_weights, refuse_if_synced

        w1 = fused_expert_weights(self, "linear_fc1")  # [E, 2f, h] or None
        w2 = fused_expert_weights(self, "linear_fc2")  # [E, h, f]  or None
        if w1 is None or w2 is None:
            # First forward, or the alias was broken by the weight sync that just ran. Re-fuse from the
            # CURRENT parameter values (so this can never resurrect stale bytes) and retry once.
            # refuse_if_synced (NOT fuse_module(force=True)) caps this at ONE re-fuse per weight sync: a
            # re-fuse is far more expensive than the torch.stack it replaces, so doing it per forward
            # would be a regression rather than a missed optimisation.
            if refuse_if_synced(self) is None:
                # None also means "rate-limited, try again after the next sync". Give up for good
                # only when the module genuinely cannot be fused, i.e. no fused state survived.
                if getattr(self, "_isoexec_fused_weights", None) is None:
                    self._ix_fw_giveup = True
            else:
                w1 = fused_expert_weights(self, "linear_fc1")
                w2 = fused_expert_weights(self, "linear_fc2")
        # Capture-time visibility: if this forward is the one being CUDA-graph captured, an INACTIVE
        # alias means the graph bakes a torch.stack temp the sync-boundary eager refresh can't reach.
        _log_fused_weights_state_once(w1 is not None and w2 is not None)
    if w1 is None:
        w1 = torch.stack([e.linear_fc1.weight for e in self.local_experts])  # [E, 2f, h]
    if w2 is None:
        w2 = torch.stack([e.linear_fc2.weight for e in self.local_experts])  # [E, h, f]

    out = _FusedExpertsAutograd.apply(x, w1, w2, permuted_probs, counts, E)
    return out, None


# Cap on the elements of one padded [chunk, cap, *] staging tensor in the reference. Bounds peak memory
# when the routing is skewed (`cap` is the busiest expert's row count, so it scales with SKEW, not with
# tokens) and keeps every bmm under the 2^31-element ceiling of the batch-invariant Triton bmm, which
# reads out of bounds past it.
_REF_MAX_ELEMS = 1 << 26


def _ref_forward(x, w1, w2, probs, counts, E: int):
    """Differentiable reference: ONE bmm pair over expert-padded rows. The VJP, and nothing else.

    THIS IS THE BACKWARD, SO IT HAS TO BE FAST. A python loop over the experts here -- the loop
    ``moe_batched_experts`` exists to eliminate -- is correct but swamps the forward win end to end. So
    the reference is BATCHED like the path it replaces: scatter the expert-grouped rows into
    ``[E, cap, h]``, one bmm against the stacked fc1, the glu epilogue, one bmm against fc2, gather back.
    It never runs in the forward, so it does not have to be bitwise the kernel -- only the gradient of the
    same function, to fp accuracy.

    ``cap`` needs a D2H read, which is fine only HERE: the backward is never CUDA-graph captured, and the
    forward's block map stays sync-free, which is what the capture depends on.
    """
    T, H = x.shape
    dev = x.device
    n_routed = int(counts.sum().item())
    cap = int(counts.max().item())

    # EVERY row must belong to an expert. If the counts do not account for all of them, the rows past
    # `n_routed` would be silently dropped -- and `out` would never be written for them, so it would carry
    # the garbage of an uninitialized buffer in the forward and a ZERO GRADIENT here. Fail loudly instead.
    if n_routed != T:
        raise RuntimeError(
            f"[isoexec-moe] expert counts sum to {n_routed} but got {T} permuted rows. Every row must "
            "belong to exactly one expert; the fused forward's block map assumes it too."
        )

    # No token reached any expert (T == 0 is caught upstream, so this is the all-zero-counts case).
    # The output is zeros and the gradient w.r.t. x is genuinely zero -- but it must be expressed as a
    # FUNCTION of x, or autograd raises "the differentiated Tensor at index 0 appears to not have been
    # used in the graph" rather than handing back the zero.
    if cap == 0:
        return x * 0.0

    cu = torch.cumsum(counts, 0) - counts  # first row of each expert
    idx = torch.arange(T, device=dev)
    # row -> (expert, slot within that expert). searchsorted, not repeat_interleave: the latter's
    # output size is data-dependent.
    e_of = torch.searchsorted(cu + counts, idx, right=True).clamp_(max=E - 1)
    slot = idx - cu[e_of]

    # Chunk the expert axis so one staging tensor stays bounded even under a skewed routing.
    per_expert = cap * max(H, w1.shape[1])
    step = max(1, _REF_MAX_ELEMS // max(1, per_expert))

    out = x.new_zeros(T, H)
    for s in range(0, E, step):
        e = min(s + step, E)
        sel = (e_of >= s) & (e_of < e)
        if not bool(sel.any()):
            continue
        rows = idx[sel]
        xe = x.new_zeros(e - s, cap, H).index_put((e_of[rows] - s, slot[rows]), x[rows])
        # torch.ops.aten.bmm, NOT torch.bmm. `enable_batch_invariant_mode` REBINDS the python attr
        # torch.bmm to its raw Triton function, which never records autograd -- so a `torch.bmm` here
        # would silently drop x out of the graph. Dispatching the OPERATOR routes Autograd -> the
        # (overridden, batch-invariant) CUDA kernel: gradients AND determinism.
        inter = torch.ops.aten.bmm(xe, w1[s:e].transpose(1, 2))  # [chunk, cap, 2f]
        gate, up = inter.chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate) * up
        o = torch.ops.aten.bmm(h, w2[s:e].transpose(1, 2))  # [chunk, cap, h]
        vals = o[e_of[rows] - s, slot[rows]] * probs[rows].unsqueeze(-1).to(o.dtype)
        out = out.index_put((rows,), vals)
    return out


# ======================================================================================================
# the ENGINE TABLE BINDING for `moe.expert_mlp` (schema-3), which is what the contract names
# ======================================================================================================
#
# WHY A TABLE BINDING AND NOT `install_fused_experts`. That installer rebinds
# `SequentialMLP.forward` on mcore's expert module and reads `self.local_experts`,
# `self.config.activation_func` and `self.num_local_experts` off it. The unified model has no
# `SequentialMLP`: its routed experts are `_Expert` parameter holders behind an `OpBinding` in the
# `moe.expert_mlp` slot, driven by `common/moe/layer._experts`. So the installer is UNREACHABLE, not
# disabled -- which is why no flag ever turned it on, why it has zero callers, and why its docstring
# still names `prepare_isoexec_moe`, a bridge entry point this branch deleted. Same shape as
# `install_engine_fused_norms` / `install_engine_fused_rope` before 1505751 bound those through the
# table instead of reviving them.
#
# AND, DECISIVELY: `OpBinding.impl_id` is the string `record_installs` attests. A monkeypatch that
# somehow did land would move the kernel and leave the ledger saying `batched_bmm` -- the numerics
# would change while the attestation did not, which is worse than either alone.
#
# WHOSE KERNELS THIS RUNS. All of them ours, and that is a REQUIREMENT of the binding rather than an
# accident of the process env (`kernel-ownership.md` section 1: we own the code that determines a
# rounding schedule the contract pins, unless upstream is a versioned artifact with an API-stability
# contract -- vLLM's internal `fused_moe` is neither). The three selectors are passed EXPLICITLY, so
# this binding runs the same three kernels on every deployment whatever the environment says:
#
#   block map  `moe_blockmap_kernel.fused_block_map`               (ours; integer-only, 1 launch)
#   fc1 + glu + probs  `moe_epilogue_kernel.invoke_fused_moe_fc1_glu_kernel`   (ours)
#   fc2 leaf tree      `moe_fused_leaftree.invoke_fused_moe_leaftree_kernel`   (ours -- vLLM's
#                       fused_moe_kernel VENDORED into this tree, stripped to the dense-bf16 /
#                       top_k=1 / no-bias path, with the pik leaf fold in registers)
#
# `vllm.model_executor.layers.fused_moe.fused_moe.invoke_fused_moe_triton_kernel` is NOT called on
# this path at all. What still comes from vLLM is `get_default_config` -- a dict of block sizes, not
# a kernel -- and the binding checks it against the tuple the contract pins rather than trusting it,
# so an upstream retune REFUSES (falls back to the eager twin) instead of silently moving the fp32
# accumulation order. That is exactly the failure the ownership note is about.
#
# These three are precisely the `fused_stages` the registry already declares for this impl:
# `moe.blockmap {launches: 1}`, `moe.epilogue {folded_into: fc1_gemm_epilogue,
# intermediate_materialized: False}` and `pik_leaftree_in_kernel: True`. The declaration was already
# describing this configuration; nothing about it is being renamed to fit the binding.
#
# WHAT DECLINES, AND TO WHAT. Every refusal falls back to `base["moe.expert_mlp"].fn` -- the
# reference oracle's own `expert_mlp_batched`, which is what the manifest's
# `bitwise_equal_to: batched_bmm` points at -- so a declined shape runs the twin bit for bit rather
# than a transcription of it. The predicate is host-side and shape-only (no device sync, CUDA-graph
# safe): dtype, the epilogue's own preconditions, the leaf-tree divisibility, and the pinned block
# config. It is checked once per (shape class) and logged once per reason.
# ENGAGEMENT CENSUS, for the same reason the router binding keeps one: the binding attests `fused`
# whether or not the predicate admitted the shape, because the declined path is the twin the
# manifest calls it bitwise-equal to. `served > 0` is the only evidence the fused kernels ran.
# Read by `core/enforce.SERVED_COUNTERS`.
_ENGINE_COUNTS = {"served": 0, "declined": 0, "reason": ""}
_ENGINE_DECLINED: set = set()


def engine_fused_experts_counts() -> dict:
    return dict(_ENGINE_COUNTS)


# The batch-invariant block tuple `moe.expert_mlp:fused` pins (`ops/moe/_register.py`,
# machine_assertable["block_sizes"]). BLOCK_K is the fp32 accumulation order and SPLIT_K=1 is the
# absence of a second reduction; both are numerics. BLOCK_M/N are not (M relabels which program owns
# a row, N splits output columns), so they are not compared here -- ISOEXEC_MOE_BLOCK_M is a
# documented, gate-verified lever.
_PINNED_BLOCK_K = 32


#: Memoized per geometry: `_bi_config` re-derives vLLM's config on every call and this predicate runs
#: once per MoE layer per forward. The config is a pure function of (E, N, K) plus process-fixed env,
#: which is exactly what makes it safe to cache -- if it were token-count-dependent it would be the
#: batch-variance this whole stack exists to eliminate, and `_bi_config` refuses that case anyway.
_CFG_VERDICT: dict = {}


def _engine_config_matches_contract(E: int, two_i: int, H: int, inter_dim: int) -> str | None:
    """``None`` if the resolved batch-invariant config is the one the contract pins, else why not."""
    key = (E, two_i, H, inter_dim)
    if key in _CFG_VERDICT:
        return _CFG_VERDICT[key]
    verdict = None
    for name, (n, k) in (("fc1", (two_i, H)), ("fc2", (H, inter_dim))):
        cfg = _bi_config(E, n, k)
        if int(cfg.get("BLOCK_SIZE_K", 0)) != _PINNED_BLOCK_K:
            verdict = f"{name} BLOCK_SIZE_K={cfg.get('BLOCK_SIZE_K')} != the pinned {_PINNED_BLOCK_K}"
            break
    _CFG_VERDICT[key] = verdict
    return verdict


def engine_expert_mlp_fused(eager_fn, *, default_leaves: int):
    """``moe.expert_mlp`` for the engine table: ``fused`` with ``eager_fn`` as the fallback.

    ``eager_fn`` is ``base["moe.expert_mlp"].fn``. ``default_leaves`` is the ETP=1 fc2 leaf count;
    ``shard()`` overrides it per rank through the keyword-only ``n_leaves`` seam at ETP>1
    (``runtimes/parallel.make_expert_reduce``), which is why that keyword has to survive on this
    callable -- ``_with_seam`` refuses a binding that does not expose it.

    The fallback is called with ``n_leaves`` only if it TAKES one: the production twin
    (``expert_mlp_batched``) does, and the A19 reference oracle's ``common/reference.ref_expert_mlp``
    -- the base table the CPU binding tests build on -- does not. Resolved once here rather than
    caught per call, because a ``TypeError`` raised inside a DECLINING forward would turn a
    bit-neutral fallback into a dead engine.
    """
    import inspect

    try:
        takes_leaves = "n_leaves" in inspect.signature(eager_fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - a callable with no introspectable signature
        takes_leaves = False

    def _eager(x, routing, gate_up, down, n_leaves):
        if takes_leaves:
            return eager_fn(x, routing, gate_up, down, n_leaves=n_leaves)
        return eager_fn(x, routing, gate_up, down)

    def experts(x, routing, gate_up, down, *, n_leaves: int = default_leaves):
        from ...common.moe.layer import ExpertOutputs
        from .moe_fused_permute import route_to_permuted_rows

        E, two_i, H = int(gate_up.shape[0]), int(gate_up.shape[1]), int(gate_up.shape[2])
        inter_dim = two_i // 2
        why = _engine_fused_declines(x, routing, gate_up, down, int(n_leaves), E, two_i, H, inter_dim)
        if why is not None:
            _ENGINE_COUNTS["declined"] += 1
            _ENGINE_COUNTS["reason"] = why
            if why not in _ENGINE_DECLINED:
                _ENGINE_DECLINED.add(why)
                print(f"[ISOEXEC-MOE-FUSED] engine moe.expert_mlp declines to batched_bmm: {why}", flush=True)
            return _eager(x, routing, gate_up, down, n_leaves)
        permuted, permuted_probs, counts, sorted_indices, combine_rows = route_to_permuted_rows(x, routing, E)
        rows = _fused_forward(
            permuted,
            gate_up,
            down,
            permuted_probs,
            counts,
            E,
            pik_fc2=True,
            n_leaves=int(n_leaves),
            fused_epilogue=True,
            fused_blockmap=True,
            in_kernel_leaftree=True,
        )
        _ENGINE_COUNTS["served"] += 1
        n = _ENGINE_COUNTS["served"] + _ENGINE_COUNTS["declined"]
        if n & (n - 1) == 0:  # powers of two only -- one line per decade, not per forward
            print(
                f"[ISOEXEC-MOE-FUSED] engine moe.expert_mlp served={_ENGINE_COUNTS['served']} "
                f"declined={_ENGINE_COUNTS['declined']} last_decline={_ENGINE_COUNTS['reason']!r}",
                flush=True,
            )
        return ExpertOutputs(
            rows=rows, layout="permuted", routing=routing, extra=sorted_indices, combine_rows=combine_rows
        )

    experts.__name__ = experts.__qualname__ = "engine_expert_mlp_fused"
    return experts


def _engine_fused_declines(
    x, routing, gate_up, down, n_leaves: int, E: int, two_i: int, H: int, inter_dim: int
) -> str | None:
    """Host-side, shape-only. ``None`` to run fused, else the one-line reason to run the eager twin."""
    # CLAUSE ORDER: every DEVICE-INDEPENDENT fact first, `is_cuda` after them, the live config check
    # last. Not cosmetic -- it is what makes each branch reachable from a CPU test
    # (`tests/test_engine_fused_declines_cpu.py`), and this predicate is the one piece of the binding
    # that production never exercises, so a branch no test can reach is a branch nothing checks.
    if x.dtype not in (torch.bfloat16, torch.float16):
        # `invoke_fused_moe_fc1_glu_kernel`'s compute type, and the dtype the leaf round is defined at.
        return f"x.dtype={x.dtype} is not bf16/fp16"
    if gate_up.dtype is not x.dtype or down.dtype is not x.dtype:
        return f"weight dtypes {gate_up.dtype}/{down.dtype} != x.dtype {x.dtype}"
    if two_i % 2 or down.shape != (E, H, inter_dim):
        return f"expert weight geometry gate_up{tuple(gate_up.shape)} down{tuple(down.shape)} is not [E,2I,H]/[E,H,I]"
    if n_leaves <= 0 or n_leaves & (n_leaves - 1) or n_leaves > 8:
        # moe_fused_leaftree: N_LEAVES must be a power of two <= 8.
        return f"n_leaves={n_leaves} is not a power of two <= 8"
    if inter_dim % n_leaves:
        return f"moe_intermediate shard {inter_dim} is not divisible by n_leaves={n_leaves}"
    if routing.indices.dim() != 2 or routing.probs.dtype is not torch.float32:
        # No token count in the string: `_ENGINE_DECLINED` is a set of reasons kept for the life
        # of the process, and a reason keyed on T would grow one entry per decode step.
        return f"routing indices.dim()={routing.indices.dim()} probs.dtype={routing.probs.dtype}"
    if not x.is_cuda:
        return "x is not on CUDA"
    try:
        why = _engine_config_matches_contract(E, two_i, H, inter_dim)
    except Exception as e:  # noqa: BLE001 -- VLLM_BATCH_INVARIANT off, or the config surface moved
        return f"batch-invariant config unavailable: {type(e).__name__}: {e}"
    return why
