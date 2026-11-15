"""Declare environment overrides and their runtime forwarding channels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Disposition vocabulary.
FUNCTION = "function"
DEPLOYMENT = "deployment"
DIAGNOSTIC = "diagnostic"
DEAD = "dead"

# The three forwarding channels: two Ray-actor allowlists plus ``ISOEXEC_VLLM_ENV``, a dict applied
# in-process before vLLM init.
TRAIN = "train"  # skyrl/train/utils/utils.py  (job-level runtime env; see CHANNEL_REACH)
ENGINE = "engine"  # skyrl/backends/skyrl_train/inference_engines/utils.py (engine path)
VLLM_ENV = "vllm_env"  # runtimes/vllm/vllm_patches.py ISOEXEC_VLLM_ENV

# Declare which runtime each forwarding channel reliably reaches.
CHANNEL_REACH: dict[str, frozenset[str]] = {
    TRAIN: frozenset({"trainer"}),
    ENGINE: frozenset({"engine"}),
    VLLM_ENV: frozenset({"engine"}),
}

# Validate runtime-side names at import so misspelled declarations cannot bypass checks.
SIDE_VOCABULARY: frozenset[str] = frozenset({"trainer", "engine", "both"})


@dataclass(frozen=True)
class Flag:
    """One env override."""

    name: str
    default: str
    sides: Tuple[str, ...]  # subset of {"trainer", "engine", "both"}
    selects: str
    disposition: str
    forwarded_by: Tuple[str, ...] = ()  # subset of {TRAIN, ENGINE, VLLM_ENV}
    should_forward: bool = True
    notes: str = ""
    default_dynamic: bool = False  # code default is COMPUTED, not a literal (see below)

    @property
    def is_latent_split_brain(self) -> bool:
        """True when the flag needs forwarding but no channel forwards it."""
        return self.should_forward and not self.forwarded_by

    @property
    def read_sides(self) -> frozenset:
        """Return the trainer and engine runtimes that read this flag."""
        out = set()
        for side in self.sides:
            out |= {"trainer", "engine"} if side == "both" else {side}
        return frozenset(out)

    @property
    def reached_sides(self) -> frozenset:
        """The runtimes this flag's declared channels reliably deliver to (see CHANNEL_REACH)."""
        out = set()
        for channel in self.forwarded_by:
            out |= CHANNEL_REACH.get(channel, frozenset())
        return frozenset(out)

    @property
    def unreached_sides(self) -> frozenset:
        """Sides that READ this flag but that no declared channel reaches."""
        return self.read_sides - self.reached_sides

    @property
    def _is_unreached(self) -> bool:
        return self.should_forward and bool(self.forwarded_by) and bool(self.unreached_sides)

    @property
    def is_wrong_channel_split_brain(self) -> bool:
        """Check whether a shared flag fails to reach both runtimes."""
        return self._is_unreached and len(self.read_sides) > 1

    @property
    def is_unreached_single_sided(self) -> bool:
        """Check whether a single-runtime flag fails to reach its reader."""
        return self._is_unreached and len(self.read_sides) == 1

    @property
    def has_malformed_sides(self) -> bool:
        """True when ``sides`` uses a token outside the documented vocabulary."""
        return any(s not in SIDE_VOCABULARY for s in self.sides)


# Ordered by concern rather than alphabetically, so the split-brain pairs sit together.

FLAGS: List[Flag] = [
    Flag(
        "ISOEXEC_MOE_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_MOE_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_MLA_SM90_PROFILE", "fast", ("both",),
        "MLA forward compiler arithmetic profile", FUNCTION, (TRAIN, ENGINE),
        notes="Selects FTZ and division policy; strict and fast are distinct numerical identities.",
    ),
    Flag(
        "ISOEXEC_MLA_SM90_CUDA_HOME", "", ("both",),
        "CUDA toolkit used to build MLA forward kernels (default: torch's CUDA_HOME)", FUNCTION, (TRAIN, ENGINE),
        notes="Compared conservatively: this path selects compiler binaries and headers, not just a cache.",
    ),
    Flag(
        "ISOEXEC_MLA_SM90_CUTLASS", "", ("both",),
        "CUTLASS checkout used to build MLA forward kernels (default: the one make setup installs)", FUNCTION, (TRAIN, ENGINE),
        notes="Compared conservatively: selecting another header tree can change generated numerical code.",
    ),
    Flag(
        "ISOEXEC_MLA_SM90_BUILD_DIR", "", ("both",),
        "external MLA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_MLA_SM90_BUILD_VERBOSE", "0", ("both",),
        "MLA compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GQA_SM90_CUTLASS", "", ("both",),
        "CUTLASS checkout used to build the vendored FA3 kernels (default: the one make setup installs)",
        FUNCTION, (TRAIN, ENGINE),
        notes="Compared conservatively: selecting another header tree can change generated numerical code.",
    ),
    Flag(
        "ISOEXEC_GQA_SM90_BUILD_DIR", "", ("both",),
        "external gqa_sm90 (vendored FA3) extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GQA_SM90_BUILD_VERBOSE", "0", ("both",),
        "gqa_sm90 compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_MLA_SM90_PARTIAL_BYTES", "1073741824", ("both",),
        "maximum MLA partial-tree scratch bytes", DEPLOYMENT, (TRAIN, ENGINE),
        notes="Bounds published canonical-tree nodes; changes scheduling, not the tree or its merge order.",
    ),
    Flag(
        "ISOEXEC_MLA_SM100_PARTIAL_BYTES", "2147483648", ("both",),
        "maximum MLA partial-tree scratch bytes (SM100)", DEPLOYMENT, (TRAIN, ENGINE),
        notes="Bounds published canonical-tree nodes (2080 B per row-segment slot); changes which items the "
              "plan cuts, not the tree or its merge order (the leaf's own fold of a tree equals the published "
              "combine, gated by mla_sm100's rel_combine_tree_widths). A saturated-decode cut that does not fit "
              "refuses rather than cutting less.",
    ),
    # Master switch.
    Flag(
        "ISOEXEC",
        "0",
        ("both",),
        "master IsoExec enable; gates every forwarding block",
        FUNCTION,
        (TRAIN, ENGINE),
        notes="special-cased: presence gates the whole allowlist loop",
    ),
    # VLLM_ENV channel: delivered by the ISOEXEC_VLLM_ENV dict, not by either Ray-actor allowlist.
    Flag(
        "ISOEXEC_TOPOLOGY_QUALIFYING",
        "0",
        ("both",),
        "admit the qualifying shapes runtimes/parallel.py lists for this run only (qualification harness)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Set by a qualification harness (tools/validation/run_skyrl_case.py), never by a production "
        "deployment: the gate that would prove a new parallel shape is the run that needs it admitted. "
        "Every use prints one [ISOEXEC-TOPOLOGY] QUALIFYING line naming the row and the qualifying run; a "
        "row graduates to ADMITTED / ADMITTED_SP with a TOPOLOGY_PROOFS entry only after that run passes.",
    ),
    Flag(
        "VLLM_USE_AOT_COMPILE",
        "0",
        ("engine",),
        "disable vLLM AOT compile (batch-invariant setup)",
        DEPLOYMENT,
        (VLLM_ENV,),
        notes="ISOEXEC_VLLM_ENV dict only; in-process pre-init",
    ),
    Flag(
        "VLLM_USE_V2_MODEL_RUNNER",
        "0",
        ("engine",),
        "pin vLLM's V1 GPUModelRunner, the runner every certified engagement site lives on",
        DEPLOYMENT,
        (VLLM_ENV,),
        notes="ISOEXEC_VLLM_ENV dict and runtimes/environment.resolved_environment. vLLM resolves Model "
        "Runner V2 by default for a dense attention-only architecture; V2 never reaches the "
        "Sampler.compute_logprobs full-row hook or the sample_tokens engagement check, so the engine "
        "would serve vLLM's own log-softmax.",
    ),
    Flag(
        "NCCL_ALGO",
        "",
        ("both",),
        "deterministic NCCL all-reduce (allreduce:tree) matching the trainer pin",
        FUNCTION,
        (TRAIN, VLLM_ENV),
        notes="ENGINE receives it through ISOEXEC_VLLM_ENV; the TRAINER through a direct env_vars[] assignment gated "
        "on the NCCL pin, not the allowlist loop.",
    ),
    Flag(
        "NCCL_MIN_NCHANNELS",
        "",
        ("both",),
        "NCCL min channels=1 (determinism pin)",
        FUNCTION,
        (TRAIN, VLLM_ENV),
        notes="ENGINE via ISOEXEC_VLLM_ENV; TRAINER via a direct env_vars[] assignment gated on the NCCL pin.",
    ),
    Flag(
        "NCCL_MAX_NCHANNELS",
        "",
        ("both",),
        "NCCL max channels=1 (determinism pin)",
        FUNCTION,
        (TRAIN, VLLM_ENV),
        notes="ENGINE via ISOEXEC_VLLM_ENV; TRAINER via a direct env_vars[] assignment gated on the NCCL pin.",
    ),
    # Spec / attention backend: function-half, must match on both sides.
    Flag(
        "VLLM_BATCH_INVARIANT",
        "0",
        ("both",),
        "vLLM batch-invariant kernel path",
        FUNCTION,
        (TRAIN, ENGINE, VLLM_ENV),
        notes="also hard-set to 1 in ISOEXEC_VLLM_ENV (in-process, pre-init)",
    ),
    Flag(
        "ISOEXEC_MM_TILES_DECODE_BUCKET",
        "0",
        ("both",),
        "opt-in M<1024 decode bucket in mm_tiles (occupancy fix for skinny decode GEMMs)",
        DEPLOYMENT,
        (TRAIN,),
        notes="An explicit exception to mm_tiles M-free keying; every entry is proven bit-identical to stock at every "
        "M. Requires ISOEXEC_MM_TILES=1.",
    ),
    Flag(
        "ISOEXEC_MM_SM90_FC1_GATE_UP", "0", ("engine",),
        "opt-in SM90 kernel launching a dense MLP's gate and up GEMMs together for at most 256 token rows",
        DEPLOYMENT, (ENGINE,),
        notes="Unvalidated execution candidate; default off. The SGLang binding gives the pair to "
        "ops/mm/mm_sm90 when it serves the call and keeps the bound mm for every other call. The kernel issues "
        "wgmma k16 atoms in ascending K order from a zero accumulator with no split K and rounds once to BF16, "
        "the arithmetic of the Triton kernel; the recorded mm identity stays that kernel's. Bitwise and "
        "performance qualification are required before enabling by default.",
    ),
    Flag(
        "ISOEXEC_MM_CUBLASLT",
        "0",
        ("both",),
        "pinned non-split-K cuBLASLt dense GEMM (signature-moving; bf16 5 shapes / 6 sites)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Not bit-equal to Triton by contract, so a flip requires a gate re-freeze. Installs at the one site "
        "both runtimes call, after mm_tiles; the fp32 router/lm_head and the N=1 gate stay Triton, and a failed "
        "init self-check falls through to Triton permanently.",
    ),
    Flag(
        "ISOEXEC_MM_SM100",
        "0",
        ("both",),
        "the Blackwell tcgen05 segment-tree dense GEMM (signature-moving; sm100 only)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Not bit-equal to Triton or to cuBLASLt by contract (tcgen05 accumulation and the fixed per-weight "
        "K split move the bits by design), so a flip requires a gate re-freeze and both sides must agree on it. "
        "The binding record is the impl id and ops/mm/mm_sm100/segments.json's digest "
        "(ops/mm/mm_sm100/integration.py::record).",
    ),
    Flag(
        "ISOEXEC_MODEL_PATH",
        "",
        ("both",),
        "the model path that labels the dense-GEMM coverage report",
        DIAGNOSTIC,
        (TRAIN,),
        notes="Names the model the process is already running in the shape-table coverage report. The census "
        "itself is registered from the constructed model (mm_shapes.set_live_context); this selects nothing "
        "and cannot move a bit.",
    ),
    Flag(
        "ISOEXEC_MM_FWD_ONLY",
        "0",
        ("trainer",),
        "scope the batch-invariant mm/addmm override to the FORWARD (backward -> cuBLAS)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Backward-only and therefore bitwise-neutral by construction: the predicate returns Triton unless a "
        "backward graph task is executing on this thread, which no forward is. Checkpoint recompute forwards "
        "are explicitly re-pinned to Triton, since they must match the original forward bitwise and the live "
        "gate cannot see them. Fails closed -- no hook means no scoping.",
    ),
    Flag(
        "ISOEXEC_MM_FWD_ONLY_BMM",
        "0",
        ("trainer",),
        "bmm half: scope the batch-invariant aten::bmm override to the FORWARD",
        DEPLOYMENT,
        (TRAIN,),
        notes="The bmm half of ISOEXEC_MM_FWD_ONLY, kept independent because the two install on different "
        "Libraries at different moments. Same backward-only discriminator and recompute re-entry hook, so "
        "bitwise-neutral by construction; a failed post-install verification de-registers and leaves vLLM "
        "unscoped bmm in place.",
    ),
    # GDN.
    Flag("ISOEXEC_GDN", "0", ("both",), "GDN engine patch (IsoExec installs no trainer-side fla shim)", FUNCTION, (TRAIN,)),
    Flag(
        "ISOEXEC_GDN_KERNEL",
        "recurrent",
        ("both",),
        "delta-rule kernel: chunk|cpr|recurrent (MUST agree)",
        FUNCTION,
        (TRAIN,),
        notes="Default and vocabulary are core/gdn_kernel_env's, which both the declaration site (models/qwen3_5) "
        "and the executing sites (ops/gdn/shared/gdn_ops) now parse through. 'chunk' was the executing default while no "
        "model declares a chunk composition, so unset named a function the process did not run.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_DECODE_ORDER", "0", ("engine",),
        "opt-in R1 request-owned decode grid order: sequences whose token completes its chunk run first",
        DEPLOYMENT, (ENGINE,),
        notes="Unvalidated execution candidate; default off. The SGLang binding builds one lane order per decode "
        "step from the first GDN layer's positions and every GDN layer's launch uses it. It selects which CTA "
        "evaluates a sequence; no floating operation or its order changes. Bitwise and performance "
        "qualification are required before enabling by default.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_LATE_STATE_LOAD", "0", ("engine",),
        "opt-in R1 request-owned decode state fragment loads immediately before their MMA chain",
        DEPLOYMENT, (ENGINE,),
        notes="Unvalidated execution candidate; default off. Only split=1 request-owned state with an internally "
        "allocated independent output and non-overlapping writable/readonly buffer spans can select it. "
        "Other inputs retain early state loads. The per-value-tile MMA order and every floating operation "
        "are unchanged; bitwise and performance qualification are required before enabling by default.",
    ),
    Flag(
        "ISOEXEC_GDN_TRAINER_KERNEL",
        "",
        ("trainer",),
        "override trainer delta-rule kernel only (ablation)",
        FUNCTION,
        (TRAIN,),
        notes="Not an IsoExec configuration: the contract pins ONE gdn.core kernel for all four sites, so a build "
        "refuses when this asks for a trainer/engine split. Same vocabulary, same parser.",
    ),
    Flag(
        "ISOEXEC_GDN_NATIVE_KERNELS",
        "0",
        ("both",),
        "vLLM native fused GDN kernels on both runtimes",
        FUNCTION,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_NATIVE_STATE",
        "0",
        ("engine",),
        "GDN state in vLLM mamba kv_cache (forces fp32 cache)",
        FUNCTION,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_CHUNKED_PREFILL",
        "0",
        ("engine",),
        "GDN continuation-chunk resume from carried state",
        FUNCTION,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_NATIVE_CONV",
        "0",
        ("both",),
        "cpr: native conv fn/update pair (MUST agree)",
        FUNCTION,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_MATCHED_PREP_FUSED_GATE",
        "1",
        ("both",),
        "byte-exact native_matched_prep elementwise fusion with size-gated exact L2 chain",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Default ON. Strict CUDA shape/dtype/layout admission; OFF restores the canonical eager expression. The "
        "L2 candidate keeps torch.sum itself so the pinned fp32 reduction association cannot change.",
    ),
    Flag(
        "ISOEXEC_GDN_ANALYTIC_CONV_BWD",
        "0",
        ("trainer",),
        "packed analytic native-conv VJP (backward-only, default OFF pending live proof)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_GDN_CONV_BWD_ROWS",
        "8192",
        ("trainer",),
        "analytic native-conv VJP row chunk size (backward-only)",
        DIAGNOSTIC,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_GDN_CPR_FUSED_SCATTER",
        "1",
        ("engine",),
        "one-launch open-chunk buffer scatter (data movement)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_CPR_FUSED_ROWS",
        "1",
        ("engine",),
        "one-launch slot->row resolution, both widths (integer index movement)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Integer index arithmetic only -- clamp, gather, width cast -- so there is nothing to round. OFF "
        "restores the ATen chain, bit-identical.",
    ),
    Flag(
        "ISOEXEC_SAMPLER_TEMP_SKIP",
        "1",
        ("engine",),
        "skip unit-temperature scaling in vLLM V1 and qualified SGLang samplers",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="vLLM uses its host temperature mirror and periodic device drift probe. SGLang additionally "
        "requires its native logits sanitizer to be enabled already, a successful startup FP32 device "
        "division check, and versioned host-tracked unit-temperature metadata. Raw division may quiet "
        "signaling NaNs, so identity is not claimed for arbitrary FP32 bit patterns. Missing SGLang hooks "
        "or metadata retain the original division; this flag never enables the sanitizer.",
    ),
    Flag(
        "ISOEXEC_GDN_FUSED_SPLIT",
        "1",
        ("engine",),
        "one-launch q/k/v + alpha/beta materialisation for the GDN native core (byte movement)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="One Triton kernel writes the five contiguous outputs the ATen chain produced in five launches. No "
        "float arithmetic at all -- masked load, masked store, source dtype -- so the proof is byte equality, "
        "not an allclose. OFF restores the ATen chain, bit-identical.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_MIN_PAGES",
        "0",
        ("engine",),
        "minimal vLLM mamba pages under cpr (private pools carry the state)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Engine memory only, moves no bits: cpr never reads vLLM GDN state pages (it uses them as a "
        "slot-id source), so they shrink and the freed KV pool returns to attention. Scoped to cpr "
        "without native state; recurrent and native-state keep full pages.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_APC",
        "0",
        ("engine",),
        "prefix caching under cpr via the boundary-state store",
        FUNCTION,
        (TRAIN, ENGINE),
        notes="Engine-only but FUNCTION-half: it changes which tokens the GDN layers scan for a request. Requires "
        "ISOEXEC_GDN_CHUNKED_PREFILL=1 and cpr. A mode, not a boolean: 1 is in-process admission "
        "and is refused unless world_size==1; 2/shm/shared uses a shared membership index and works at any "
        "topology.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_APC_MB",
        "1024",
        ("engine",),
        "device-memory ceiling for the CPR-APC boundary-state store",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Capacity only: an eviction costs a cache hit, never a wrong resume, because the admission clamp reads "
        "the store itself. In shared-index mode the store refuses new checkpoints when full rather than "
        "evicting, since the mirror must never advertise an entry a worker dropped.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_SLEEP",
        "0",
        ("engine",),
        "CPR state arena is DISCARDED at engine sleep and re-created at wake",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Engine memory and time only: the arena contents are dead across a generate/train/generate boundary, "
        "and the wake path zeroes the arena and resets every row map so the pool equals a fresh build. It "
        "removes the D2H backup and H2D restore of that dead state and holds the arena released through the "
        "weight-broadcast window.",
    ),
    Flag(
        "ISOEXEC_GDN_PIN_CONFIGS",
        "1",
        ("both",),
        "pin every autotuned FLA kernel to configs[0], identically in every process -- ON, and "
        "CORRECTNESS MACHINERY, not a tuning knob",
        FUNCTION,
        (TRAIN,),
        notes="Correctness machinery, not a tuning knob. The OFF path hands the kernel back to the Triton autotuner, "
        "which can select a racy config that returns different results run to run on identical inputs; "
        "autotuning is also per-process, so trainer and engine can land on different configs and therefore "
        "different reduction orders. Set 0 only to reproduce an unpinned baseline, never on a gate run.",
    ),
    Flag(
        "ISOEXEC_GDN_CONFIG_INDEX",
        "0",
        ("both",),
        "which entry of each kernel's own config list PIN_CONFIGS pins",
        FUNCTION,
        (TRAIN,),
        notes="Only for bisecting a bad config on a new stack; it MUST match on trainer and engine or the two pin "
        "different reduction orders.",
    ),
    Flag(
        "ISOEXEC_GDN_FLA_BACKWARD",
        "0",
        ("trainer",),
        "FLA fused Triton VJP (backward is free)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Trainer-only; the backward carries no batch-invariance contract.",
    ),
    Flag(
        "ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR",
        "",
        ("trainer",),
        "directory for on-disk full-distribution comparison evidence (rows, keys, refusals)",
        DIAGNOSTIC,
        (TRAIN,),
        notes="Trainer-only; read by integrations/skyrl/evidence.py. Empty disables recording. It selects nothing "
        "and cannot move a bit: the comparison outcome is identical with or without it.",
    ),
    Flag(
        "FLA_TILELANG",
        "1",
        ("trainer",),
        "FLA TileLang backend (0 on B200; arch-specific)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Forwarded by a direct env_vars[] assignment in the megatron branch rather than the allowlist loop. "
        "Arch-scoped.",
    ),
    # MoE flags that affect numerical agreement between runtimes.
    Flag(
        "ISOEXEC_MOE_PERMUTE_SORT",
        "0",
        ("engine",),
        "counting-sort permute index build, decoupled from the fused-router flag",
        DEPLOYMENT,
        (TRAIN,),
        notes="Selects the same counting-sort index build ISOEXEC_MOE_ROUTER_O2 gates, without also asking for "
        "the fused router, so it serves routers the O2 guard declines. Score-function-agnostic: a counting sort "
        "over a boolean map plus a gather, no arithmetic. EP=1 only, since at EP>1 the counting sort would "
        "leave the tail uninitialised.",
    ),
    Flag(
        "ISOEXEC_MOE_ROUTER_O2",
        "0",
        ("engine",),
        "fused router + permute-sort (engine-only, bitwise)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_MOE_COMBINE_SORT",
        "0",
        ("engine",),
        "stable counting-sort combine (integer permutation)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_MOE_COMBINE_SORT_BLOCK_P",
        "1024",
        ("engine",),
        "combine-sort tile knob (occupancy)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_MOE_COMBINE_SORT_WARPS",
        "4",
        ("engine",),
        "combine-sort warp knob (occupancy)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_MOE_COMBINE_SORT_MAX_WORK",
        "33554432",
        ("engine",),
        "combine-sort work cap (occupancy)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_MOE_COMBINE_BLOCK_H",
        "512",
        ("engine",),
        "combine tile H (reduction-free, neutral)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag("ISOEXEC_MOE_COMBINE_WARPS", "4", ("engine",), "combine warps (neutral)", DEPLOYMENT, (TRAIN,)),
    Flag(
        "ISOEXEC_MOE_COMBINE_FOLD_ROUND",
        "0",
        ("trainer",),
        "fold the pik alltoall combine's trailing bf16 round into the fused combine's store "
        "(BYTE-IDENTICAL: one RTNE of the same fp32 accumulator, moved from a [T,H] tensor into a "
        "register; default OFF pending GPU proof)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Not an arithmetic change: the accumulate dtype stays keyed on the row dtype, the sum still runs in "
        "fp32 with no intermediate rounding, and there is still exactly one round-to-nearest-even -- it just "
        "happens in a register instead of through a [T,H] fp32 tensor. Any other dtype pair raises rather than "
        "accepting a second rounding schedule. Fail-closed: the request only goes to a binding that publishes "
        "support, and the caller own cast is kept unconditionally.",
    ),
    Flag(
        "ISOEXEC_MOE_PACKED_EXPERTS",
        "1",
        ("both",),
        "the unified MoE layer's expert parameters are slices of one packed [E,2I,H] / [E,H,I] buffer, "
        "so the per-forward gate_up/down stack is a free alias instead of a full copy",
        DEPLOYMENT,
        (TRAIN,),
        notes="Not a cache: there is exactly ONE copy of the bytes, because each parameter's .data IS a slice of "
        "the buffer, so the 'stack' cannot go stale relative to the parameters. Bitwise-neutral by construction "
        "-- same layout, same values, same kernels, and under grad the backward hands each parameter the slice "
        "cat/stack would have. Off restores the exact torch.stack expression. Packing is REFUSED unless every "
        "expert parameter privately owns its whole storage, so a DDP / distributed-optimizer / FSDP bucket is "
        "never severed (A41); a break is observed by the param_storage mutation epoch and falls back to "
        "torch.stack, and a re-pack is licensed once per weight sync. See ops/moe/shared/packed_experts.py.",
    ),
    Flag(
        "ISOEXEC_MM_TILES",
        "0",
        ("both",),
        "shape-keyed decode GEMM re-tiling (neutral by construction)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    # pik / collectives.
    Flag("ISOEXEC_PIK", "0", ("both",), "pik TP/EP-invariant row-parallel reduction", FUNCTION, (TRAIN, ENGINE)),
    Flag(
        "ISOEXEC_PIK_SELFCHECK",
        "0",
        ("both",),
        "force the pik arch self-check before enabling the row-parallel reduction",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="The check refuses to enable pik on a GPU where a GEMM tiling knob moves the bits of "
        "a non-split-K K-reduction, i.e. where pik's TP-invariance premise does not hold.",
    ),
    Flag(
        "ISOEXEC_AUTOFUSE_DECOMP",
        "0",
        ("both",),
        "offer the bitwise decomposition table to compiled-region rewriting",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Rollout knob, not a safety one: the region fingerprint makes a with/without "
        "mismatch resolve to eager rather than mis-serve.",
    ),
    Flag(
        "ISOEXEC_TRAINER_SP",
        "0",
        ("trainer",),
        "Megatron sequence parallelism in the IsoExec trainer (pik tree_reduce_scatter combine)",
        FUNCTION,
        (TRAIN,),
        notes="Read in the policy Ray actor at three gates that must agree: the worker keeps sequence_parallel on "
        "instead of the IsoExec force-off and refuses without ISOEXEC_PIK=1, pik routes SP row-parallel "
        "layers through its tree reduce-scatter instead of the native NCCL reduce-scatter (which would silently "
        "break TP-invariance), and the norm shim lifts the SP refusal.",
    ),
    Flag(
        "ISOEXEC_PIK_LEAVES",
        "8",
        ("both",),
        "leaf-tree fan-out G (contract constant, MUST match)",
        FUNCTION,
        (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_PIK_LEAF_DTYPE",
        "bf16",
        ("both",),
        "leaf dtype (contract constant, MUST match)",
        FUNCTION,
        (TRAIN, ENGINE),
        notes="A contract constant that must match on both runtimes. It is not a tuning knob: leaf dtype changes the "
        "policy function, so logprobs from a bf16-leaf run and an fp32-leaf run are different numbers and the "
        "two are not comparable.",
    ),
    Flag(
        "ISOEXEC_PIK_P2P",
        "1",
        ("both",),
        "symmetric-memory P2P vs NCCL transport (bitwise-equal)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Selects the engine transport on architectures that admit P2P (sm90); the trainer is always NCCL. "
        "sm100 is NCCL-only by arch policy (pik_tp_invariant.NCCL_ONLY_ARCHS): unset or 0 is NCCL there, and an "
        "explicit 1 is refused.",
    ),
    Flag(
        "ISOEXEC_PIK_ONESHOT_MB",
        "2",
        ("both",),
        "one-shot/two-shot crossover MiB (both paths equal)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_PIK_BATCHED_LEAVES",
        "0",
        ("both",),
        "ONE cuBLASLt strided-batch call over all m leaves for the m>=2 small-M row-parallel sites",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="One strided-batch cuBLASLt call over all m leaves plus the shipped tree fold, with one pinned non- "
        "split-K algorithm per (leaf_k, N, lda, ldb, m); the key excludes M so a single kernel serves every "
        "batch size. Bitwise-equal to the sequential path, which admission enforces.",
    ),
    Flag(
        "ISOEXEC_PIK_BATCHED_LEAVES_MAX_M",
        "256",
        ("both",),
        "M-gate for the batched-leaves path: above it the sequential cuBLASLt loop stays in charge",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="A pure perf knob: the two paths are bitwise-equal by admission, so crossing the threshold cannot move "
        "a bit.",
    ),
    Flag(
        "ISOEXEC_NATIVE_NORM_MEMO",
        "0",
        ("both",),
        "memoize the DEVICE-derived half of torch _native's RMSNorm admission predicate",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Host-time only. It memoizes the two device-property lookups inside torch _fused_rms_norm admission "
        "predicate, which depend on nothing but the device index, by rebinding the module globals the predicate "
        "resolves through -- no re-registration and no change to the kernel that runs.",
    ),
    Flag(
        "ISOEXEC_ROPE_SM90_MAX_POSITIONS",
        "262144",
        ("both",),
        "rope_sm90 cos/sin table capacity (positions beyond it are a device assert)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Capacity only: a row's bits are the same for every capacity that contains its position.",
    ),
    Flag(
        "ISOEXEC_ROPE_SM100_MAX_POSITIONS",
        "262144",
        ("both",),
        "rope_sm100 cos/sin table capacity (positions beyond it are a device assert)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Capacity only: the table kernel computes each row from its own position, so a row's bits are the "
        "same for every capacity that contains its position.",
    ),
    Flag(
        "ISOEXEC_ROPE_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_ROPE_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_NORMS_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_NORMS_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_CONV_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_CONV_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_LOGPROBS_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_LOGPROBS_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_GDN_CPR_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_GDN_CPR_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_MM_SM90_BUILD_DIR", "", ("both",),
        "external CUDA extension build cache", DEPLOYMENT, (TRAIN, ENGINE),
        default_dynamic=True,
        notes="Path only; kernel sources, compiler flags and arithmetic are unchanged.",
    ),
    Flag(
        "ISOEXEC_MM_SM90_BUILD_VERBOSE", "0", ("both",),
        "CUDA extension compiler log verbosity", DIAGNOSTIC, (TRAIN, ENGINE),
    ),
    Flag(
        "ISOEXEC_PIK_FASTLAUNCH",
        "0",
        ("both",),
        "memoize Triton's per-call launch derivation for pik's PINNED kernels (host-time only)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Host-time only: it memoizes what Triton re-derives on every launch (specialization binder, cache key, "
        "grid callable), all of which are constant for a pinned kernel at a fixed shape class, which pik "
        "kernels are by construction.",
    ),
    Flag(
        "ISOEXEC_PIK_FUSED_BARRIER",
        "0",
        ("both",),
        "fold pik's symmetric-memory barriers INTO the tree all-reduce kernel: 1 launch per site",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="The reduction core is shared with the unfused template. Admission is per communicator/device, "
        "world, wire/root dtype, branch, BLOCK, vec and tail class, with a live-word comparison on two grids. "
        "CUDA occupancy must cover the bounded grid on every rank; larger grids retain the reference path. "
        "Both branches acknowledge peer-read completion, including odd-call graph replays.",
    ),
    Flag(
        "ISOEXEC_PIK_FUSED_PERSISTENT",
        "0",
        ("both",),
        "experimental grid-strided PIK tree all-reduce with at most 36 resident CTAs",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Requires ISOEXEC_PIK_FUSED_BARRIER=1 and group agreement. The original per-element tree is "
        "called over disjoint integer tile offsets; each CTA handshakes only before and after its full loop. "
        "System-scope release/acquire flags have one writer per source-rank/CTA/region. Admission checks "
        "live words at two physical grid sizes and queries actual CUDA occupancy. Default off pending "
        "GPU bitwise, liveness and timing validation.",
    ),
    Flag(
        "ISOEXEC_PIK_AR_VEC",
        "4",
        ("both",),
        "element-to-thread layout of the p2p reduce kernel: vec CONTIGUOUS elements per thread",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="The layout moves which thread computes an element and nothing else: the element set, each element load "
        "sources, the tree association and the single rounding are unchanged. Each (process-group identity, device, "
        "world, wire, root, branch, vec, count == 1, count % 16) re-proves the layout against vec=1; lengths with "
        "the same compiled specialization reuse that result. Contiguous elements per thread is what "
        "lets Triton emit 128-bit accesses.",
    ),
    Flag(
        "ISOEXEC_MOE_EP_P2P", "1", ("engine",),
        "read FP32 expert terms from symmetric peer buffers before the unchanged combine",
        DEPLOYMENT, (ENGINE,),
        notes="Only identical ordered TP/EP groups on one NVLink host and CUDA inference. "
        "T/bound <= 8192 for EP4/H2048/top-k8 (256 MiB BF16 buffer); otherwise <= 1024. "
        "Retains the existing NCCL path otherwise. Expert arithmetic, FP32 terms and ascending-expert fold are unchanged.",
    ),
    Flag(
        "ISOEXEC_SGLANG_FUSE_ADD_RMS", "1", ("engine",),
        "combine the authored BF16 residual add with the same SM90 RMSNorm recipe",
        DEPLOYMENT, (ENGINE,),
        notes="SGLang only, supported BF16 width 2048/5120 and exact sm90_rms_v1 binding. "
        "Retains original parameter names and both fresh outputs. Grad-enabled calls keep the separate "
        "add/norm operations and their original adjoints. Width 5120 with at most two rows retains "
        "the separate operations because the measured fused form did not improve the EOS tail.",
    ),
    Flag(
        "ISOEXEC_SGLANG_BYTE_GATHER", "1", ("engine",),
        "read embedding owners and vocab columns from symmetric SM90 peer buffers",
        DEPLOYMENT, (ENGINE,),
        notes="SGLang TP4, one host, bounded local bytes and a group-agreed allocation before capture. "
        "Results own their storage; a trailing barrier finishes every peer read before reuse. "
        "Vocab may store the same BF16-to-FP32 conversion directly; other runtimes retain their existing paths.",
    ),
    Flag(
        "ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY", "1", ("engine",),
        "use available KV bytes to retain native request capacity with CPR request state",
        DEPLOYMENT, (ENGINE,),
        notes="SGLang PP1 automatic mamba sizing only. Charges every CPR slot/work byte, preserves the total "
        "GPU budget, and retains the original result when the remaining KV pool cannot fit the context, "
        "prefill and request-token constraints. Set 0 to retain the prior mamba/KV partition.",
    ),
    Flag(
        "ISOEXEC_SGLANG_GDN_REQUEST_STATE", "1", ("engine",),
        "keep SM90 CPR open-chunk work buffers by SGLang request row",
        DEPLOYMENT, (ENGINE,),
        notes="Selects the engine state representation. Both representations retain the same GDN recipe; "
        "record the selection with the other kernel and state-layout switches.",
    ),
    Flag(
        "ISOEXEC_SGLANG_FAULT", "", ("engine",),
        "negative check that deliberately corrupts an applied weight byte",
        FUNCTION, (ENGINE,),
        notes="Unset in normal execution. Nonempty fault injection must be visible in the numerical "
        "configuration because it can change applied model parameters.",
    ),
    Flag(
        "ISOEXEC_PIK_FUSED_ROOT_CAST",
        "1",
        ("both",),
        "round the tree ROOT to bf16 in the reduce kernel's store instead of a separate cast kernel",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Deliberately separate from ISOEXEC_PIK_FUSED_BARRIER: fusion is bit-neutral, this MOVES a "
        "rounding point, so it is a different claim with a different proof. Legal because the root, unlike an "
        "internal node, is the same node at every TP size, so rounding it cannot make the expression TP- "
        "dependent. Applied only where the round is provably the next operation -- no bias, FP32 partial, BF16 "
        "output -- including FP32 subtrees of BF16 leaves. P2P admission is per communicator/device/kernel "
        "specialization, not every numel. Both row-parallel twins carry the same guard.",
    ),
    Flag(
        "ISOEXEC_NCCL_PIN",
        "1",
        ("both",),
        "NCCL algo/channel composition; trainer=FUNCTION, engine=DEPLOYMENT",
        FUNCTION,
        (TRAIN, ENGINE),
        notes="Per-entry split: the trainer selection is FUNCTION because backward reductions reassociate, the engine "
        "side is neutral. The runtime effect is trainer-side, but both runtimes build the same complete "
        "manifest, so the trainer intent must also reach the engine actor and each nested engine worker.",
    ),
    Flag(
        "ISOEXEC_NCCL_MAX_NCHANNELS",
        "",
        ("trainer",),
        "trainer NCCL channel CAP when the pin is off (perf/memory trade)",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Read in the driver to set NCCL_MAX_NCHANNELS in the trainer ray runtime env, and it must additionally "
        "reach both runtimes because each independently derives the same complete manifest, including trainer "
        "sites. Only meaningful when ISOEXEC_NCCL_PIN=0. Memory is essentially linear in channels, while "
        "latency saturates long before memory does.",
    ),
    Flag(
        "ISOEXEC_ENGINE_NCCL_UNPIN",
        "0",
        ("engine",),
        "unpin engine NCCL (proven neutral, -16% generate)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_ENGINE_NCCL_MAX_NCHANNELS",
        "8",
        ("engine",),
        "channel CEILING for the engine unpin (empty = fully unpinned ~24ch)",
        DEPLOYMENT,
        (TRAIN,),
        notes="A fully unpinned engine NCCL holds a large block of non-sleepable buffers through the whole training "
        "window; a channel ceiling keeps most of the latency win at a fraction of that memory. Bitwise-neutral "
        "for the same reason the unpin is: pik owns the invariant reduction. Set empty to restore the full "
        "unpin.",
    ),
    Flag(
        "ISOEXEC_MOE_AFTER_FC2_OWNER",
        "0",
        ("engine",),
        "owner combine with routing weights applied after the fixed FC2 tree",
        DEPLOYMENT,
        (TRAIN, ENGINE, VLLM_ENV),
        notes="Opt-in SM90 owner composition preserving the BF16 FC2 root, BF16 routing "
        "multiply, ascending-expert FP32 fold and final BF16 round. Unsupported shapes "
        "retain the existing combine path; training backward is unchanged.",
    ),
    Flag(
        "ISOEXEC_MOE_AFTER_FC2_GATHER",
        "0",
        ("both",),
        "gather FC1 inputs directly for no-grad experts weighted after FC2",
        DEPLOYMENT,
        (TRAIN, ENGINE, VLLM_ENV),
        notes="Opt-in SM90 gathered FC1 omits the probability multiply when weights belong "
        "after FC2, preserving rounded SiLU and up-product operations. Existing geometry "
        "admission and fallback remain; grad-enabled expert execution is unchanged.",
    ),
    # Parallelism topology / resharding.
    # Engine-arg policy: proven bitwise-safe, hence deployment-half.
    Flag(
        "ISOEXEC_MOE_PIK_OWNER_COMBINE",
        "0",
        ("engine",),
        "owner-computes MoE combine (token-slice owner does tree+topk-sum, all-gather bf16 finals)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Bit-identical to the all-reduce combine -- only the executing rank changes: same peer partials, same "
        "pik tree order, same ascending-expert fp32 k-sum, same single bf16 round. NO PRODUCTION CALLER TODAY: it "
        "reached the unified host through the engine's operator table, which the engines no longer assemble (they "
        "build an isoexec.nn model whose mixture resolves moe.combine through the family facade and installs its own "
        "EP wrappers). The kernel and this switch stay until a component-tier caller binds it; setting the flag "
        "changes nothing on either engine.",
    ),
    Flag(
        "ISOEXEC_MOE_SHARED_OWNER_FUSION",
        "0",
        ("engine",),
        "exact shared+routed owner composition: one exchange and one output barrier",
        DEPLOYMENT,
        (TRAIN,),
        notes="Requires ISOEXEC_MOE_PIK_OWNER_COMBINE=1. One owner composition replaces the separate shared "
        "reduction, shared gate launch, routed owner exchange and final add, while preserving the shared tree, "
        "its bf16 root round, the ascending-k sum and the single final round. On the unified host the owner "
        "combine has no routed-only form (schema 3's fp32 fold and the residual cast are one rounding schedule), "
        "so with this OFF and a shared expert present the engine runs the in-place trees. Each live geometry is "
        "admitted by a bit-pattern comparison with a group-wide verdict before use; the trainer is unchanged.",
    ),
    Flag(
        "ISOEXEC_PIK_FUSED_OWNER_COMBINE",
        "0",
        ("engine",),
        "fold the owner-combine's two symm-mem barriers INTO its push kernel: 1 launch",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="The owner combine stages, barriers, pushes and barriers itself rather than entering pik generic path, "
        "so ISOEXEC_PIK_FUSED_BARRIER cannot reach it; this folds those two barriers into the push kernel. "
        "Bitwise-equal by admission, and enablement must be uniform across ranks or the differing launch "
        "structures hang instead of slowing down.",
    ),
    Flag(
        "ISOEXEC_PIK_FUSED_OWNER_MAX_BLOCKS",
        "8",
        ("engine",),
        "grid gate for the fused owner-combine: above this many blocks, fusion is refused",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Not a tuning knob but the measured crossover between the per-block in-kernel barrier and the device- "
        "wide barrier pair. Both paths are bitwise-equal by admission, so moving it cannot move a bit; raising "
        "it without a measurement re-arms a known regression.",
    ),
    Flag(
        "ISOEXEC_MOE_OC_ROWS32",
        "1",
        ("engine",),
        "owner-combine my_rows as an int32 VIEW of the counting sort's [T,k] output",
        DEPLOYMENT,
        (TRAIN,),
        notes="An integer-only view of the counting sort output, so it is bit-free by construction; it removes the "
        "separate rows-build launches from the owner-combine preamble.",
    ),
    Flag(
        "ISOEXEC_MOE_OC_WIRE_STAGE",
        "1",
        ("engine",),
        "fc2 leaf-tree stores the owner-combine wire bytes straight into symm staging",
        DEPLOYMENT,
        (TRAIN,),
        notes="The fc2 leaf tree stores the owner-combine wire bytes straight into symmetric staging instead of "
        "producing them and copying them in. Refusals are named rather than silent, and a corrupted-wire "
        "control is part of the battery.",
    ),
    Flag(
        "ISOEXEC_MOE_PIK_BF16_WIRE",
        "1",
        ("engine",),
        "MoE pik combine ships bf16 leaves on the wire, FP32 root (m_leaves==1 only)",
        DEPLOYMENT,
        (TRAIN,),
        notes="Bit-identical by construction plus a composition battery (tree, then top-k sum, then round). The root "
        "stays fp32 because the downstream fixed-order sum dtype follows its input, so a bf16 root would change "
        "it. A first-call losslessness self-check falls back permanently; fires only when world == G.",
    ),
    # Trainer-only MLA backward tuning and optional implementation switches.
    Flag(
        "ISOEXEC_GDN_PADDED_DECODE",
        "0",
        ("engine",),
        "run the GDN chunk kernel over the FULL C rows of every open-chunk buffer on a static cu "
        "grid, instead of ragged per-slot fills",
        DEPLOYMENT,
        (TRAIN,),
        notes="Bitwise-neutral by the proven prefix-invariance property -- rows past the fill are stale buffer "
        "content and rows below it cannot see them -- so DEPLOYMENT, not FUNCTION. It costs roughly twice the "
        "GDN decode FLOPs and buys fully static decode shapes, the prerequisite for CUDA-graph capture, which "
        "is why it stays off rather than being deleted.",
    ),
    Flag(
        "ISOEXEC_GDN_SLOT_MAP_SIZE",
        "65536",
        ("engine",),
        "minimum GDN slot->buffer map reservation (512 KiB/layer at the default)",
        DEPLOYMENT,
        (TRAIN,),
        notes="vLLM finalizes this reservation against resolved KV block count plus one null-padding entry, "
        "after memory profiling and before capture. The registered map then keeps its address for every "
        "replay; a larger block space requires rebuilding the engine.",
    ),
    Flag(
        "ISOEXEC_GDN_GROUP_ALIAS",
        "1",
        ("engine",),
        "alias every GDN layer's metadata to the canonical mamba KV-cache group (one slot-id space)",
        DEPLOYMENT,
        (TRAIN,),
        notes="A correctness mechanism, not a knob. ENGINE_ATTN_SKIP_GDN changes vLLM grouping heuristic and can "
        "split the GDN layers across several mamba KV-cache groups with separate block tables; without the "
        "alias the layers disagree on state slot ids and decode folds the unmapped ones onto null row 0. 0 "
        'refuses a multi-group geometry loudly; "unsafe" is the diagnostic repro arm.',
    ),
    # Declare actor-read flags here; launcher exports alone do not reach every worker.
    Flag(
        "ISOEXEC_PIK_AR_CROSSOVER",
        "legacy",
        ("both",),
        "which one-shot/two-shot crossover pik's all-reduce uses: legacy | arch | calibrate",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Read on both sides and raises on an unknown value, so an unforwarded export would leave the two "
        "runtimes on different crossovers -- a different branch of the same tree, but the arm would be "
        "measuring a split.",
    ),
    # Engine-side and both-side flags read in the vLLM actor or its worker subprocess.
    Flag(
        "ISOEXEC_GDN_CPR_HOST_META",
        "1",
        ("engine",),
        "host-built GDN chunk metadata instead of the vendored prepare_chunk_indices/offsets",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Bitwise-neutral by assertion rather than assumption -- the two paths produce equal tensors -- so it "
        "can only move time.",
    ),
    Flag(
        "ISOEXEC_GDN_SEQ_META_CACHE",
        "1",
        ("both",),
        "memoize the per-forward GDN sequence metadata (lens / cu clone / chunked cu / state "
        "indices) instead of rebuilding it in every GDN layer",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="A pure host-side memo of pure functions of cu_seqlens, keyed on the object identity plus its version "
        "counter with a strong reference held, so an identity match implies the same unmutated object and there "
        "is no value comparison to get wrong. It issues no device op a rebuild would not, so it can only move "
        "time.",
    ),
    Flag(
        "ISOEXEC_PACKED_META_CACHE",
        "1",
        ("both",),
        "memoize the packed-sequence HOST READS (cu_seqlens .tolist()/.cpu()) per forward instead " "of once per layer",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="Memoizes the host reads of a packed thd forward -- the cu_seqlens .tolist() / .cpu() calls that each "
        "land in pageable host memory and therefore block -- once per forward instead of once per layer. Host- "
        "side only: no device op changes.",
    ),
    Flag(
        "ISOEXEC_AUTOFUSE_FAST_CFG",
        "0",
        ("both",),
        "build a compiled region's inductor-config pin ONCE instead of on every call",
        DEPLOYMENT,
        (TRAIN, ENGINE),
        notes="A compiled region rebuilds its inductor-config pin on every call; this builds it once. Host-time only "
        "-- the pin content is unchanged, so the compiled code and its bits are unchanged.",
    ),
    Flag(
        "ISOEXEC_BWD_COMPILE",
        "0",
        ("trainer",),
        "compile admitted BACKWARD-only regions (ops/compile/bwd_compile.py); decision comes from a "
        "persisted ledger, never from a runtime benchmark",
        FUNCTION,
        (TRAIN,),
        notes="TRAIN-only by construction: every registered site is reachable exclusively from an "
        "autograd.Function.backward, so the engine never executes one and the forward gate is untouched. "
        "FUNCTION because a compiled region reassociates backward reductions -- legal, since the backward "
        "carries no bitwise contract, but it moves gradients and the gate compares two no_grad forwards, so it "
        "cannot see that. Admission is an fp64-oracle battery, not a bit check.",
    ),
    Flag(
        "ISOEXEC_BWD_COMPILE_LEDGER",
        "",
        ("trainer",),
        "path of the backward-region compile ledger (default $XDG_CACHE_HOME/skyrl-isoexec/bwd_compile.json, else ~/.cache/skyrl-isoexec/bwd_compile.json)",
        DEPLOYMENT,
        (TRAIN,),
    ),
    Flag(
        "ISOEXEC_BWD_COMPILE_ROLE",
        "reader",
        ("trainer",),
        "reader (default) consumes verdicts and can never write one; writer is the offline battery",
        DEPLOYMENT,
        (TRAIN,),
        notes="a production step must NEVER be a writer: a verdict written from a live step would "
        "make the pinned artifact a function of that step's shapes, which is exactly the "
        "run-to-run gradient drift the ledger exists to remove. record() raises in a reader.",
    ),
]


def actor_forwarding_list(channel: str | None = None) -> List[str]:
    """The flag names this table says a channel forwards, sorted and de-duplicated."""
    if channel is not None:
        return sorted({f.name for f in FLAGS if channel in f.forwarded_by})
    return sorted({f.name for f in FLAGS if f.should_forward and f.name != "ISOEXEC"})


# Classify numerical environment reads and declare their required forwarding channels.

# Upstream switches read by the vendored kernels use the same audited default table.
FLAGS.extend(
    Flag(name, default, ("both",), selection, FUNCTION, (TRAIN, ENGINE))
    for name, default, selection in (
        ("CUBLAS_WORKSPACE_CONFIG", ":16:8", "deterministic cuBLAS workspace configuration"),
        ("CUBLASLT_WORKSPACE_SIZE", "1", "deterministic cuBLASLt workspace size"),
        ("FLA_CI_ENV", "0", "FLA CI kernel configuration"),
        ("FLA_COMPILER_MODE", "0", "FLA compiler specialization mode"),
        ("FLA_DISABLE_BACKEND_DISPATCH", "0", "FLA backend dispatch"),
        ("FLA_TRIL_PRECISION", "ieee", "FLA triangular solve dot precision"),
        ("FLA_USE_CUDA_GRAPH", "0", "FLA autotuner CUDA graph timing"),
        ("FLA_USE_FAST_OPS", "0", "FLA fast op dispatch"),
        ("FLA_USE_TMA", "0", "FLA tensor memory access path"),
        ("GDN_RECOMPUTE_SUPPRESS_LEVEL", "0", "GDN backward recomputation"),
        ("PIK_AUTOTUNE_M_BUCKET_FLOOR", "1", "pik row-count autotune bucket floor"),
        ("ISOEXEC_GDN_FUSED_CONV_BWD", "1", "GDN fused convolution backward"),
        ("USE_DEFAULT_FLA_NORM", "0", "FLA norm implementation"),
    )
)

NUMERICS_SWITCHES: Tuple[str, ...] = (
    "CUBLASLT_WORKSPACE_SIZE",
    "CUBLAS_WORKSPACE_CONFIG",
    "FLA_CI_ENV",
    "FLA_COMPILER_MODE",
    "FLA_DISABLE_BACKEND_DISPATCH",
    "FLA_TRIL_PRECISION",
    "FLA_USE_CUDA_GRAPH",
    "FLA_USE_FAST_OPS",
    "FLA_USE_TMA",
    "GDN_RECOMPUTE_SUPPRESS_LEVEL",
    "ISOEXEC",
    "ISOEXEC_BWD_COMPILE",
    "ISOEXEC_BWD_COMPILE_LEDGER",
    "ISOEXEC_BWD_COMPILE_ROLE",
    "ISOEXEC_GDN",
    "ISOEXEC_GDN_ANALYTIC_CONV_BWD",
    "ISOEXEC_GDN_CHUNKED_PREFILL",
    "ISOEXEC_GDN_CONFIG_INDEX",
    "ISOEXEC_GDN_CONV_BWD_ROWS",
    "ISOEXEC_GDN_CPR_APC",
    "ISOEXEC_GDN_CPR_APC_MB",
    "ISOEXEC_GDN_CPR_DECODE_ORDER",
    "ISOEXEC_GDN_CPR_FUSED_ROWS",
    "ISOEXEC_GDN_CPR_FUSED_SCATTER",
    "ISOEXEC_GDN_CPR_HOST_META",
    "ISOEXEC_GDN_CPR_LATE_STATE_LOAD",
    "ISOEXEC_GDN_CPR_MIN_PAGES",
    "ISOEXEC_GDN_CPR_SLEEP",
    "ISOEXEC_GDN_FLA_BACKWARD",
    "ISOEXEC_GDN_FUSED_CONV_BWD",
    "ISOEXEC_GDN_FUSED_SPLIT",
    "ISOEXEC_GDN_GROUP_ALIAS",
    "ISOEXEC_GDN_KERNEL",
    "ISOEXEC_GDN_MATCHED_PREP_FUSED_GATE",
    "ISOEXEC_GDN_NATIVE_CONV",
    "ISOEXEC_GDN_NATIVE_KERNELS",
    "ISOEXEC_GDN_NATIVE_STATE",
    "ISOEXEC_GDN_PADDED_DECODE",
    "ISOEXEC_GDN_PIN_CONFIGS",
    "ISOEXEC_GDN_SEQ_META_CACHE",
    "ISOEXEC_GDN_SLOT_MAP_SIZE",
    "ISOEXEC_GQA_SM90_CUTLASS",
    "ISOEXEC_MLA_SM90_CUDA_HOME",
    "ISOEXEC_MLA_SM90_CUTLASS",
    "ISOEXEC_MLA_SM90_PROFILE",
    "ISOEXEC_MM_CUBLASLT",
    "ISOEXEC_MM_FWD_ONLY",
    "ISOEXEC_MM_FWD_ONLY_BMM",
    "ISOEXEC_MM_SM100",
    "ISOEXEC_MM_SM90_FC1_GATE_UP",
    "ISOEXEC_MM_TILES",
    "ISOEXEC_MM_TILES_DECODE_BUCKET",
    "ISOEXEC_MODEL_PATH",
    "ISOEXEC_MOE_AFTER_FC2_GATHER",
    "ISOEXEC_MOE_AFTER_FC2_OWNER",
    "ISOEXEC_MOE_COMBINE_BLOCK_H",
    "ISOEXEC_MOE_COMBINE_FOLD_ROUND",
    "ISOEXEC_MOE_COMBINE_SORT",
    "ISOEXEC_MOE_COMBINE_SORT_BLOCK_P",
    "ISOEXEC_MOE_COMBINE_SORT_MAX_WORK",
    "ISOEXEC_MOE_COMBINE_SORT_WARPS",
    "ISOEXEC_MOE_COMBINE_WARPS",
    "ISOEXEC_MOE_EP_P2P",
    "ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY",
    "ISOEXEC_SGLANG_GDN_REQUEST_STATE",
    "ISOEXEC_SGLANG_FUSE_ADD_RMS",
    "ISOEXEC_SGLANG_BYTE_GATHER",
    "ISOEXEC_SGLANG_FAULT",
    "ISOEXEC_MOE_OC_ROWS32",
    "ISOEXEC_MOE_OC_WIRE_STAGE",
    "ISOEXEC_MOE_PACKED_EXPERTS",
    "ISOEXEC_MOE_PERMUTE_SORT",
    "ISOEXEC_MOE_PIK_BF16_WIRE",
    "ISOEXEC_MOE_PIK_OWNER_COMBINE",
    "ISOEXEC_MOE_ROUTER_O2",
    "ISOEXEC_NATIVE_NORM_MEMO",
    "ISOEXEC_NCCL_PIN",
    "ISOEXEC_PACKED_META_CACHE",
    "ISOEXEC_PIK",
    "ISOEXEC_PIK_AR_CROSSOVER",
    "ISOEXEC_PIK_AR_VEC",
    "ISOEXEC_PIK_BATCHED_LEAVES",
    "ISOEXEC_PIK_BATCHED_LEAVES_MAX_M",
    "ISOEXEC_PIK_FASTLAUNCH",
    "ISOEXEC_PIK_FUSED_BARRIER",
    "ISOEXEC_PIK_FUSED_PERSISTENT",
    "ISOEXEC_PIK_FUSED_OWNER_COMBINE",
    "ISOEXEC_PIK_FUSED_OWNER_MAX_BLOCKS",
    "ISOEXEC_PIK_FUSED_ROOT_CAST",
    "ISOEXEC_PIK_LEAF_DTYPE",
    "ISOEXEC_PIK_LEAVES",
    "ISOEXEC_PIK_ONESHOT_MB",
    "ISOEXEC_PIK_P2P",
    "ISOEXEC_PIK_SELFCHECK",
    "ISOEXEC_SAMPLER_TEMP_SKIP",
    "ISOEXEC_TRAINER_SP",
    "PIK_AUTOTUNE_M_BUCKET_FLOOR",
    "USE_DEFAULT_FLA_NORM",
    "VLLM_BATCH_INVARIANT",
)

SIDE_LOCAL_SWITCHES: Dict[str, str] = {
    "ISOEXEC_SGLANG_WEIGHT_MEMORY_PROBE": (
        "engine-only allocation and received-buffer diagnostics; reads memory counters and logs them, "
        "without changing applied weights or numerical kernels"
    ),
    "ISOEXEC_SGLANG_WEIGHT_MEMORY_LOG_DIR": "engine-only weight-memory diagnostic output directory",
    "ISOEXEC_SGLANG_WEIGHT_MEMORY_SYNC_AT": (
        "diagnostic update-chunk index for garbage collection and CUDA synchronization; changes measurement "
        "timing but does not select weight contents or a numerical recipe"
    ),
    "TORCH_EXTENSIONS_DIR": "a filesystem cache root; compiler inputs are classified separately",
    "FA_CLC": "read at import by vendored FlashAttention-4 utils.py for its forward's scheduler; no vendored "
              "backward path reads it",
    "FA_DISABLE_2CTA": "read at import by vendored FlashAttention-4 utils.py; the SM100 GQA backward takes its "
                       "2-CTA choice as an argument (disable_2cta=False) and never reads it",
    "QUACK_ARCH": "vendored QuACK's CPU-compilation arch override for the trainer-only SM100 GQA backward, which "
                  "is outside the cross-host contract; unset in deployments",
    "XDG_CACHE_HOME": "a user filesystem cache root; selects no numerical recipe",
    "ISOEXEC_GQA_SM90_BUILD_DIR": "a filesystem cache location; compiler inputs are classified separately",
    "ISOEXEC_GQA_SM90_BUILD_VERBOSE": "compiler logging only; selects no kernel",
    "ISOEXEC_MLA_SM90_BUILD_DIR": "a filesystem cache location; compiler inputs are classified separately",
    "ISOEXEC_MLA_SM90_BUILD_VERBOSE": "compiler logging only; selects no kernel",
    "ISOEXEC_MLA_SM90_PARTIAL_BYTES": "scratch capacity for publishing canonical-tree nodes; preserves merge order",
    "ISOEXEC_MLA_SM100_PARTIAL_BYTES": "scratch capacity for publishing canonical-tree nodes; preserves merge order",
    "PATH": "build executable discovery tail after the explicitly selected CUDA toolkit bin directory",
    "VLLM_ISOEXEC_REGISTERED": "engine worker bootstrap marker set by explicit API registration; selects no numerical kernel",
    "VLLM_USE_V2_MODEL_RUNNER": "engine-only native runner admission; V2 requires runner V1 and rejects other values, while trainers use their own execution owner",
    "ISOEXEC_TOPOLOGY_QUALIFYING": (
        "admission only: lets a qualification harness run a qualifying shape runtimes/parallel.py lists; it selects no "
        "kernel and no reduction order, and each host judges its own side's topology"
    ),
    "ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR": (
        "an evidence directory: turns on the [ISOEXEC-MOE-EP] routing census printout; selects no kernel"
    ),
    "CUDA_VISIBLE_DEVICES": (
        "read only to LOG which devices a process sees when it joins a communicator (runtimes/vllm/nccl_channels); "
        "device visibility is per process by construction and selects no kernel"
    ),
    # Read only inside ops/gdn/shared/vendored_fla_bwd, FLA 0.5.2's own switches, unchanged by vendoring. That tree
    # is the trainer-only GDN backward; an engine never loads it, so trainer and engine cannot disagree through them.
    "FLA_CACHE_MODE": (
        "trainer-only GDN backward (vendored_fla_bwd): FLA's on-disk kernel-config cache; unset means 'disabled', "
        "which consults no config file, and the backward kernels whose candidates differ in bits are pinned"
    ),
    "FLA_CONFIG_DIR": "trainer-only GDN backward (vendored_fla_bwd): FLA config-cache directory, read only when FLA_CACHE_MODE is set",
    "FLA_GPU_NAME": "trainer-only GDN backward (vendored_fla_bwd): FLA config-cache GPU name, read only when FLA_CACHE_MODE is set",
    "FLA_CACHE_RESULTS": (
        "trainer-only GDN backward (vendored_fla_bwd): Triton's on-disk autotune-result cache for FLA's autotuners; "
        "the pinned backward kernels have one candidate, so it selects nothing for them"
    ),
    "FLA_DISABLE_TENSOR_CACHE": "trainer-only GDN backward (vendored_fla_bwd): memoizes chunk-index tensors by identity; selects no kernel",
    "FLA_TENSOR_CACHE_SIZE": "trainer-only GDN backward (vendored_fla_bwd): size of that index-tensor memo; selects no kernel",
    "CUDA_HOME": "vendored_fla_bwd's has_usable_nvcc TileLang probe, which nothing calls (backend dispatch is the identity)",
    "CUDA_PATH": "vendored_fla_bwd's has_usable_nvcc TileLang probe, which nothing calls (backend dispatch is the identity)",
    "TRITON_F32_DEFAULT": (
        "WRITTEN, not read, by vendored_fla_bwd/utils/_device.py, and only on pre-Ampere NVIDIA GPUs (no TF32), "
        "which IsoExec does not run on"
    ),
    "ISOEXEC_MM_CUBLASLT_CACHE": "a filesystem cache location",
    "ISOEXEC_MM_CUBLASLT_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_ROPE_SM90_MAX_POSITIONS": "rope_sm90 table capacity; a row's bits do not depend on it",
    "ISOEXEC_ROPE_SM100_MAX_POSITIONS": "rope_sm100 table capacity; a row's bits do not depend on it",
    "ISOEXEC_ROPE_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_ROPE_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_NORMS_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_NORMS_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_CONV_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_CONV_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_LOGPROBS_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_LOGPROBS_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_GDN_CPR_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_GDN_CPR_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_MOE_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_MOE_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_MM_SM90_BUILD_DIR": "a filesystem cache location",
    "ISOEXEC_MM_SM90_BUILD_VERBOSE": "a logging level; selects no kernel",
    "NCCL_ALGO": "reported inside the nccl sub-map (not compared across sides)",
    "NCCL_MAX_NCHANNELS": "reported inside the nccl sub-map (not compared across sides)",
    "NCCL_NVLS_ENABLE": (
        "engine NCCL transport choice (runtimes/vllm/vllm_plugin.py defaults it off for memory); NCCL moves bytes "
        "only, every numerics-bearing reduction is pik's fixed tree, so it selects no reduction order"
    ),
    "PYTORCH_CUDA_ALLOC_CONF": "caching-allocator segment policy, checked only to respect a user setting; selects no kernel",
    "PYTORCH_ALLOC_CONF": "caching-allocator segment policy, checked only to respect a user setting; selects no kernel",
    "NCCL_MIN_NCHANNELS": "reported inside the nccl sub-map (not compared across sides)",
    "PIK_CACHE": "a filesystem cache location",
    "PIK_VERBOSE": "a logging level; selects no kernel",
    "ISOEXEC_AUTOFUSE": "the deleted kill switch (M6.5)",
    "ISOEXEC_AUTOFUSE_DECOMP": "the deleted kill switch (M6.5)",
    "ISOEXEC_AUTOFUSE_FAST_CFG": "the deleted kill switch (M6.5)",
    "SKYRL_TE_CUDA_RUNTIME_LIB": "a filesystem library location",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "vLLM's process model; selects no kernel",
}


# loop; ``actor_forwarding_tuple``, the loop's iterable, excludes them.
_DIRECT_FORWARDS = frozenset(
    {
        "ISOEXEC",
        "FLA_TILELANG",
        "NCCL_ALGO",
        "NCCL_MIN_NCHANNELS",
        "NCCL_MAX_NCHANNELS",
    }
)


def actor_forwarding_tuple(channel: str) -> List[str]:
    """Flags forwarded by a channel's generic loop; direct assignments are excluded."""
    return sorted(set(actor_forwarding_list(channel)) - _DIRECT_FORWARDS)


def malformed_sides() -> List[Flag]:
    """Flags whose `sides` uses a token outside `SIDE_VOCABULARY`."""
    return [f for f in FLAGS if f.has_malformed_sides]


def _validate_sides() -> None:
    """Refuse at import if any declaration uses a side token no reader matches."""
    bad = malformed_sides()
    if bad:
        detail = ", ".join(f"{f.name}={f.sides}" for f in bad)
        raise ValueError(
            f"Flag.sides must be a subset of {sorted(SIDE_VOCABULARY)}; got {detail}. "
            f"A token outside the vocabulary matches no reader, so every check written against "
            f"`sides` silently passes for that flag."
        )


_validate_sides()


def no_channel_split_brain() -> List[Flag]:
    """Flags read remotely that require forwarding but declare NO channel. Historically the whole
    of ``latent_split_brain``; currently empty."""
    return [f for f in FLAGS if f.is_latent_split_brain]


def wrong_channel_split_brain() -> List[Flag]:
    """Two-sided flags forwarded on a channel that does not reach every side that reads them."""
    return [f for f in FLAGS if f.is_wrong_channel_split_brain]


def unreached_single_sided() -> List[Flag]:
    """Find single-runtime flags whose forwarding channels never reach their reader."""
    return [f for f in FLAGS if f.is_unreached_single_sided]


def latent_split_brain() -> List[Flag]:
    """Every flag whose declared forwarding cannot deliver it to a side that reads it."""
    return no_channel_split_brain() + wrong_channel_split_brain()


def split_brain_report() -> dict:
    """Structured detail for the two classes plus the malformed declarations: names to unreached
    sides. Meant for a human or a status entry, not for control flow."""
    return {
        "no_channel": {f.name: sorted(f.read_sides) for f in no_channel_split_brain()},
        "wrong_channel": {f.name: sorted(f.unreached_sides) for f in wrong_channel_split_brain()},
        "unreached_single_sided": {f.name: sorted(f.unreached_sides) for f in unreached_single_sided()},
        "malformed_sides": {f.name: list(f.sides) for f in malformed_sides()},
    }


def by_disposition(disposition: str) -> List[Flag]:
    return [f for f in FLAGS if f.disposition == disposition]


def get(name: str) -> Flag:
    for f in FLAGS:
        if f.name == name:
            return f
    raise KeyError(name)
