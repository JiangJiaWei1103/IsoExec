"""Deterministic-mode mapping for the SGLang host (design 04 section 4 item 6; A25 / A30 / A31 / A8 / A36).

Two halves, both host-side:

* ``install_refusals(server_args, run_config, cfg)`` -- every reason an SGLang deployment may NOT host the
  unified model under the contract, as pure attribute reads over a ``ServerArgs``-shaped object (CPU-testable
  against a namespace). Every SGLang ``auto`` on our path must be pinned: the attention backend must be in
  the deterministic allowlist AND in this host's discharge domain (FA3), the sampler must be the pytorch one,
  the BF16 GEMM backend must be named (unresolved ``auto`` is refuse-severity even though the unified model
  never dispatches into it), ``--rl-on-policy-target`` must be UNSET (any value routes the sampler's
  temperature divide through bf16, which is not our chain). Every field is read as a PLAIN ATTRIBUTE: a refusal that
  reads through a ``getattr`` default cannot fail, so an upstream rename retires it in silence -- which is
  exactly what happened to the ``enable_piecewise_cuda_graph`` refusal (check 8 rule 3).
* ``pin_deterministic_mode()`` -- what SGLang would otherwise do to the process that the contract forbids:
  (1) SGLang's ``enable_batch_invariant_mode`` registers its own ``aten::mm/addmm/bmm/_log_softmax/...``
  library AFTER ``load_model`` and would clobber the pinned trainer kernels the unified model installed
  (vLLM batch-invariant + cuBLASLt provider + MoE matmul invariance); it is REFUSED (replaced by a recorded
  no-op, and torn down if already on). (2) The sampler's and the input-logprob processor's ``log_softmax``
  sites are the live producers of sampled and prompt logprobs; they are routed through the SM90
  chain (``ops/logprobs_sm90/integration.full_logprobs``, the same denominator ``trainer_score``
  uses) by giving those two modules a ``torch`` namespace proxy whose ``log_softmax`` is ours -- everything
  else resolves to the real torch. (SGLang's ``--rl-on-policy-target`` choices are NOT extended any more:
  the host runs with the flag unset, so there is no value of ours for SGLang to accept -- see the refusal.)

Importing this module has no side effects (A20). SGLang is imported lazily inside the pin functions.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from ...schema import ModelConfig, PlacementSpec, RunConfig

logger = logging.getLogger(__name__)

HOST = "sglang"
PIK_LEAVES_DEFAULT = 8
#: The one contracted GDN algorithm (schema section 3) -- the profile variant the generic builder accepts.
PROFILE_VARIANT = "cpr"

#: The attention backends this host has a discharge for. Exactly one: OUR registered backend
#: (``attn_backend.BACKEND_NAME``), which writes the KV through SGLang's pool seam and runs the pinned
#: trainer kernel over it. ``"fa3"`` used to be here because the host merely rode the fa3 *deployment*
#: while doing attention itself inside the model; with the backend registered (M7-S1) the deployment and
#: the kernel are the same object, and naming any other backend would mean the model's attention and the
#: engine's attention were two different things again.
ATTENTION_BACKENDS_WITH_DISCHARGE: tuple[str, ...] = ("isoexec",)
#: SGLang's own deterministic allowlist as of the pinned checkout, PLUS our registered backend
#: (mirrored so the refusal is CPU-testable; ``attn_backend.install_attention_backend`` appends
#: ``"isoexec"`` to the live ``server_args.DETERMINISTIC_ATTENTION_BACKEND_CHOICES``, and a CPU test
#: pins this tuple against that list).
SGLANG_DETERMINISTIC_ATTENTION_BACKENDS: tuple[str, ...] = (
    "ascend",
    "fa3",
    "fa4",
    "flashinfer",
    "intel_xpu",
    "isoexec",
    "triton",
)

#: The value of ``ServerArgs.cuda_graph_backend_{prefill,decode}`` that selects the PIECEWISE capture
#: variant (``server_args.py`` Backend literals: full / breakable / tc_piecewise / disabled). SGLang has
#: no ``enable_piecewise_cuda_graph`` boolean -- the per-phase backend is the only field that says it.
PIECEWISE_GRAPH_BACKEND = "tc_piecewise"

#: The two ``cuda_graph_backend_{decode,prefill}`` values this host admits when capture is ON, and the
#: reason each is a value rather than a default. ``full`` is the whole-forward capture: it needs no
#: compilation at all, so the replayed instruction stream is the one the eager pass emitted, which is
#: what makes a captured decode bitwise. ``disabled`` for prefill is not a preference: SGLang's prefill
#: default is ``breakable`` on CUDA (``cuda_graph_config.default_prefill_backend``), so leaving the
#: field unset turns on a capture posture this host has no evidence for the moment ``disable_cuda_graph``
#: goes False. Both must be stated EXPLICITLY -- a refusal that accepts ``None`` because the default
#: happens to be right today is a refusal upstream retires by changing a default.
CAPTURE_DECODE_BACKEND = "full"
CAPTURE_PREFILL_BACKEND = "disabled"

#: The ``RunConfig.capture_regime`` values this host serves. ``full`` is decode-only whole-graph capture
#: (the analogue of vLLM's ``FULL_DECODE_ONLY``); ``piecewise`` stays refused on both hosts, because it
#: is the variant that requires compilation between the contracted op bindings and the GPU.
ADMITTED_CAPTURE_REGIMES: tuple[str, ...] = ("none", "full")

#: SGLang env that captures the per-replay attention-metadata prep into its OWN little graph
#: (``model_executor/runner/metadata_glue_graph.py``). Default off, and refused here: this host's
#: ``init_forward_metadata_out_graph`` computes host values every step (the page-table width, the batch
#: size, the request slot ids), and the glue graph records DEVICE ops only -- upstream's own docstring
#: says a backend whose prep computes on the host "must never be glued" and that the failure is SILENT.
METADATA_GLUE_ENV = "SGLANG_ENABLE_METADATA_GLUE_GRAPH"

_PINS: dict[str, Any] = {}
LOG_SOFTMAX_STATS = {"calls": 0, "rowinv": 0, "incumbent": 0}


# ======================================================================================================
# RunConfig
# ======================================================================================================


def capture_regime_from_server_args(server_args) -> str:
    """SGLang's capture posture as a ``RUN_CAPTURE_REGIMES`` member.

    Same fix as ``runtimes/vllm/wrapper.capture_regime_from_vllm``: this used to answer
    ``"cudagraph"``, which is in no vocabulary in the tree, so a non-eager SGLang deployment could not
    build a contract at all. SGLang splits the posture over two fields rather than one enum --
    ``disable_cuda_graph`` turns capture off entirely and ``cuda_graph_backend_prefill`` names the
    variant (``tc_piecewise`` is the piecewise one) -- so the mapping is a pair of reads, not a table.
    Both are read as plain attributes: the boolean this used to read (``enable_piecewise_cuda_graph``)
    does not exist on the pinned ``ServerArgs`` at all, and the getattr default hid that.
    """
    if bool(server_args.disable_cuda_graph):
        return "none"
    return "piecewise" if server_args.cuda_graph_backend_prefill == PIECEWISE_GRAPH_BACKEND else "full"


def run_config_from_server_args(server_args) -> RunConfig:
    """The RunConfig the SGLang deployment implies (no env reads)."""
    tp = int(server_args.tp_size or 1)
    return RunConfig(
        profile_variant=PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=HOST,
        placement=PlacementSpec(tp=tp, ep=1, dp=1, leaves=PIK_LEAVES_DEFAULT, leaf_dtype="bf16", side="engine", etp=tp),
        backward_tier="none",
        capture_regime=capture_regime_from_server_args(server_args),
    )


def run_config_from_dict(d: dict) -> RunConfig:
    """RunConfig delivered by file (schema section 12) -- the ``isoexec_run_config`` json-model-override key."""
    p = dict(d["placement"])
    return RunConfig(
        profile_variant=d["profile_variant"],
        precision_variant=d["precision_variant"],
        host=d["host"],
        placement=PlacementSpec(
            tp=int(p["tp"]),
            ep=int(p["ep"]),
            dp=int(p["dp"]),
            leaves=int(p["leaves"]),
            leaf_dtype=p.get("leaf_dtype", "bf16"),
            side=p["side"],
            etp=int(p["etp"]),
        ),
        backward_tier=d["backward_tier"],
        capture_regime=d["capture_regime"],
        score_temperature=float(d["score_temperature"]),
    )


def run_config_to_dict(rc: RunConfig) -> dict:
    pl = rc.placement
    return {
        "profile_variant": rc.profile_variant,
        "precision_variant": rc.precision_variant,
        "host": rc.host,
        "placement": {
            "tp": pl.tp,
            "ep": pl.ep,
            "dp": pl.dp,
            "leaves": pl.leaves,
            "leaf_dtype": pl.leaf_dtype,
            "side": pl.side,
            "etp": pl.etp,
        },
        "backward_tier": rc.backward_tier,
        "capture_regime": rc.capture_regime,
        "score_temperature": rc.score_temperature,
    }


# ======================================================================================================
# install-time refusals
# ======================================================================================================


def _has_gdn_rows(cfg: ModelConfig | None) -> bool | None:
    """Does this config carry GDN rows? ``None`` when no config was supplied.

    The three answers are genuinely different for M7-S8: ``True`` refuses prefix reuse because the cpr
    chain cannot resume, ``False`` admits it, and ``None`` refuses because the question was not asked --
    an install that does not know the model must not admit the thing the model decides.
    """
    if not isinstance(cfg, ModelConfig):
        # ``None``, or a config-shaped stand-in that is not the canonical record: either way the
        # question was not answered, and "not answered" is refuse, never admit.
        return None
    from ..vllm.bindings import gdn_rows

    return bool(gdn_rows(cfg))


def install_refusals(
    server_args, run_config: RunConfig, cfg: ModelConfig | None = None, *, environ: dict | None = None
) -> list[str]:
    """Every reason this deployment may NOT host the unified model under the contract; empty = admit.

    Every ``ServerArgs`` field is read as a plain attribute, never through a ``getattr`` default: a
    refusal that defaults is a refusal that upstream can delete by renaming a field, silently (check 8
    rule 3, ``checks/lint.refusal_field_violations``). An ``AttributeError`` here is the correct,
    loud answer to "SGLang renamed the knob this refusal is about".
    """
    env = os.environ if environ is None else environ
    out: list[str] = []
    sa = server_args
    from ...schema import MLA
    if isinstance(cfg, ModelConfig) and any(isinstance(m, MLA) for m, _ in cfg.layers):
        if not bool(sa.disable_radix_cache):
            out.append("SGLang absorbed MLA prefix-cache lifecycle is not yet certified")

    # --- deterministic mode and its resolved 'auto's -------------------------------------------------
    if not bool(sa.enable_deterministic_inference):
        out.append(
            "--enable-deterministic-inference must be on: the unified-model host runs only in SGLang's deterministic mode"
        )
    target = sa.rl_on_policy_target
    if target is not None:
        out.append(
            f"--rl-on-policy-target={target!r} must be UNSET (any value at all). It flips the sampler's "
            "temperature divide to bfloat16 -- log_softmax(logits.bfloat16().div(T).bfloat16()) at "
            "sampler.py:186-193, selected by `use_log_softmax_logprob = rl_on_policy_target is not None` "
            "at :100 -- where the contract's chain is the fp32 divide at :220 followed by the rowinv "
            "log_softmax the trainer runs (:230-234). Unset is the only admissible value"
        )
    ab = sa.attention_backend
    if ab is None:
        out.append(
            "attention_backend is an unresolved 'auto' (None); pin it explicitly (this host's discharge "
            f"covers {ATTENTION_BACKENDS_WITH_DISCHARGE})"
        )
    else:
        if ab not in SGLANG_DETERMINISTIC_ATTENTION_BACKENDS:
            out.append(
                f"attention_backend={ab!r} is outside SGLang's deterministic allowlist {SGLANG_DETERMINISTIC_ATTENTION_BACKENDS}"
            )
        if ab not in ATTENTION_BACKENDS_WITH_DISCHARGE:
            out.append(
                f"attention_backend={ab!r} has no bitwise discharge in this host (certified: {ATTENTION_BACKENDS_WITH_DISCHARGE})"
            )
    for split, v in (
        ("prefill_attention_backend", sa.prefill_attention_backend),
        ("decode_attention_backend", sa.decode_attention_backend),
    ):
        if v is not None and v != ab:
            out.append(f"{split}={v!r} differs from attention_backend={ab!r}: one kernel family per deployment")
    sb = sa.sampling_backend
    if sb != "pytorch":
        out.append(f"sampling_backend={sb!r}: the deterministic mapping pins the pytorch sampler")
    # ``moe_runner_backend='auto'`` is NOT refused: SGLang resolves it per dispatch and there is no value
    # the deployment can pass that makes it resolved at install time, so the refusal was unresolvable by
    # design (SGLang audit 2026-09-05, S7). ``bf16_gemm_backend`` IS a pinnable enum, so it stays refused.
    if sa.bf16_gemm_backend in (None, "auto"):
        out.append(
            f"bf16_gemm_backend={sa.bf16_gemm_backend!r} is an unresolved 'auto' (refuse-severity; the unified model never "
            "dispatches into it, but every auto must be pinned)"
        )
    if str(env.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "")).lower() in ("1", "true", "yes"):
        out.append(
            "A25: SGLANG_RETURN_ORIGINAL_LOGPROB returns pre-temperature logprobs; the contract's logprob is log_softmax(logits/T) before truncation"
        )

    # --- cache / scheduling posture -------------------------------------------------------------------
    # M7-S8: prefix reuse is refused for the GDN ROWS, not for the host. A softmax-attention row
    # resumes from a cached prefix by construction -- the KV rows are in the pool, the page table
    # names them, and `seqused_k` carries the full length while `cu_seqlens` carries only the new
    # tokens. The cpr GDN chain cannot: its entry state is a scan of tokens it has actually seen, and
    # SGLang's own mamba prefix reuse is gated on an int8 checkpoint pool
    # (`mamba_checkpoint_pool.py`, `--enable-int8-mamba-checkpoint`) whose rounding is not this
    # host's. So the refusal is asked of the MODEL: any GDN row and prefix reuse is refused; none and
    # it is admitted.
    has_gdn = _has_gdn_rows(cfg)
    if has_gdn is not False:
        why = (
            "the config has GDN rows" if has_gdn else "the config was not supplied, so the GDN rows cannot be ruled out"
        )
        if not bool(sa.disable_radix_cache):
            out.append(
                f"prefix caching (radix cache) is refused because {why}: the cpr chain cannot resume a "
                "prefix it did not scan, and SGLang's mamba prefix reuse rides an int8 checkpoint pool "
                "whose rounding is not this host's. Pass disable_radix_cache=True, or serve an "
                "attention-only config (full_attention_interval=1)"
            )
        cps = sa.chunked_prefill_size
        if cps is not None and int(cps) > 0:
            out.append(
                f"chunked prefill (chunked_prefill_size={cps}) is refused because {why}: the cpr chain "
                "resumes only under its own resume rule; pass -1"
            )
        if bool(sa.enable_hierarchical_cache):
            out.append("hierarchical KV cache is a prefix-reuse mechanism; refused with the radix cache")
    elif bool(sa.enable_hierarchical_cache):
        out.append(
            "hierarchical KV cache moves KV pages between device and host tiers; the host has no bitwise "
            "evidence for that path even on attention-only configs (the radix cache admitted by M7-S8 is "
            "the device-resident tree only)"
        )
    if sa.max_running_requests is None:
        out.append(
            "max_running_requests is an unresolved 'auto' (None): it is the bound this host sizes the cpr "
            "GDN state pools from (wrapper._state_capacity) and the bound SGLang's KV-cache configurator "
            "uses to carve a mamba pool this host never uses; pin it explicitly"
        )

    # --- A31 / A7 / A30 -------------------------------------------------------------------------------
    if bool(sa.enable_lora) or sa.lora_paths:
        out.append("A31: engine LoRA (unmerged base + A.B) is a different rounding schedule; v1 is merged-only")
    if sa.speculative_algorithm is not None:
        out.append("A7: no engine speculative decoding in v1 (and cpr GDN state cannot be advanced by spec kernels)")
    if bool(sa.enable_custom_logit_processor):
        out.append("A30: custom logit processors change the sampled distribution; forbidden under the contract in v1")
    gb = sa.grammar_backend
    if gb not in (None, "none"):
        out.append(
            f"A30: grammar-constrained decoding (grammar_backend={gb!r}) is a logit mask; forbidden in v1 (lift path: return the mask with the rollout)"
        )

    # --- A8 topology ----------------------------------------------------------------------------------
    tp = int(sa.tp_size or 1)
    pp = int(sa.pp_size or 1)
    dp = int(sa.dp_size or 1)
    ep = int(sa.ep_size or 1)
    if dp != 1 or bool(sa.enable_dp_attention):
        out.append(
            f"A8: engine data parallel is restricted in v1 (dp_size={dp}, enable_dp_attention={sa.enable_dp_attention})"
        )
    if pp != 1:
        out.append(f"A8: engine pipeline parallel is not part of the host (pp_size={pp})")
    if ep != 1:
        out.append(f"EP>1 makes the expert combine a non-fixed-order collective in this host (ep_size={ep})")
    # Both of these were caught only TRANSITIVELY before (A2A sets ep_size = tp_size upstream, so the
    # EP>1 line above fired for it at tp>1 and not at all at tp=1), and a transitive refusal is one
    # upstream retires by renaming a field -- exactly how the ``enable_piecewise_cuda_graph`` refusal
    # stayed dead for a milestone. Named plainly, so the refusal-field lint pins them.
    if bool(sa.enable_two_batch_overlap):
        out.append(
            "enable_two_batch_overlap splits every step into two micro-batches whose collectives and "
            "MoE combines interleave: the reduction ORDER of a row then depends on how the scheduler "
            "split the batch, which is the batch-composition invariance this host's gates assert. "
            "Refused (and it is also incompatible with this host's decode capture: the runner's "
            "alignment_width and its TBO replay-prep are a second, uncontracted metadata path)"
        )
    a2a = sa.moe_a2a_backend
    if a2a != "none":
        out.append(
            f"moe_a2a_backend={a2a!r}: an all-to-all MoE dispatch/combine (DeepEP and friends) is a "
            "non-fixed-order collective over the expert outputs and sets ep_size = tp_size upstream. "
            "The unified model's MoE combine is the pinned fixed-order one; pass 'none'"
        )
    if run_config.placement.tp != tp:
        out.append(f"RunConfig.placement.tp={run_config.placement.tp} disagrees with the engine tp_size={tp}")
    if run_config.placement.ep != 1:
        out.append(f"EP>1 is refused (RunConfig.placement.ep={run_config.placement.ep})")

    # --- dtypes (A36) ---------------------------------------------------------------------------------
    dt = str(sa.dtype)
    if dt not in ("auto", "bfloat16"):
        out.append(f"A36: model dtype must be bfloat16 (got {dt!r})")
    kv = str(sa.kv_cache_dtype)
    if kv not in ("auto", "bfloat16"):
        out.append(f"A36: attention.core kv_dtype is pinned bf16; kv_cache_dtype={kv!r}")
    if sa.quantization is not None:
        out.append(
            f"quantized engine weights are outside the unified-model host in v1 (quantization={sa.quantization!r})"
        )

    # --- capture posture (design 04 section 3.2 decision 5; M7-S1 part 3) -------------------------------
    # Capture is no longer a blanket veto. It is the runtime's decision and the model's job to be
    # compatible with it (design 00 section 2.9, "Capture -- host-owned"); the vLLM host already takes
    # that posture. What is refused is every variant this host has no bitwise evidence for, and the
    # ones it does are named as VALUES so a changed upstream default is loud rather than adopted.
    capture_on = not bool(sa.disable_cuda_graph)
    if capture_on:
        if has_gdn is None:
            # The GDN rows decide whether decode needs the boundary driver, and an install that does
            # not know the model cannot say. Same rule as prefix reuse: not answered is refuse.
            out.append(
                "decode CUDA graphs need to know whether the config has GDN rows (the cpr chain's "
                "boundary resync must be moved to the pre-forward driver for it to capture) and no "
                "config was supplied to install_refusals"
            )
        if sa.cuda_graph_backend_decode != CAPTURE_DECODE_BACKEND:
            out.append(
                f"cuda_graph_backend_decode={sa.cuda_graph_backend_decode!r}: this host captures decode "
                f"with {CAPTURE_DECODE_BACKEND!r} and nothing else. 'breakable' exposes metadata tensors "
                "to kernels across graph breaks (a second address contract this backend does not "
                "implement), 'tc_piecewise' puts a compiler between the contracted op bindings and the "
                "GPU. State the value; None resolves to a default upstream may change"
            )
        if sa.cuda_graph_backend_prefill != CAPTURE_PREFILL_BACKEND:
            out.append(
                f"cuda_graph_backend_prefill={sa.cuda_graph_backend_prefill!r}: prefill capture must be "
                f"{CAPTURE_PREFILL_BACKEND!r}. SGLang's prefill default on CUDA is 'breakable', so leaving "
                "this unset turns a second, unmeasured capture posture on the moment disable_cuda_graph "
                "goes False. Only decode is captured here"
            )
        if str(env.get(METADATA_GLUE_ENV, "")).lower() in ("1", "true", "yes"):
            out.append(
                f"{METADATA_GLUE_ENV}=1 captures this backend's per-replay metadata prep into its own "
                "graph, and that prep computes HOST values every step (the page-table width, the batch "
                "size, the request slot ids). Upstream's own contract says a backend like that must "
                "never be glued, and names the failure SILENT: the captured graph would replay the "
                "capture-time geometry with correct-looking output"
            )
    if bool(sa.enable_torch_compile):
        out.append("torch.compile is unsupported: compiler-generated kernels are not qualified for exact execution")
    if not bool(sa.disable_cuda_graph_padding):
        out.append(
            "cuda-graph batch padding is refused: SGLang leaves the padded input_ids UNZEROED "
            "(decode_cuda_graph_runner.py, 'Padded tokens aren't read, so skip zeroing') and zeroes the "
            "padded req_pool_indices (cuda_graph_buffer_registry.py:535), so a padded decode row would "
            "embed stale tokens and write its cpr GDN state into request slot 0 -- a LIVE request's state. "
            "This model reads input_ids; pass disable_cuda_graph_padding=True"
        )
    # The piecewise variant is selected by the per-phase graph BACKEND, not by a boolean: the pinned
    # ServerArgs has no ``enable_piecewise_cuda_graph`` at all, so the boolean refusal this replaces
    # could never fire (it was read through a getattr default). ``cuda_graph_backend_prefill`` is the
    # field that exists (server_args.py:1867) and ``tc_piecewise`` is its piecewise value.
    if sa.cuda_graph_backend_prefill == PIECEWISE_GRAPH_BACKEND:
        out.append(
            f"piecewise CUDA graphs are unsupported (cuda_graph_backend_prefill={PIECEWISE_GRAPH_BACKEND!r})"
        )
    if run_config.capture_regime not in ADMITTED_CAPTURE_REGIMES:
        out.append(
            f"RunConfig.capture_regime={run_config.capture_regime!r}; this host admits "
            f"{ADMITTED_CAPTURE_REGIMES} ('piecewise' needs compilation between the op bindings and the GPU)"
        )
    engine_regime = capture_regime_from_server_args(sa)
    if run_config.capture_regime != engine_regime:
        out.append(
            f"RunConfig.capture_regime={run_config.capture_regime!r} disagrees with the regime this "
            f"deployment resolved ({engine_regime!r}, from disable_cuda_graph + "
            "cuda_graph_backend_prefill); the RunConfig was pinned against a different deployment"
        )
    if run_config.host != HOST:
        out.append(f"RunConfig.host={run_config.host!r} is not {HOST!r}")

    # --- model facts ------------------------------------------------------------------------------------
    if cfg is not None:
        if cfg.padded_vocab != cfg.vocab:
            out.append(
                f"padded vocab {cfg.padded_vocab} != vocab {cfg.vocab}: the pad rows would be sampleable and "
                "enter the softmax normalizer on both sides; refused until the VOCAB_PAD_MULTIPLE decision lands (see the 9B gate note)"
            )
    return out


# ======================================================================================================
# deterministic-mode pins
# ======================================================================================================


#: The aten ops SGLang's ``enable_batch_invariant_mode`` registers into a process-wide
#: ``torch.library.Library("aten", "IMPL")`` (``batch_invariant_ops.py``, CUDA branch), plus the
#: ``torch.bmm`` python rebind it does alongside them. Pinned here so the record this host publishes
#: (``checks/toolchain.aten_overrides``) names the ops rather than a boolean, and so a CPU test can
#: diff the list against upstream's own function -- an op added there and not here would be an
#: override this host neither refuses nor reports.
SGLANG_BATCH_INVARIANT_ATEN_OPS: tuple[str, ...] = (
    "aten::mm",
    "aten::addmm",
    "aten::_log_softmax",
    "aten::mean.dim",
    "aten::rms_norm",
    "aten::mm.dtype",
    "aten::bmm",
)

#: The module whose ``_batch_invariant_MODE`` flag is the live evidence.
_SGLANG_BI_MODULE = "sglang.srt.batch_invariant_ops.batch_invariant_ops"


def sglang_batch_invariant_library_live() -> bool | None:
    """Is SGLang's aten override library installed in THIS process right now?

    ``None`` means "cannot tell": the module is not imported, so there is no library and no evidence
    either way (a trainer process, or a CPU test). Never imports sglang to find out -- importing it to
    ask whether it is loaded would be its own side effect.
    """
    import sys

    impl = sys.modules.get(_SGLANG_BI_MODULE)
    if impl is None:
        return None
    return bool(impl.is_batch_invariant_mode_enabled())


def aten_override_report() -> dict:
    """What this process can say about SGLang's aten override library.

    ``refusal_installed`` is whether ``refuse_sglang_batch_invariant_library`` has replaced the entry
    point; ``refusal_calls`` is how many times the replacement was actually CALLED. The pair is the
    whole point of S4: a zero call count with the refusal installed means SGLang never even tried,
    which is a different world from "it tried and we said no", and only the second one proves the
    ordering (``ModelRunner.initialize`` calls ``maybe_enable_batch_invariant_mode`` after
    ``load_model``, i.e. after this host's ``__init__`` installed the refusal).
    """
    import sys

    impl = sys.modules.get(_SGLANG_BI_MODULE)
    return {
        "library_live": sglang_batch_invariant_library_live(),
        "refusal_installed": (
            bool(getattr(getattr(impl, "enable_batch_invariant_mode", None), "_isoexec_refused", False))
            if impl is not None
            else None
        ),
        "refusal_calls": int(_PINS.get("sglang_batch_invariant_mode_calls", 0)),
        "ops": list(SGLANG_BATCH_INVARIANT_ATEN_OPS),
        "torch_bmm_rebound": (None if impl is None else getattr(torch.bmm, "__module__", "").startswith("sglang")),
    }


def assert_batch_invariant_library_absent(where: str) -> dict:
    """Refuse if SGLang's override library is live. Returns the record.

    Called from the attention backend's constructor, which is the FIRST of this host's code to run
    after ``maybe_enable_batch_invariant_mode`` (``ModelRunner.initialize`` -> ``load_model`` ->
    ... -> ``maybe_enable_batch_invariant_mode``; the backends are built later still, from
    ``Scheduler`` -> ``tp_worker.init_attention_backends``). Installing the refusal in ``__init__`` and
    never checking again would be checking at construction, which is not where the hazard is.
    """
    rec = aten_override_report()
    if rec["library_live"]:
        raise RuntimeError(
            f"[isoexec-sglang] {where}: SGLang's batch-invariant aten library IS INSTALLED "
            f"({', '.join(SGLANG_BATCH_INVARIANT_ATEN_OPS)} on the CUDA dispatch key, plus a torch.bmm "
            "rebind). It shadows the pinned trainer kernels this host installed -- the op table would "
            "name one kernel and the dispatcher would run another, silently. "
            f"refusal_installed={rec['refusal_installed']} refusal_calls={rec['refusal_calls']}"
        )
    print(
        f"[ISOEXEC-ISOEXEC-SGLANG] aten overrides after load_model: sglang library live="
        f"{rec['library_live']}, our refusal installed={rec['refusal_installed']}, "
        f"called {rec['refusal_calls']}x, torch.bmm rebound={rec['torch_bmm_rebound']}",
        flush=True,
    )
    return rec


def refuse_sglang_batch_invariant_library() -> str:
    """Replace SGLang's ``enable_batch_invariant_mode`` with a recorded no-op (and tear the library down if
    it is already on). The pinned trainer kernels own ``aten::mm/addmm/bmm/log_softmax``; a second
    ``torch.library`` registration of the same ops would clobber them or fail to register."""
    import sglang.srt.batch_invariant_ops as pkg
    import sglang.srt.batch_invariant_ops.batch_invariant_ops as impl

    if getattr(impl.enable_batch_invariant_mode, "_isoexec_refused", False):
        return "already refused"
    was_on = bool(impl.is_batch_invariant_mode_enabled())
    if was_on:
        impl.disable_batch_invariant_mode()

    def _refused(*args, **kwargs):
        _PINS["sglang_batch_invariant_mode_calls"] = _PINS.get("sglang_batch_invariant_mode_calls", 0) + 1
        logger.info(
            "[isoexec-sglang] SGLang enable_batch_invariant_mode REFUSED: the pinned trainer kernels own aten::mm/addmm/bmm/log_softmax"
        )
        return None

    _refused._isoexec_refused = True
    impl.enable_batch_invariant_mode = _refused
    pkg.enable_batch_invariant_mode = _refused
    return "torn down, then refused" if was_on else "refused"


class _NamespaceProxy:
    """Attribute proxy: ``overrides`` first, then the wrapped namespace."""

    def __init__(self, base, overrides: dict):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_overrides", dict(overrides))

    def __getattr__(self, name):
        ov = object.__getattribute__(self, "_overrides")
        if name in ov:
            return ov[name]
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_base"), name, value)

    def __repr__(self):
        return f"<isoexec torch proxy over {object.__getattribute__(self, '_base')!r}>"


_F_LOG_SOFTMAX = torch.nn.functional.log_softmax


def rowinv_log_softmax(input: torch.Tensor, dim: int = -1, dtype=None, *args, **kwargs):
    """``torch.nn.functional.log_softmax`` for the sampler / input-logprob sites: the SM90 full-row chain
    on ``[N, V]`` rows (the SAME denominator ``trainer_score`` uses), the incumbent kernel for any other
    shape or a decline (counted; judge by ``LOG_SOFTMAX_STATS['rowinv'] > 0``)."""
    from ...ops.logprobs_sm90.integration import full_logprobs

    LOG_SOFTMAX_STATS["calls"] += 1
    if input.dim() == 2 and dim in (-1, 1) and dtype in (None, torch.float32) and not args and not kwargs:
        x = input if input.dtype == torch.float32 else input.to(torch.float32)
        got = full_logprobs(x, src_dtype=input.dtype, reference=lambda: _F_LOG_SOFTMAX(x, dim=-1))
        if got is not None:
            LOG_SOFTMAX_STATS["rowinv"] += 1
            return got
    LOG_SOFTMAX_STATS["incumbent"] += 1
    return (
        _F_LOG_SOFTMAX(input, dim, *args, dtype=dtype, **kwargs)
        if args
        else _F_LOG_SOFTMAX(input, dim=dim, dtype=dtype, **kwargs)
    )


def make_torch_proxy(log_softmax_fn=rowinv_log_softmax) -> _NamespaceProxy:
    """A ``torch`` namespace whose ``log_softmax`` and ``nn.functional.log_softmax`` are ``log_softmax_fn``."""
    F_proxy = _NamespaceProxy(torch.nn.functional, {"log_softmax": log_softmax_fn})
    nn_proxy = _NamespaceProxy(torch.nn, {"functional": F_proxy})
    return _NamespaceProxy(torch, {"nn": nn_proxy, "log_softmax": log_softmax_fn})


LOGPROB_SITE_MODULES: tuple[str, ...] = ("sglang.srt.layers.sampler", "sglang.srt.layers.logprob_processor")


def pin_logprob_sites(module_names: tuple[str, ...] = LOGPROB_SITE_MODULES) -> dict[str, str]:
    """Route the named modules' ``torch.log_softmax`` / ``torch.nn.functional.log_softmax`` reads through
    ``rowinv_log_softmax`` by rebinding their module-level ``torch`` name to a proxy. Idempotent."""
    import importlib

    proxy = make_torch_proxy()
    out = {}
    for name in module_names:
        mod = importlib.import_module(name)
        cur = getattr(mod, "torch", None)
        if isinstance(cur, _NamespaceProxy):
            out[name] = "already pinned"
            continue
        if cur is not torch:
            raise RuntimeError(
                f"{name}.torch is {cur!r}, not the torch module; refusing to pin a site I do not understand"
            )
        mod.torch = proxy
        out[name] = "pinned"
    return out


def pin_deterministic_mode() -> dict:
    """All three pins, once per process; returns the record (also kept in ``_PINS``)."""
    if _PINS.get("done"):
        return dict(_PINS)
    _PINS["sglang_batch_invariant_mode"] = refuse_sglang_batch_invariant_library()
    _PINS["log_softmax_sites"] = pin_logprob_sites()
    _PINS["rl_on_policy_target"] = "unset (refused; SGLang's RL_ON_POLICY_TARGET_CHOICES is left alone)"
    # The chain is whatever the arch seam installed behind the entry point this host calls.
    from ...ops._dispatch import selected

    _PINS["logprob_chain"] = selected("logprobs") or "aten_reference"
    _PINS["done"] = True
    return dict(_PINS)


def pins() -> dict:
    return dict(_PINS)


__all__ = [
    "HOST",
    "PIK_LEAVES_DEFAULT",
    "PROFILE_VARIANT",
    "ATTENTION_BACKENDS_WITH_DISCHARGE",
    "SGLANG_BATCH_INVARIANT_ATEN_OPS",
    "sglang_batch_invariant_library_live",
    "aten_override_report",
    "assert_batch_invariant_library_absent",
    "_has_gdn_rows",
    "SGLANG_DETERMINISTIC_ATTENTION_BACKENDS",
    "PIECEWISE_GRAPH_BACKEND",
    "LOG_SOFTMAX_STATS",
    "run_config_from_server_args",
    "run_config_from_dict",
    "run_config_to_dict",
    "install_refusals",
    "refuse_sglang_batch_invariant_library",
    "rowinv_log_softmax",
    "make_torch_proxy",
    "pin_logprob_sites",
    "pin_deterministic_mode",
    "pins",
]
