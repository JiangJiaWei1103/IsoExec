"""Driver-side slime arguments for the native trainer and SGLang engine models.

``add_arguments`` registers the IsoExec options with slime's parser; ``prepare_args`` validates the
mesh this integration supports and pins the SGLang, weight-sync and recompute settings, writing
``args.isoexec`` for every actor. Imports stay free of CUDA initialization.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

#: Faults the gate's negative checks inject; each must make the run fail closed.
FAULTS = ("flip_full_logprob_bit", "drop_weight", "corrupt_applied_weight", "nonfinite_grad", "stop_mid_round")


def add_arguments(parser):
    group = parser.add_argument_group("isoexec")
    group.add_argument("--isoexec-model-package", required=True,
                       help="Author package of the native model, e.g. isoexec.models.qwen3_5.")
    group.add_argument("--isoexec-gate-dir", required=True, help="Directory receiving rank receipts.")
    group.add_argument("--isoexec-max-optimizer-steps", type=int, default=None,
                       help="After this many successful optimizer steps, later rollouts run prescore only.")
    group.add_argument("--isoexec-full-logprobs", action="store_true",
                       help="Engine reports full-vocabulary rows; the trainer compares them before each update.")
    group.add_argument("--isoexec-verify-weights", action="store_true",
                       help="Each sync streams the source twice; the engine compares applied bytes on the second pass.")
    group.add_argument("--isoexec-overlap", action="store_true", help="Engines run SGLang's overlapped scheduler.")
    group.add_argument("--isoexec-fault", choices=FAULTS, default=None, help="Inject one fault (negative checks).")
    return parser


def _raw_config(checkpoint: str) -> dict[str, Any]:
    path = Path(checkpoint)
    config = path / "config.json" if path.is_dir() else path.parent / "config.json"
    return json.loads(config.read_text(encoding="utf-8"))


def _same_path(left: str, right: str) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def _refuse(args) -> list[str]:
    """Settings this integration does not run; each is refused by name rather than ignored."""
    out = []
    if args.context_parallel_size not in (1, 2):
        out.append("context_parallel_size>2: the CP gather's backward sums exactly two contributors")
    if args.context_parallel_size > 1 and args.allgather_cp:
        out.append("allgather_cp: the native trainer's CP layout is slime's zigzag slice, not the all-gather cut")
    if args.context_parallel_size > 1 and (args.sequence_parallel or args.expert_model_parallel_size > 1):
        out.append("CP with SP or EP: MegatronModel does not combine them")
    if getattr(args, "sglang_cp_strategy", None) not in (None, "zigzag"):
        out.append("sglang_cp_strategy: the native engine's prefill CP gathers SGLang's zigzag split only")
    if getattr(args, "sglang_dp_size", 1) not in (None, 1):
        out.append("sglang_dp_size>1: use more rollout engines (one replica each) instead of SGLang DP attention")
    if args.virtual_pipeline_model_parallel_size not in (None, 1):
        out.append("virtual pipeline parallelism: the native model builds one stage per PP rank")
    if args.use_rollout_logprobs:
        out.append("use_rollout_logprobs: the trainer must recompute and compare before the update")
    if args.rollout_top_p != 1.0 or args.rollout_top_k not in (-1, 0):
        out.append("top-p/top-k sampling: full rows are the untruncated distribution the trainer recomputes")
    if args.rollout_temperature != 1.0:
        out.append("rollout_temperature != 1: slime's loss divides the trainer's logits by a Python scalar (a "
                   "reciprocal multiply on CUDA) before the log-prob operation; the engine divides by an FP32 tensor")
    if args.fp16:
        out.append("fp16: the native models run BF16 parameters")
    # slime sets --load to --ref-load when --load is absent, so both may name the HF checkpoint itself.
    if args.load is not None and not _same_path(args.load, args.hf_checkpoint):
        out.append("--load other than --hf-checkpoint: the native trainer loads the HF checkpoint it was built from")
    if (args.use_kl_loss or args.kl_coef != 0) and not _same_path(args.ref_load, args.hf_checkpoint):
        out.append("--ref-load other than --hf-checkpoint: the reference model is the checkpoint the trainer was "
                   "built from")
    if args.partial_rollout:
        out.append("partial_rollout: a continued sample would mix weight versions in one row set")
    if args.use_routing_replay or args.use_rollout_routing_replay:
        out.append("routing replay: native MoE routing is recomputed, not replayed")
    if getattr(args, "moe_aux_loss_coeff", 0) not in (None, 0, 0.0):
        out.append("moe_aux_loss_coeff>0: the native model's auxiliary router outputs are not wired into slime's loss")
    if args.update_weight_mode != "full" or args.update_weight_transport == "disk":
        out.append("weight sync: the native source rides the tensor (colocated) or NCCL transport in full mode")
    return out


def prepare_args(args) -> None:
    """Validate and pin slime ``args`` in the driver, before any actor starts."""
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.sglang.registration import engine_environment, server_settings

    refusals = _refuse(args)
    if refusals:
        raise ValueError("IsoExec slime integration refuses:\n  - " + "\n  - ".join(refusals))
    source = ModelSource(package=args.isoexec_model_package)
    raw = _raw_config(args.hf_checkpoint)
    tp = args.tensor_model_parallel_size
    pad = tp * args.data_pad_size_multiplier
    if args.use_dynamic_batch_size:
        trainer_tokens = args.max_tokens_per_gpu
    else:
        trainer_tokens = args.micro_batch_size * args.rollout_max_context_len
    trainer_tokens = math.ceil(trainer_tokens / pad) * pad + pad
    running = args.sglang_max_running_requests
    if running is None:
        raise ValueError("--sglang-max-running-requests must be pinned: it sizes the engine's GDN state pools")
    engine_tokens = max(args.sglang_context_length or args.rollout_max_context_len, 2) * 2
    settings = server_settings(
        source, raw, max_running_requests=int(running), capture_max_tokens=int(engine_tokens),
        score_temperature=float(args.rollout_temperature), full_logprobs=args.isoexec_full_logprobs,
        verify_weight_updates=args.isoexec_verify_weights,
        dcp_size=int(getattr(args, "sglang_dcp_size", 1) or 1),
        prefill_cp_size=int(getattr(args, "sglang_attn_cp_size", 1) or 1),
        overlap=args.isoexec_overlap,
    )
    for name, value in settings.items():
        setattr(args, f"sglang_{name}", value)
    if args.isoexec_fault == "corrupt_applied_weight" and not args.isoexec_verify_weights:
        raise ValueError("--isoexec-fault=corrupt_applied_weight needs --isoexec-verify-weights")
    if args.isoexec_fault == "flip_full_logprob_bit" and not args.isoexec_full_logprobs:
        raise ValueError("--isoexec-fault=flip_full_logprob_bit needs --isoexec-full-logprobs")
    env = engine_environment(args.hf_checkpoint)
    if os.environ.get("ISOEXEC_SGLANG_WEIGHT_MEMORY_PROBE") == "1":
        env["ISOEXEC_SGLANG_WEIGHT_MEMORY_PROBE"] = "1"
        for name in ("ISOEXEC_SGLANG_WEIGHT_MEMORY_STOP_AFTER", "ISOEXEC_SGLANG_WEIGHT_MEMORY_SYNC_AT",
                     "ISOEXEC_SGLANG_WEIGHT_MEMORY_LOG_DIR"):
            if (value := os.environ.get(name)) is not None:
                env[name] = value
    if args.isoexec_fault == "corrupt_applied_weight":
        env["ISOEXEC_SGLANG_FAULT"] = "corrupt_applied_weight"
    args.rollout_env_vars = {**env, **args.rollout_env_vars}
    trainer_env = dict(env)
    trainer_env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE")
    if os.environ.get("ISOEXEC_SGLANG_WEIGHT_CPU_STAGING") == "1":
        trainer_env["ISOEXEC_SGLANG_WEIGHT_CPU_STAGING"] = "1"

    trainer_env.pop("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE")
    args.train_env_vars = {**trainer_env, **args.train_env_vars}
    # The independent trainer forward is where the comparison runs; it must happen every rollout.
    args.force_recompute_log_probs = True
    # Every sync aborts and flushes: no request carries KV or GDN state across weight versions.
    args.flush_cache_interval = 1
    Path(args.isoexec_gate_dir).mkdir(parents=True, exist_ok=True)
    args.isoexec = {
        "source": source.to_dict(),
        "raw_config": raw,
        "trainer_capture_max_tokens": int(trainer_tokens),
        "gate_dir": str(args.isoexec_gate_dir),
        "max_optimizer_steps": args.isoexec_max_optimizer_steps,
        "full_logprobs": bool(args.isoexec_full_logprobs),
        "verify_weights": bool(args.isoexec_verify_weights),
        "fault": args.isoexec_fault,
    }


__all__ = ["FAULTS", "add_arguments", "prepare_args"]
