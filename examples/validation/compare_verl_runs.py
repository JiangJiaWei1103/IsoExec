#!/usr/bin/env python3
"""Compare completed native/isoexec verl FileLogger runs without runtime imports.

Each arm directory contains metrics.jsonl, manifest.json, resolved-config.yaml,
and exit.json. Metadata names may be overridden. All output is offline; no W&B
or Ray access. Native metric definitions live in verl/trainer/ppo/metric_utils.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

PHASE_KEYS = {
    "generation": ("timing_s/gen",),
    "compute_log_prob": ("timing_s/old_log_prob", "timing_s/compute_log_prob"),
    "update_actor": ("timing_s/update_actor",),
    "update_weights": ("timing_s/update_weights",),
    "step": ("timing_s/step", "perf/time_per_step"),
}
SECRET_WORDS = ("password", "secret", "api_key", "access_token", "authorization", "credential")
CAVEATS = [
    "IsoExec owns a batch-invariant numerical profile, while native retains its native providers. Equal user config does not imply identical implementations.",
    "Sampled trajectories may differ. Five training steps do not establish learning quality or long-run reliability.",
    "Generation native ms/token uses response tokens; other native per-token phase metrics may use prompt plus response. This report normalizes every phase by response tokens and labels that separately.",
    "Step 1 is separate from the primary performance window. Steps 2–5 may still contain first-use compilation or tuning; they are not guaranteed fully warm. Timed steps may include validation or checkpoint work if configured.",
]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def get(config, path):
    value = config
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def flatten(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if any(word in name.lower() for word in SECRET_WORDS):
                continue
            result.update(flatten(item, name))
        return result
    return {prefix: value}


def read_json(path, errors):
    try:
        raw = path.read_bytes()
        if path.suffix in (".yaml", ".yml"):
            import yaml

            try:
                value = yaml.safe_load(raw)
            except yaml.YAMLError as error:
                raise ValueError("malformed YAML") from error
        else:
            value = json.loads(raw)
        if not isinstance(value, dict):
            raise TypeError("expected JSON object")
        return value, {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
    except (OSError, ValueError, TypeError, ImportError) as error:
        errors.append(f"{path.name}: {type(error).__name__}: {error}")
        return {}, {"path": str(path.resolve()), "sha256": None}


def read_metrics(path, errors):
    rows = {}
    ignored = 0
    try:
        raw = path.read_bytes()
    except OSError as error:
        errors.append(f"metrics: {error}")
        return rows, ignored, None
    if raw and not raw.endswith(b"\n"):
        errors.append("metrics: incomplete final JSONL line")
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            record = json.loads(line)
            metrics = record["data"]
            if not isinstance(metrics, dict):
                raise TypeError("data must be object")
            # Validation-only records do not establish a completed training step.
            if "training/global_step" not in metrics:
                ignored += 1
                continue
            step = record["step"]
            if isinstance(step, bool) or not isinstance(step, int) or step < 1:
                raise ValueError("step must be positive integer")
            if metrics["training/global_step"] != step:
                raise ValueError("FileLogger step disagrees with training/global_step")
            if step in rows:
                raise ValueError(f"duplicate training step {step}")
            rows[step] = metrics
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"metrics line {number}: {error}")
    return rows, ignored, hashlib.sha256(raw).hexdigest()


def number(metrics, keys, errors, *, required=True, nonnegative=False):
    present = [(key, metrics[key]) for key in keys if key in metrics]
    if not present:
        if required:
            errors.append(f"missing {keys[0]}")
        return None
    key, value = present[0]
    if not finite(value) or (nonnegative and value < 0):
        errors.append(f"invalid/nonfinite {key}")
        return None
    for other, other_value in present[1:]:
        if not finite(other_value) or not math.isclose(value, other_value, rel_tol=1e-8, abs_tol=1e-8):
            errors.append(f"conflicting aliases {key}/{other}")
    return value


def step_record(step, metrics, config, isoexec):
    errors = []
    norm = number(metrics, ("actor/grad_norm",), errors, nonnegative=True)
    phases = {name: number(metrics, keys, errors, nonnegative=True) for name, keys in PHASE_KEYS.items()}
    response_mean = number(metrics, ("response_length/mean",), errors, nonnegative=True)
    clip_ratio = number(metrics, ("response_length/clip_ratio",), errors, nonnegative=True)
    if clip_ratio is not None and clip_ratio > 1:
        errors.append("response_length/clip_ratio exceeds 1")
    native_ms = number(metrics, ("timing_per_token_ms/gen",), errors, required=False, nonnegative=True)
    batch = get(config, "data.train_batch_size")
    samples = get(config, "actor_rollout_ref.rollout.n")
    estimate = None
    if finite(batch) and finite(samples) and batch > 0 and samples > 0 and response_mean is not None:
        estimate = response_mean * batch * samples
    tokens, source = estimate, "response_length/mean * configured train_batch_size * rollout.n (inferred)"
    if native_ms is not None and native_ms > 0 and phases["generation"] is not None:
        tokens = phases["generation"] * 1000 / native_ms
        source = "timing_s/gen * 1000 / timing_per_token_ms/gen (native response-token denominator)"
        if estimate is not None and not math.isclose(tokens, estimate, rel_tol=1e-5, abs_tol=0.1):
            errors.append("native response-token denominator disagrees with configured batch * response mean")
    if not finite(tokens) or tokens <= 0:
        errors.append("positive response-token denominator unavailable")
        tokens = None
    gate = None
    if isoexec:
        gap = number(metrics, ("isoexec/logprob_max_abs",), errors, nonnegative=True)
        verified = number(metrics, ("isoexec/verified_tokens",), errors, nonnegative=True)
        if gap is not None and gap != 0:
            errors.append("IsoExec rollout/trainer logprob mismatch")
        if verified is not None and (verified <= 0 or verified != int(verified)):
            errors.append("IsoExec verified token count must be a positive integer")
        gate = {"logprob_max_abs": gap, "verified_tokens": verified}
    # Preserve real correctness/accuracy metrics only; never rename reward as accuracy.
    observed = {}
    for key, value in metrics.items():
        if key.startswith(("critic/score/", "critic/rewards/")) or any(
            term in key.lower() for term in ("accuracy", "correctness", "/acc", "/correct")
        ):
            if not finite(value):
                errors.append(f"invalid/nonfinite {key}")
            else:
                observed[key] = value
    if "critic/rewards/mean" not in observed:
        errors.append("missing finite critic/rewards/mean")
    return {
        "step": step, "grad_norm": norm, "zero_grad_norm": norm == 0 if norm is not None else None,
        "response_length_mean": response_mean, "response_clip_ratio": clip_ratio,
        "response_tokens": tokens, "response_tokens_source": source,
        "native_generation_ms_per_token": native_ms, "phase_seconds": phases,
        "observed_reward_correctness_metrics": observed, "isoexec_gate": gate, "errors": errors,
    }


def aggregate(rows):
    tokens = sum(row["response_tokens"] for row in rows) if rows and all(
        row["response_tokens"] is not None for row in rows
    ) else None
    phases = {}
    for phase in PHASE_KEYS:
        values = [row["phase_seconds"][phase] for row in rows]
        seconds = sum(values) if values and all(value is not None for value in values) else None
        phases[phase] = {
            "seconds": seconds,
            "seconds_per_million_response_tokens": seconds * 1e6 / tokens
            if seconds is not None and tokens and tokens > 0 else None,
        }
    return {"steps": [row["step"] for row in rows], "response_tokens": tokens, "phases": phases}


def inspect_arm(directory, name, args):
    errors = []
    manifest, manifest_identity = read_json(directory / args.manifest_name, errors)
    source, source_identity = read_json(directory / "source-receipts.json", errors)
    environment, environment_identity = read_json(directory / "environment.json", errors)
    config, config_identity = read_json(directory / args.config_name, errors)
    exit_receipt, exit_identity = read_json(directory / args.exit_name, errors)
    # Wrapper records direct process returncode; accept the common exit_code spelling too.
    code = exit_receipt.get("returncode", exit_receipt.get("exit_code"))
    if type(code) is not int or code != 0:
        errors.append("missing/nonzero terminal process exit code")
    if manifest.get("arm") != name:
        errors.append("run manifest arm mismatch")
    if not manifest.get("model_config_sha256") or not manifest.get("dataset_sha256"):
        errors.append("run manifest missing model/data identity")
    if not source or not environment:
        errors.append("source/environment receipts empty")
    expected = name == "isoexec"
    if get(config, "actor_rollout_ref.model.enable_isoexec") is not expected:
        errors.append("resolved enable_isoexec does not match arm")
    rows, ignored, metrics_sha = read_metrics(directory / args.metrics_name, errors)
    if sorted(rows) != [1, 2, 3, 4, 5]:
        errors.append(f"expected exactly consecutive training steps 1–5, observed {sorted(rows)}")
    records = [step_record(step, row, config, expected) for step, row in sorted(rows.items())]
    for row in records:
        errors.extend(f"step {row['step']}: {error}" for error in row["errors"])
    return {
        "status": "PASS" if not errors else "INCOMPLETE_OR_FAILED", "errors": errors,
        "source_heads": {repo: source.get(repo, {}).get("head") for repo in ("verl", "isoexec")},
        "source_file_identity": {repo: hashlib.sha256(json.dumps(
            source.get(repo, {}).get("file_sha256", {}), sort_keys=True).encode()).hexdigest()
            for repo in ("verl", "isoexec")},
        "source_receipts": {"manifest": manifest_identity, "config": config_identity, "exit": exit_identity,
                            "metrics_sha256": metrics_sha, "source": source_identity,
                            "environment": environment_identity},
        "manifest_evidence": {key: manifest.get(key) for key in (
            "arm", "run_id", "experiment_name", "example_sha256", "model_config_sha256",
            "dataset_sha256", "implementation_difference", "profile")},
        "runtime_profile": {role: {key: value for key, value in environment.get(role, {}).items()
                            if key in ("VLLM_BATCH_INVARIANT", "VLLM_PLUGINS", "ISOEXEC",
                                       "VLLM_USE_AOT_COMPILE", "CUBLAS_WORKSPACE_CONFIG")}
                            for role in ("driver", "ray_workers")},
        "ignored_nontraining_records": ignored, "exit_code": code, "steps": records,
        "groups": {"step1_warmup": aggregate([r for r in records if r["step"] == 1]),
                   "steps2_to5": aggregate([r for r in records if 2 <= r["step"] <= 5])},
    }, config


def markdown(report):
    lines = ["# verl native / IsoExec comparison", "", f"Acceptance: **{report['status']}**.", "",
             "This acceptance concerns five completed training steps per run, finite gradients and IsoExec's exact score gate; it is not cross-arm numerical equality.", ""]
    for group, title in (("steps2_to5", "Primary comparison: steps 2–5"),
                         ("step1_warmup", "Step 1: reported separately")):
        lines += [f"## {title}", "", "Seconds per million generated response tokens; sum(time) / sum(tokens).", ""]
        if group == "steps2_to5" and report["status"] == "PASS":
            values = report["comparison"][group]["step"]
            if all(values[key] is not None for key in ("native", "isoexec", "difference_percent")):
                lines += [f"Whole step: **native {values['native']:.2f}, IsoExec {values['isoexec']:.2f} seconds/million response tokens ({values['difference_percent']:+.2f}% time change)**.", ""]
        lines += ["| Phase | Native | IsoExec | Difference % |", "|---|---:|---:|---:|"]
        for phase, values in report["comparison"][group].items():
            cells = ["missing" if values[key] is None else f"{values[key]:.6g}"
                     for key in ("native", "isoexec", "difference_percent")]
            lines.append(f"| {phase} | " + " | ".join(cells) + " |")
        lines.append("")
    for name, arm in report["arms"].items():
        lines += [f"## {name}: {arm['status']}", "",
                  "| Step | Grad norm | Response tokens | Reward mean | Response mean | Clip ratio | Gen s | Score s | Update s | Sync s | Step s |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in arm["steps"]:
            values = [row["step"], row["grad_norm"], row["response_tokens"],
                      row["observed_reward_correctness_metrics"].get("critic/rewards/mean"),
                      row["response_length_mean"], row["response_clip_ratio"], *row["phase_seconds"].values()]
            lines.append("| " + " | ".join("missing" if v is None else f"{v:.6g}" for v in values) + " |")
        lines += ["", f"Zero-gradient steps: {[r['step'] for r in arm['steps'] if r['zero_grad_norm']]}", ""]
        lines.extend(f"- {error}" for error in arm["errors"])
        lines.append("")
    lines += ["", *[f"- Pair error: {error}" for error in report["pair_errors"]], "", "## Limits and configuration", "", *[f"- {c}" for c in report["caveats"]], "",
              f"Resolved configuration differences: {len(report['config_differences'])}; full safe-key list in comparison.json.", ""]
    return "\n".join(lines)


def compare(args):
    arms, configs = {}, {}
    for name in ("native", "isoexec"):
        arms[name], configs[name] = inspect_arm(args.root / name, name, args)
    left, right = flatten(configs["native"]), flatten(configs["isoexec"])
    differences = [{"key": key, "native": left.get(key), "isoexec": right.get(key)}
                   for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)]
    pair_errors = []
    allowed = {
        "actor_rollout_ref.model.enable_isoexec", "trainer.experiment_name",
        "trainer.default_local_dir", "trainer.default_hdfs_dir", "trainer.rollout_data_dir",
        "trainer.validation_data_dir", "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.namespace",
    }
    # Artifact isolation and plugin selection are intentional. Do not permit arbitrary
    # environment drift (e.g. NCCL or numerical profile settings) through this list.
    allowed_env = {
        "CUDA_CACHE_PATH", "FLASHINFER_WORKSPACE_BASE", "ISOEXEC_CONV_SM90_BUILD_DIR",
        "ISOEXEC_GDN_SM90_BUILD_DIR", "ISOEXEC_LOGPROBS_SM90_BUILD_DIR",
        "ISOEXEC_MM_CUBLASLT_CACHE", "ISOEXEC_MOE_SM90_BUILD_DIR",
        "ISOEXEC_NORMS_SM90_BUILD_DIR", "ISOEXEC_ROPE_SM90_BUILD_DIR", "PIK_CACHE",
        "SGLANG_CACHE_DIR",
        "PYTHONPYCACHEPREFIX", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
        "TORCH_HOME", "TRANSFER_QUEUE_RAY_NAMESPACE", "TRITON_CACHE_DIR",
        "VERL_FILE_LOGGER_PATH", "VLLM_PLUGINS", "WANDB_CACHE_DIR", "WANDB_CONFIG_DIR",
        "WANDB_DATA_DIR", "WANDB_DIR", "WANDB_NAME", "WANDB_RUN_ID", "XDG_CACHE_HOME",
    }
    allowed.update(f"ray_kwargs.ray_init.runtime_env.env_vars.{key}" for key in allowed_env)
    for difference in differences:
        key = difference["key"]
        difference["expected_arm_difference"] = key in allowed
        if not difference["expected_arm_difference"]:
            pair_errors.append(f"unexpected resolved configuration difference: {key}")
    for field in ("model_config_sha256", "dataset_sha256", "example_sha256"):
        if arms["native"]["manifest_evidence"][field] != arms["isoexec"]["manifest_evidence"][field]:
            pair_errors.append(f"manifest {field} differs across arms")
    for repo in ("verl", "isoexec"):
        if arms["native"]["source_file_identity"][repo] != arms["isoexec"]["source_file_identity"][repo]:
            pair_errors.append(f"{repo} source file receipts differ across arms")
    comparison = {}
    for group in ("steps2_to5", "step1_warmup"):
        comparison[group] = {}
        for phase in PHASE_KEYS:
            values = {name: arms[name]["groups"][group]["phases"][phase]["seconds_per_million_response_tokens"]
                      for name in arms}
            native, isoexec = values["native"], values["isoexec"]
            values["difference_percent"] = (isoexec / native - 1) * 100 if native and isoexec is not None else None
            comparison[group][phase] = values
    caveats = list(CAVEATS)
    native_strategy = get(configs["native"], "actor_rollout_ref.actor.strategy")
    implementation_note = arms["native"]["manifest_evidence"]["implementation_difference"]
    # The recorded HF dummy-vision work belongs to the FSDP implementation.
    # Megatron uses its own native model and must not inherit that claim.
    if (native_strategy in ("fsdp", "fsdp2") and isinstance(implementation_note, str)
            and "dummy" in implementation_note.lower() and "vision" in implementation_note.lower()):
        caveats.insert(0, implementation_note)
    if native_strategy == "megatron":
        caveats.insert(0, "Native Megatron and IsoExec use different model/provider implementations; matching user configuration does not establish identical effective partitioning or model work.")
        if any(get(configs["native"], path) is True for path in (
            "actor_rollout_ref.actor.megatron.sequence_parallel",
            "actor_rollout_ref.actor.engine.sequence_parallel",
        )):
            caveats.append("Native Megatron requests sequence parallelism, while IsoExec's current stage host pins sequence_parallel=False. The timing comparison includes this effective partitioning difference.")
    return {"schema": 1, "status": "PASS" if not pair_errors and all(arm["status"] == "PASS" for arm in arms.values())
            else "INCOMPLETE_OR_FAILED", "arms": arms, "comparison": comparison,
            "primary_comparison_group": "steps2_to5",
            "config_differences": differences, "pair_errors": pair_errors, "caveats": caveats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Contains native/ and isoexec/ arm directories")
    parser.add_argument("--output", required=True, type=Path, help="External report directory")
    parser.add_argument("--metrics-name", default="metrics.jsonl")
    parser.add_argument("--manifest-name", default="manifest.json")
    parser.add_argument("--config-name", default="resolved-config.yaml")
    parser.add_argument("--exit-name", default="exit.json")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path("/home/ray/default")):
        parser.error("generated reports must be outside /home/ray/default")
    report = compare(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "comparison.md").write_text(markdown(report))
    with (args.output / "steps.csv").open("w", newline="") as handle:
        fields = ["arm", "step", "grad_norm", "response_tokens", "response_length_mean", "response_clip_ratio",
                  "native_generation_ms_per_token", *PHASE_KEYS]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, arm in report["arms"].items():
            for row in arm["steps"]:
                writer.writerow({"arm": name, **{key: row[key] for key in fields[1:] if key in row},
                                 **row["phase_seconds"]})
    print(json.dumps({"status": report["status"], "report": str(args.output / "comparison.json")}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
