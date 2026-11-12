"""Qwen3.5-0.8B TP1/PP1: one rollout and full-vocabulary prescore, no optimizer step.

Created with `cp modal_slime_gate.py modal_sglang_prescore_only.py` before narrowing
this copy. The original file is unchanged. Reuses its pinned environment/model
bootstrap, but has no model/layout/fault/performance matrix or training-step mode.

Run: uvx --from modal modal run --detach tools/validation/modal_sglang_prescore_only.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path("/root/IsoExec/tools/validation") if Path("/root/IsoExec").is_dir()
                       else Path(__file__).resolve().parent))
import modal_slime_gate as B

COPIED_FROM_SHA256 = "fed06d4f23460a5701259780600bb5308534d90204871b60ca833d019fd7be75"
SAMPLER_BEFORE_SHA256 = "b9b0c965731104a5a7a1565bc5927d1ddb6dea278f19e3beb981382c468d63e6"
SAMPLER_AFTER_SHA256 = "a9d8b43eed9be9fbebc8c25704fa339ca3d93fa5cbef2abadfeaed4471c5b814"
PATCH = Path("isoexec/runtimes/sglang/sampler_temperature.patch")
CASE = {"model": "qwen3_5_0_8b", "gpus": 1, "trainer_tp": 1, "trainer_pp": 1,
        "trainer_ep": 1, "engine_tp": 1, "engine_pp": 1}
VOCAB = 248320
SAMPLES = 2
app = modal.App("isoexec-sglang-prescore-only")

# Test-only actor/driver modules are written in this job's /tmp. Production
# integration files and the original validation runner are never rewritten.
ACTOR = r'''
import hashlib
import torch
import torch.distributed as dist
from isoexec.integrations.slime.actor import IsoExecMegatronTrainRayActor, _write


def weights_digest(model):
    digest, count, nbytes, seen = hashlib.sha256(), 0, 0, set()
    for chunk_id, chunk in enumerate(model):
        for name, tensor in sorted(chunk.named_parameters()):
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            digest.update(f"{chunk_id}:{name}:{tuple(tensor.shape)}:{tensor.dtype}\0".encode())
            raw = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
            count += 1
            nbytes += raw.numel()
            for start in range(0, raw.numel(), 16 * 1024 * 1024):
                digest.update(raw[start:start + 16 * 1024 * 1024].cpu().numpy().tobytes())
    return {"sha256": digest.hexdigest(), "parameters": count, "bytes": nbytes}


class PrescoreOnlyActor(IsoExecMegatronTrainRayActor):
    def initialize_model_and_optimizer(self, args, role):
        if args.isoexec["max_optimizer_steps"] != 0 or args.num_rollout != 1:
            raise RuntimeError("this actor permits one rollout and zero optimizer steps only")
        built = super().initialize_model_and_optimizer(args, role)
        self._optimizer_step_attempts = 0
        if built[1] is not None:
            built[1].step = self._forbidden_optimizer_step
        return built

    def _forbidden_optimizer_step(self, *args, **kwargs):
        self._optimizer_step_attempts += 1
        raise RuntimeError("prescore-only validation forbids optimizer.step")

    def before_optimizer_step(self, *args, **kwargs):
        self._forbidden_optimizer_step()

    def after_optimizer_step(self, *args, **kwargs):
        raise RuntimeError("prescore-only validation reached after_optimizer_step")

    def update_weights(self):
        if self._successful_steps != 0:
            raise RuntimeError("prescore-only validation observed a successful optimizer step")
        super().update_weights()
        snapshot = weights_digest(self.model)
        if self._syncs == 1:
            self._prescore_w0 = snapshot
        elif snapshot != self._prescore_w0:
            raise RuntimeError("trainer parameter bytes changed from W0")
        _write(self.args.isoexec, f"prescore_only_sync{self._syncs}.rank{dist.get_rank()}.json", {
            "successful_steps": self._successful_steps, "optimizer_step_attempts": self._optimizer_step_attempts,
            "weight_version": str(self.weight_updater.weight_version), "weights": snapshot,
        })

    def train_actor(self, rollout_id, rollout_data, external_data=None):
        if (rollout_id != 0 or self.args.isoexec["max_optimizer_steps"] != 0
                or self._successful_steps != 0 or self._syncs != 1):
            raise RuntimeError("prescore-only actor requires rollout0 at W0 before any optimizer step")
        before = weights_digest(self.model)
        if before != self._prescore_w0:
            raise RuntimeError("trainer parameter bytes changed between W0 sync and prescore")
        lengths = [int(n) for n in rollout_data["response_lengths"]]
        samples = [int(n) for n in rollout_data["sample_indices"]]
        rows = rollout_data.get("rollout_full_logprobs")
        if rows is None or len(rows) != len(lengths) or len(samples) != len(lengths):
            raise RuntimeError("rollout did not deliver one full-vocabulary tensor per sample")
        if any(not isinstance(row, torch.Tensor) or row.dtype != torch.float32
               or tuple(row.shape) != (length, 248320) for row, length in zip(rows, lengths, strict=True)):
            raise RuntimeError("rollout rows are not complete FP32 response-by-vocabulary tensors")
        # The existing actor sees max_optimizer_steps=0 and calls its independent
        # compute_log_prob pass, then returns before native training/backward.
        super().train_actor(rollout_id, rollout_data, external_data=external_data)
        after = weights_digest(self.model)
        if after != before or self._successful_steps != 0 or self._optimizer_step_attempts != 0:
            raise RuntimeError("prescore-only validation changed W0 or attempted an optimizer step")
        _write(self.args.isoexec, f"prescore_only.rank{dist.get_rank()}.json", {
            "rollout_id": rollout_id, "max_optimizer_steps": 0,
            "successful_steps_before": 0, "successful_steps_after": self._successful_steps,
            "optimizer_step_attempts": self._optimizer_step_attempts,
            "sample_indices": samples, "response_lengths": lengths,
            "expected_rows": sum(lengths), "vocab_size": 248320,
            "expected_elements": sum(lengths) * 248320,
            "expected_bytes": sum(lengths) * 248320 * 4,
            "weights_before": before, "weights_after": after,
        })
'''

DRIVER = r'''
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import train as slime_train
from slime.observability.logging_utils import configure_logger
from slime.utils.arguments import parse_args
from isoexec.integrations.slime.config import add_arguments, prepare_args
from isoexec_prescore_only_actor import PrescoreOnlyActor

args, restore_plan = parse_args(add_arguments, return_restore_plan=True)
configure_logger()
prepare_args(args)
if (args.num_rollout != 1 or args.isoexec["max_optimizer_steps"] != 0 or args.isoexec["fault"] is not None
        or args.isoexec_model_package != "isoexec.models.qwen3_5"
        or not args.isoexec["full_logprobs"] or not args.isoexec["verify_weights"]
        or args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1
        or args.context_parallel_size != 1 or args.expert_model_parallel_size != 1
        or args.rollout_num_gpus != 1 or args.rollout_num_gpus_per_engine != 1
        or args.start_rollout_id != 0 or args.eval_interval is not None or args.save_interval is not None):
    raise RuntimeError("runner only permits Qwen3.5-0.8B TP1/PP1 rollout0 full-vocab prescore with no update/eval/save")
for env in (args.train_env_vars, args.rollout_env_vars):
    env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    env["SGLANG_SANITIZE_NAN_LOGITS"] = "1"
slime_train.main(args, restore_plan, actor_cls=PrescoreOnlyActor)
'''


def slime_args(model_path: str, train_data: str, gate_dir: Path, config: dict) -> list[str]:
    args = B.slime_args(CASE, model_path, train_data, gate_dir, num_rollout=1, fault=None, config=config)
    args[args.index("--isoexec-max-optimizer-steps") + 1] = "0"
    return args


def verify(gate_dir: Path) -> dict:
    """Require complete full-vocabulary comparison, exact W0 bytes and no optimizer calls."""
    problems = []

    def load(pattern):
        return {p.name: json.loads(p.read_text()) for p in sorted(gate_dir.glob(pattern))}

    syncs = load("weights_sync*.json")
    hashes = load("prescore_only_sync*.rank*.json")
    guards = load("prescore_only.rank*.json")
    scores = load("full_logprob_rollout*.json")
    steps = load("optimizer_step*.rank*.json")
    if steps:
        problems.append(f"optimizer step receipts exist: {sorted(steps)}")
    if set(syncs) != {"weights_sync1.json", "weights_sync2.json"}:
        problems.append(f"expected only initial/final W0 syncs: {sorted(syncs)}")
    for name, receipt in syncs.items():
        if receipt.get("successful_steps") != 0 or receipt.get("verify_weights") is not True:
            problems.append(f"{name}: W0 sync did not verify zero-step applied bytes")
        source = receipt.get("source", {})
        if source.get("parameters", 0) <= 0 or source.get("bytes", 0) <= 0:
            problems.append(f"{name}: empty weight source")
        engines = receipt.get("engines", [])
        if len(engines) != 1 or receipt.get("engine_versions") != [receipt.get("weight_version")]:
            problems.append(f"{name}: expected exactly one engine at this weight version")
        ranks = engines[0].get("ranks", []) if len(engines) == 1 else []
        if len(ranks) != 1 or ranks[0] is None or ranks[0].get("rank") != 0:
            problems.append(f"{name}: expected exactly engine rank0")
        else:
            rank = ranks[0]
            if (rank.get("parameters", 0) <= 0 or rank.get("parameter_bytes", 0) <= 0
                    or rank.get("verified_parameters") != rank.get("parameters")
                    or rank.get("compared_bytes") != rank.get("parameter_bytes")):
                problems.append(f"{name}: engine did not compare every applied parameter byte")
    if set(hashes) != {"prescore_only_sync1.rank0.json", "prescore_only_sync2.rank0.json"}:
        problems.append(f"missing exact W0 parameter snapshots: {sorted(hashes)}")
    if set(guards) != {"prescore_only.rank0.json"} or set(scores) != {"full_logprob_rollout0.json"}:
        problems.append("expected exactly rollout0 and trainer rank0 full-vocabulary receipts")
    guard = guards.get("prescore_only.rank0.json", {})
    score = scores.get("full_logprob_rollout0.json", {})
    lengths = guard.get("response_lengths", [])
    valid_lengths = isinstance(lengths, list) and len(lengths) == SAMPLES and all(
        type(n) is int and 0 < n <= 8 for n in lengths)
    sample_indices = guard.get("sample_indices", [])
    valid_samples = isinstance(sample_indices, list) and all(type(n) is int for n in sample_indices)
    expected_rows = sum(lengths) if valid_lengths else 0
    if (guard.get("rollout_id") != 0 or guard.get("max_optimizer_steps") != 0
            or guard.get("successful_steps_before") != 0 or guard.get("successful_steps_after") != 0
            or guard.get("optimizer_step_attempts") != 0):
        problems.append("prescore did not attest zero successful/attempted optimizer steps")
    if not valid_lengths or not valid_samples or sorted(sample_indices) != list(range(SAMPLES)):
        problems.append("expected two nonempty responses of at most eight tokens")
    expected_elements = expected_rows * VOCAB
    if (guard.get("expected_rows") != expected_rows or guard.get("vocab_size") != VOCAB
            or guard.get("expected_elements") != expected_elements or guard.get("expected_bytes") != expected_elements * 4):
        problems.append("rollout rows/elements/bytes are incomplete")
    if (score.get("status") != "PASS" or score.get("global_step") != 0 or score.get("rollout_id") != 0
            or score.get("successful_steps_before") != 0 or score.get("rows") != expected_rows
            or score.get("vocab_size") != VOCAB or score.get("compared_elements") != expected_elements
            or score.get("shape_dp_pp_cp_tp") != [1, 1, 1, 1] or score.get("participant_completions") != 1
            or score.get("forward_calls") != 1 or score.get("trainer_temperature") != 1.0
            or score.get("weight_versions") != [syncs.get("weights_sync1.json", {}).get("weight_version")]):
        problems.append("full-vocabulary bitwise prescore receipt failed coverage, W0 version or shape")
    w0 = guard.get("weights_before", {})
    if (not re.fullmatch(r"[0-9a-f]{64}", str(w0.get("sha256", ""))) or w0.get("parameters", 0) <= 0
            or w0.get("bytes", 0) <= 0 or guard.get("weights_after") != w0):
        problems.append("trainer W0 parameter bytes changed or snapshots are missing")
    for name, snapshot in hashes.items():
        if (snapshot.get("successful_steps") != 0 or snapshot.get("optimizer_step_attempts") != 0
                or snapshot.get("weights") != w0):
            problems.append(f"{name}: initial/final sync does not match unchanged W0")
    return {"pass": not problems, "problems": problems, "model": "Qwen/Qwen3.5-0.8B", "rollouts": 1,
            "successful_optimizer_steps": 0, "optimizer_step_receipts": len(steps), "rows": expected_rows,
            "vocab_size": VOCAB, "compared_elements": expected_elements, "compared_bytes": expected_elements * 4}


def sampler_overlay(python: str, out_dir: Path) -> dict:
    """Patch a job-local package copy; never modify installed/shared SGLang files."""
    patch = B.ISOEXEC / PATCH
    source = Path(subprocess.check_output([python, "-I", "-c",
        "import importlib.util;print(next(iter(importlib.util.find_spec('sglang').submodule_search_locations)))"],
        text=True).strip())
    overlay = out_dir / "sglang-overlay"
    target = overlay / "sglang"
    shutil.copytree(source, target, symlinks=True)
    sampler = target / "srt/layers/sampler.py"
    before = hashlib.sha256(sampler.read_bytes()).hexdigest()
    if before != SAMPLER_BEFORE_SHA256:
        raise RuntimeError(f"installed sampler differs from pinned SGLang: {before}")
    subprocess.run(["git", "apply", "--check", "-p2", str(patch)], cwd=overlay, check=True)
    subprocess.run(["git", "apply", "-p2", str(patch)], cwd=overlay, check=True)
    after = hashlib.sha256(sampler.read_bytes()).hexdigest()
    if after != SAMPLER_AFTER_SHA256:
        raise RuntimeError(f"patched sampler differs from prerequisite commit: {after}")
    return {"installed_package": str(source), "overlay": str(overlay), "sampler_before_sha256": before,
            "sampler_after_sha256": after, "patch": str(PATCH), "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}


@app.function(image=B.image, gpu="H100", cpu=16, memory=131072, timeout=1800,
              volumes={str(B.CACHE): B.volume})
def run(run_id: str, sources: dict) -> dict:
    B.volume.reload()
    out_dir = B.CACHE / "sglang-prescore-only" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    out = {"sources": sources, "case": CASE, "num_rollout": 1, "max_optimizer_steps": 0,
           "copied_from_sha256": COPIED_FROM_SHA256}
    save = B._recorder(out_dir, out)
    try:
        # Retain the original watchdog. Cold compilation and startup are part
        # of this subprocess, so a shorter total limit can kill prescore itself.
        original = B.ISOEXEC / "tools/validation/modal_slime_gate.py"
        if hashlib.sha256(original.read_bytes()).hexdigest() != COPIED_FROM_SHA256:
            raise RuntimeError("bootstrap source differs from the file copied for this runner")
        staged = B._prepare(out_dir, CASE, save)
        if staged is None:
            return out
        python = staged["python"]
        cached = B.CACHE / "sgl-bench/compile-cache/torch_extensions"
        if cached.exists():
            from tools.validation.sgl_compile_cache import restore

            save("compile_cache", restore(cached, Path.home() / ".cache/torch_extensions"))
        overlay = save("sglang_overlay", sampler_overlay(python, out_dir))
        env = dict(staged["env"], PYTHONPATH=f"{overlay['overlay']}:/tmp:{B.ISOEXEC}:{B.SLIME}",
                   SGLANG_SANITIZE_NAN_LOGITS="1", ISOEXEC_SAMPLER_TEMP_SKIP="1")
        actor = Path("/tmp/isoexec_prescore_only_actor.py")
        driver = Path("/tmp/isoexec_prescore_only_driver.py")
        actor.write_text(ACTOR)
        driver.write_text(DRIVER)
        gate_dir = out_dir / "gate"
        args = slime_args(staged["model_path"], staged["train_data"], gate_dir, staged["config"])
        command = shlex.join([python, str(driver), *args])
        save("manifest", {"model": staged["model"], "case": CASE, "sources": sources, "command": command,
                          "sglang": B.SGLANG[1], "prerequisite": "929ddf14bec42bd863973230204f8293a5468942",
                          "actor_sha256": hashlib.sha256(ACTOR.encode()).hexdigest(),
                          "driver_sha256": hashlib.sha256(DRIVER.encode()).hexdigest(),
                          "num_rollout": 1, "max_optimizer_steps": 0, "sanitizer": True})
        ray = str(Path(python).with_name("ray"))
        started = save("ray_start", B.sh(shlex.join([
            ray, "start", "--head", "--node-ip-address", "127.0.0.1", "--num-gpus", "1",
            "--temp-dir=/tmp/ray", "--disable-usage-stats"]), env=env))
        if started["returncode"]:
            raise RuntimeError("Ray head startup failed")
        try:
            job = save("job", B.watched(command, cwd=B.SLIME, env=dict(env, RAY_ADDRESS="127.0.0.1:6379"),
                                        log=out_dir / "prescore.log", dump=out_dir / "stall", python=python))
        finally:
            save("ray_stop", B.sh(shlex.join([ray, "stop", "--force"]), env=env))
        log = (out_dir / "prescore.log").read_text(errors="replace")
        save("sampler_temperature", {
            "first_skip_observed": "sampler temperature: first unit-temperature division skipped" in log,
            "installation_reports": [json.loads(m.group(1)) for m in re.finditer(
                r"\[ISOEXEC-SGLANG\] sampler temperature: (\{[^\n]+\})", log)],
        })
        if job["returncode"] == 0:
            verdict = save("verify", verify(gate_dir))
            save("complete", verdict["pass"])
        else:
            save("complete", False)
    except Exception as error:  # noqa: BLE001 -- persist the failed job's evidence before returning
        save("error", f"{type(error).__name__}: {error}")
        save("complete", False)
    return out


@app.local_entrypoint()
def main():
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-qwen3.5-0.8b-prescore-only"
    print("RUN_ID=" + run_id, flush=True)
    result = run.remote(run_id, B.SOURCES)
    local = Path("/tmp") / run_id
    local.mkdir(exist_ok=False)
    for entry in B.volume.iterdir(f"sglang-prescore-only/{run_id}", recursive=True):
        if getattr(entry.type, "name", "") == "FILE":
            relative = Path(entry.path).relative_to(f"sglang-prescore-only/{run_id}")
            if relative.parts[0] == "sglang-overlay":
                continue
            target = local / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"".join(B.volume.read_file(entry.path)))
    print("LOCAL_RESULTS=" + str(local), flush=True)
    print("RESULT=" + json.dumps({k: result.get(k) for k in ("complete", "verify", "sampler_temperature", "error")}))
    if result.get("complete") is not True:
        raise SystemExit(1)
