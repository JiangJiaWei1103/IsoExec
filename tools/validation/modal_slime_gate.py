"""Slime first gate on Modal: native SGLang engine + native Megatron trainer, one optimizer step.

Why: plan my_docs/slime/vibe-slime.md section 4.1. One run: W0 sync -> rollout -> full-logprob prescore
-> exactly one successful optimizer step -> W1 sync -> W1 rollout + prescore (no update) -> W2 sync.
Every sync streams the weights twice so the engine compares applied bytes; every rollout returns
full float32 rows the trainer compares bit for bit before any update.
Host: the pinned SkyRL image (environments/default.toml host image), `make setup-dev` IsoExec venv, plus
SGLang 297e54fd (v0.5.23) and the local slime checkout installed into that venv without resolving.
Pass: the job exits 0 and `verify()` accepts every receipt in the gate directory. A `--fault` run must
instead fail with that fault's refusal (negative checks of plan section 4.2).
Launch: uvx modal run tools/validation/modal_slime_gate.py --case tp1pp1 [--fault drop_weight]
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import modal

BASE_IMAGE = ("novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron"
              "@sha256:41c779f16c141e9eb42259a848f0a1dea4a2e0da78173b5f5bb1d4547ce2e38a")
SGLANG = ("https://github.com/sgl-project/sglang.git", "297e54fd105e974cdf401e5b4d20253a22c16f90")  # v0.5.23
SGLANG_KERNEL = "sglang-kernel==0.4.10"  # v0.5.23's python/pyproject.toml pin
# slime's Dockerfile replaces the PyPI router with this build (docker/Dockerfile, sglang-router 0.3.2).
SGLANG_ROUTER_WHEEL = ("https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/"
                       "sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl")
# Packages the IsoExec venv already pins; SGLang's/slime's declared versions must not replace them.
KEEP = {"torch", "torchvision", "torchaudio", "triton", "transformers", "flashinfer-python", "flashinfer-cubin",
        "flashinfer-jit-cache", "ray", "numpy", "megatron-core", "nvidia-nccl-cu13", "nvidia-cutlass-dsl",
        "sglang", "sglang-kernel", "sglang-router", "slime", "isoexec", "tokenizers", "safetensors"}

MODELS = {
    "qwen3_5_0_8b": {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17",
                     "package": "isoexec.models.qwen3_5", "drop_mtp": True},
    # Small MoE fixture that executes routing and experts; plan Phase 4 runs it once Wil names the cases.
    "qwen1_5_moe_a2_7b": {"repo": "Qwen/Qwen1.5-MoE-A2.7B", "revision": "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9",
                          "package": "isoexec.models.qwen2_moe", "drop_mtp": False},
}
# Only the first gate is fixed by the plan; parallel cases are added when the team's list arrives.
CASES = {
    "tp1pp1": {"model": "qwen3_5_0_8b", "gpus": 1, "trainer_tp": 1, "trainer_pp": 1, "trainer_ep": 1,
               "engine_tp": 1, "engine_pp": 1},
}
FAULT_REFUSALS = {
    "flip_full_logprob_bit": "full-logprob bits differ before the update",
    "drop_weight": "Weight update is missing parameters",
    "corrupt_applied_weight": "applied bytes differ from the source tensor",
    "nonfinite_grad": "nonfinite gradients before the optimizer step",
    "stop_mid_round": "weight update stopped mid-round",
}

HOME = Path("/root")
ISOEXEC = HOME / "IsoExec"
SLIME = HOME / "slime"
SGLANG_ROOT = HOME / "sglang"
VENV = Path("/mnt/local_store/isoexec")
CACHE = Path("/mnt/perf")
OUT = CACHE / "slime-gate"


def _visible(root: Path) -> set[str]:
    names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
                                     "--exclude-standard"]).decode().split("\0")
    files = {name for name in names if name}
    return files | {str(parent) for name in files for parent in Path(name).parents}


def _source(root: Path) -> dict:
    """HEAD plus a digest of every Git-visible file, so an uncommitted tree is still identified."""
    names = sorted(name for name in subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]).decode().split("\0")
        if name and (root / name).is_file())
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\0" + hashlib.sha256((root / name).read_bytes()).digest())
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip())
    return {"head": head, "dirty": dirty, "tree_sha256": digest.hexdigest()}


image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(f"git init -q {SGLANG_ROOT} && git -C {SGLANG_ROOT} remote add origin {SGLANG[0]} && "
                  f"git -C {SGLANG_ROOT} fetch -q --depth=1 origin {SGLANG[1]} && "
                  f"git -C {SGLANG_ROOT} checkout -q --detach FETCH_HEAD")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
)
SOURCES = {}
if modal.is_local():
    LOCAL_ISOEXEC = Path(__file__).resolve().parents[2]
    LOCAL_SLIME = (LOCAL_ISOEXEC.parent / "slime").resolve()
    SOURCES = {"isoexec": _source(LOCAL_ISOEXEC), "slime": _source(LOCAL_SLIME)}
    for local, remote in ((LOCAL_ISOEXEC, ISOEXEC), (LOCAL_SLIME, SLIME)):
        allowed = _visible(local)
        image = image.add_local_dir(str(local), str(remote), ignore=lambda path, root=local, keep=allowed: (
            (path.relative_to(root) if path.is_absolute() else path).as_posix() not in keep))
app = modal.App("isoexec-slime-gate")
volume = modal.Volume.from_name("isoexec-skyrl-perf")


def sh(command: str, *, cwd: Path = HOME, env: dict | None = None, timeout: int = 3600, log: Path | None = None) -> dict:
    start = time.monotonic()
    with (log.open("w") if log else open(os.devnull, "w")) as stream:
        result = subprocess.run(command, check=False, shell=True, cwd=cwd, env=env, timeout=timeout, text=True,
                                stdout=subprocess.PIPE if log is None else stream, stderr=subprocess.STDOUT)
    output = result.stdout if log is None else log.read_text(errors="replace")
    return {"command": command, "returncode": result.returncode, "seconds": round(time.monotonic() - start, 1),
            "tail": output[-8000:]}


MISSING_REQUIREMENTS = r"""
import json, sys, tomllib
from importlib import metadata
from packaging.requirements import Requirement

keep = set(json.loads(sys.argv[1]))
out = []
for path in sys.argv[2:]:
    if path.endswith(".toml"):
        requirements = tomllib.load(open(path, "rb"))["project"]["dependencies"]
    else:
        requirements = [line.split("#")[0].strip() for line in open(path) if line.split("#")[0].strip()]
    for text in requirements:
        if text.startswith(("-", "git+")):
            continue
        requirement = Requirement(text)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        name = requirement.name.lower().replace("_", "-")
        if name in keep:
            continue
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append(str(requirement).split(";")[0])
print(json.dumps(sorted(set(out))))
"""


def install_runtime(out_dir: Path) -> tuple[dict, str, dict]:
    """IsoExec dev venv, then SGLang and slime into it with no dependency resolution."""
    steps = {"setup_dev": sh(f"make setup-dev ISOEXEC_ROOT={VENV}", cwd=ISOEXEC, timeout=5400,
                             log=out_dir / "setup-dev.log")}
    python = str(VENV / "venv/bin/python")
    if steps["setup_dev"]["returncode"]:
        return steps, python, {}
    install = f"uv pip install --no-config --python {python} --no-deps"
    steps["sglang"] = sh(f"{install} -e {SGLANG_ROOT}/python {SGLANG_KERNEL} {SGLANG_ROUTER_WHEEL} -e {SLIME}",
                         log=out_dir / "install-sglang-slime.log")
    (out_dir / "missing.py").write_text(MISSING_REQUIREMENTS)
    missing = sh(f"{python} -I {out_dir / 'missing.py'} '{json.dumps(sorted(KEEP))}' "
                 f"{SGLANG_ROOT}/python/pyproject.toml {SLIME}/requirements.txt")
    steps["missing_requirements"] = missing
    added = json.loads(missing["tail"].strip().splitlines()[-1]) if not missing["returncode"] else []
    if added:
        quoted = " ".join(f"'{item}'" for item in added)
        steps["missing_install"] = sh(f"{install} {quoted}", log=out_dir / "install-missing.log")
    freeze = sh(f"uv pip freeze --no-config --python {python}")
    (out_dir / "freeze.txt").write_text(freeze["tail"])
    return steps, python, {"added_requirements": added}


PREPARE_MODEL = r"""
import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

repo, revision, source, target, drop_mtp = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "1"
snapshot_download(repo, revision=revision, local_dir=source)
if not drop_mtp:
    print("MODEL_READY=" + str(source)); sys.exit(0)
config = json.loads((source / "config.json").read_text())
text = config.get("text_config", config)
text["mtp_num_hidden_layers"] = 0
target.mkdir(parents=True, exist_ok=True)
index = json.loads((source / "model.safetensors.index.json").read_text())
for shard in sorted(set(index["weight_map"].values())):
    if (target / shard).is_file():
        continue
    with safe_open(source / shard, framework="pt", device="cpu") as handle:
        tensors = {name: handle.get_tensor(name) for name in handle.keys() if not name.startswith("mtp.")}
        meta = handle.metadata()
    save_file(tensors, target / f".{shard}.building", metadata=meta)
    os.replace(target / f".{shard}.building", target / shard)
for item in source.iterdir():
    if item.name not in {"config.json", "model.safetensors.index.json", ".cache"} and not item.name.endswith(".safetensors"):
        link = target / item.name
        if not link.exists():
            link.symlink_to(item, target_is_directory=item.is_dir())
(target / "config.json").write_text(json.dumps(config))
index["weight_map"] = {k: v for k, v in index["weight_map"].items() if not k.startswith("mtp.")}
(target / "model.safetensors.index.json").write_text(json.dumps(index))
print("MODEL_READY=" + str(target))
"""

PREPARE_DATA = r"""
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(sys.argv[1])
revision = HfApi().dataset_info("zhuzilin/gsm8k").sha
snapshot_download("zhuzilin/gsm8k", repo_type="dataset", revision=revision, local_dir=root)
train = sorted(p for p in root.rglob("*.parquet") if "train" in p.name)[0]
print("DATASET_REVISION=" + revision)
print("TRAIN_DATA=" + str(train))
Path("/tmp/isoexec_slime_gate_reward.py").write_text(
    "async def constant_reward(args, sample, **kwargs):\n"
    "    return [1.0] * len(sample) if isinstance(sample, list) else 1.0\n")
"""


def megatron_arch_args(config: dict) -> list[str]:
    """Megatron's required architecture arguments, read from the checkpoint; the native model ignores them."""
    text = config.get("text_config", config)
    heads, groups = text["num_attention_heads"], text.get("num_key_value_heads", text["num_attention_heads"])
    args = ["--num-layers", text["num_hidden_layers"], "--hidden-size", text["hidden_size"],
            "--ffn-hidden-size", text["intermediate_size"], "--num-attention-heads", heads,
            "--kv-channels", text.get("head_dim", text["hidden_size"] // heads), "--vocab-size", text["vocab_size"],
            "--max-position-embeddings", text.get("max_position_embeddings", 4096),
            "--normalization", "RMSNorm", "--swiglu", "--disable-bias-linear", "--position-embedding-type", "rope"]
    if not config.get("tie_word_embeddings", text.get("tie_word_embeddings", False)):
        args.append("--untie-embeddings-and-output-weights")
    if groups != heads:
        args += ["--group-query-attention", "--num-query-groups", groups]
    if "rms_norm_eps" in text:
        args += ["--norm-epsilon", text["rms_norm_eps"]]
    rope = text.get("rope_parameters") or {}
    theta = rope.get("rope_theta", text.get("rope_theta"))
    if theta is not None:
        args += ["--rotary-base", theta]
    if "partial_rotary_factor" in rope:
        args += ["--rotary-percent", rope["partial_rotary_factor"]]
    if "num_experts" in text:
        args += ["--num-experts", text["num_experts"], "--moe-router-topk", text["num_experts_per_tok"],
                 "--moe-ffn-hidden-size", text["moe_intermediate_size"], "--moe-aux-loss-coeff", 0]
        if "shared_expert_intermediate_size" in text:
            args += ["--moe-shared-expert-intermediate-size", text["shared_expert_intermediate_size"]]
    return [str(item) for item in args]


def slime_args(case: dict, model_path: str, train_data: str, gate_dir: Path, *, num_rollout: int,
               fault: str | None, config: dict) -> list[str]:
    gpus = case["gpus"]
    engine = case["engine_tp"] * case["engine_pp"]
    out = [
        *megatron_arch_args(config),
        "--hf-checkpoint", model_path, "--prompt-data", train_data, "--input-key", "messages", "--label-key", "label",
        "--apply-chat-template", "--custom-rm-path", "isoexec_slime_gate_reward.constant_reward",
        "--num-rollout", str(num_rollout), "--rollout-batch-size", "1", "--n-samples-per-prompt", "2",
        "--rollout-max-context-len", "256", "--rollout-max-prompt-len", "128", "--rollout-max-response-len", "8",
        "--seq-length", "256", "--rollout-temperature", "1.0", "--rollout-top-p", "1.0", "--rollout-top-k", "-1",
        "--global-batch-size", "2", "--micro-batch-size", "1",
        "--advantage-estimator", "grpo", "--disable-rewards-normalization",
        "--kl-coef", "0.0", "--kl-loss-coef", "0.0", "--entropy-coef", "0.0",
        "--optimizer", "adam", "--lr", "1e-6", "--lr-decay-style", "constant", "--weight-decay", "0.1",
        "--adam-beta1", "0.9", "--adam-beta2", "0.98", "--bf16", "--use-distributed-optimizer",
        "--accumulate-allreduce-grads-in-fp32", "--attention-dropout", "0.0", "--hidden-dropout", "0.0",
        "--actor-num-nodes", "1", "--actor-num-gpus-per-node", str(gpus), "--num-gpus-per-node", str(gpus),
        "--rollout-num-gpus", str(gpus), "--rollout-num-gpus-per-engine", str(engine),
        "--sglang-pp-size", str(case["engine_pp"]),
        "--sglang-dcp-size", str(case.get("engine_dcp", 1)),
        "--sglang-attn-cp-size", str(case.get("engine_prefill_cp", 1)),
        "--colocate", "--no-offload-train", "--no-offload-rollout",
        "--tensor-model-parallel-size", str(case["trainer_tp"]),
        "--pipeline-model-parallel-size", str(case["trainer_pp"]),
        "--context-parallel-size", str(case.get("trainer_cp", 1)),
        "--expert-model-parallel-size", str(case["trainer_ep"]), "--expert-tensor-parallel-size", "1",
        "--sglang-mem-fraction-static", "0.20", "--sglang-max-running-requests", "4",
        "--sglang-context-length", "256", "--update-weight-buffer-size", str(256 * 1024 * 1024),
        "--isoexec-model-package", MODELS[case["model"]]["package"], "--isoexec-gate-dir", str(gate_dir),
        "--isoexec-max-optimizer-steps", "1", "--isoexec-full-logprobs", "--isoexec-verify-weights",
    ]
    if fault:
        out += ["--isoexec-fault", fault]
    return out


def verify(gate_dir: Path, *, num_rollout: int, case: dict) -> dict:
    """Accept the run only if every receipt of plan section 4.1 is present and consistent."""
    def load(pattern):
        return {path.name: json.loads(path.read_text()) for path in sorted(gate_dir.glob(pattern))}

    problems = []
    syncs = load("weights_sync*.json")
    prescores = load("full_logprob_rollout*.json")
    steps = load("optimizer_step*.rank*.json")
    engine_size = case["engine_tp"] * case["engine_pp"]
    num_engines = case["gpus"] // engine_size
    if num_rollout < 2:
        problems.append("the gate needs a W0 rollout and a W1 forward-only probe")
    if sorted(syncs) != [f"weights_sync{n}.json" for n in range(1, num_rollout + 2)]:
        problems.append(f"expected {num_rollout + 1} syncs, got {sorted(syncs)}")
    for name, sync in syncs.items():
        source = sync["source"]
        for engine in sync.get("engines", []):
            ranks = engine.get("ranks", [])
            if sorted(rank["rank"] for rank in ranks if rank is not None) != list(range(engine_size)):
                problems.append(f"{name}: missing or duplicate engine ranks")
            for rank in engine["ranks"]:
                if rank is None or rank["verified_parameters"] != rank["parameters"] \
                        or rank["compared_bytes"] != rank["parameter_bytes"]:
                    problems.append(f"{name}: engine rank did not compare every applied byte: {rank}")
        if len(sync.get("engines", [])) != num_engines:
            problems.append(f"{name}: expected {num_engines} engine receipts")
        if len(sync.get("engine_versions", [])) != num_engines:
            problems.append(f"{name}: expected {num_engines} engine versions")
        if any(str(v) != sync["weight_version"] for v in sync.get("engine_versions", [])):
            problems.append(f"{name}: engines serve {sync.get('engine_versions')} not {sync['weight_version']}")
        if source["parameters"] == 0:
            problems.append(f"{name}: empty source stream")
    ordered = [syncs.get(f"weights_sync{n}.json") for n in range(1, num_rollout + 2)]
    if ordered and ordered[0] is not None and ordered[0]["successful_steps"] != 0:
        problems.append("the first sync (W0) did not precede every optimizer step")
    for rollout in range(num_rollout):
        receipt = prescores.get(f"full_logprob_rollout{rollout}.json")
        if receipt is None or receipt.get("status") != "PASS":
            problems.append(f"rollout {rollout}: no passing full-logprob prescore: {receipt}")
            continue
        # Rollout r consumes sync r+1: W0 for rollout 0, W1 (after the one step) for the probe rollouts.
        expected = ordered[rollout] if rollout < len(ordered) else None
        if expected is not None and expected["successful_steps"] != min(rollout, 1):
            problems.append(f"rollout {rollout}: preceding sync followed {expected['successful_steps']} steps")
        if expected is None or receipt["weight_versions"] != [expected["weight_version"]]:
            problems.append(f"rollout {rollout}: rows came from {receipt['weight_versions']}, expected "
                            f"{None if expected is None else expected['weight_version']}")
    counts = {receipt["successful_steps"] for receipt in steps.values()}
    expected_steps = {f"optimizer_step1.rank{rank}.json" for rank in range(case["gpus"])}
    if set(steps) != expected_steps:
        problems.append(f"optimizer receipts do not cover every trainer rank: {sorted(steps)}")
    if counts != {1}:
        problems.append(f"successful optimizer steps per rank: {sorted(counts)} (expected exactly one)")
    for name, receipt in steps.items():
        if receipt["gradients"]["nonfinite"] or receipt["changed_parameters_all_ranks"] == 0:
            problems.append(f"{name}: gradients or parameter change failed: {receipt}")
    return {"pass": not problems, "problems": problems, "syncs": len(syncs), "prescores": len(prescores),
            "optimizer_step_receipts": len(steps)}


@app.function(image=image, gpu="H100", cpu=16, memory=131072, timeout=10800, volumes={str(CACHE): volume},
              secrets=[modal.Secret.from_name("huggingface")])
def run(run_id: str, case: dict, fault: str | None, num_rollout: int, sources: dict) -> dict:
    out_dir = OUT / run_id
    volume.reload()
    if (out_dir / "started").exists():
        return {"restarted_after_preemption": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "started").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out: dict = {"case": case, "fault": fault, "sources": sources}

    def save(name, value):
        out[name] = value
        (out_dir / "result.json").write_text(json.dumps(out, indent=2, default=str))
        volume.commit()
        return value

    save("host", sh("nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader; nproc"))
    save("sglang_head", sh(f"git -C {SGLANG_ROOT} rev-parse HEAD")["tail"].strip())
    steps, python, added = install_runtime(out_dir)
    save("install", {name: {k: step[k] for k in ("returncode", "seconds")} for name, step in steps.items()} | added)
    if any(step["returncode"] for step in steps.values()):
        save("install_failure", {name: step["tail"] for name, step in steps.items() if step["returncode"]})
        return out
    model = MODELS[case["model"]]
    source_path = CACHE / "models" / f"{model['repo'].split('/')[-1]}@{model['revision']}"
    model_path = source_path.with_name(source_path.name + "-no-mtp") if model["drop_mtp"] else source_path
    (out_dir / "prepare_model.py").write_text(PREPARE_MODEL)
    (out_dir / "prepare_data.py").write_text(PREPARE_DATA)
    prepared = save("prepare_model", sh(f"{python} -I {out_dir / 'prepare_model.py'} {model['repo']} {model['revision']} "
                                        f"{source_path} {model_path} {int(model['drop_mtp'])}"))
    data = save("prepare_data", sh(f"{python} -I {out_dir / 'prepare_data.py'} {CACHE / 'datasets/zhuzilin-gsm8k'}"))
    if prepared["returncode"] or data["returncode"]:
        return out
    lines = dict(line.split("=", 1) for line in data["tail"].splitlines()
                 if line.startswith(("TRAIN_DATA=", "DATASET_REVISION=")))
    train_data, dataset_revision = lines.get("TRAIN_DATA"), lines.get("DATASET_REVISION")
    config = json.loads((Path(model_path) / "config.json").read_text())
    gate_dir = out_dir / "gate"
    env = dict(os.environ, PYTHONPATH=f"/tmp:{ISOEXEC}:{SLIME}", RAY_USE_UVLOOP="0", CUDA_DEVICE_MAX_CONNECTIONS="1",
               MASTER_ADDR="127.0.0.1", no_proxy="127.0.0.1", SLIME_ACCELERATOR="auto")
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    probe = ("import sglang, slime, isoexec.runtimes.sglang.entry as e, isoexec.integrations.slime.actor as a; "
             "from sglang.srt.server_args import ServerArgs; print('IMPORT_PROBE=ok', sglang.__version__)")
    if save("import_probe", sh(f"{python} -c \"{probe}\"", cwd=SLIME, env=env))["returncode"]:
        return out
    ray = str(Path(python).with_name("ray"))
    sh(f"{ray} stop --force", env=env)
    save("ray_start", sh(f"{ray} start --head --node-ip-address 127.0.0.1 --num-gpus {case['gpus']} "
                         "--temp-dir=/tmp/ray --disable-usage-stats", env=env))
    command = " ".join([python, "-m", "isoexec.integrations.slime.train",
                        *slime_args(case, str(model_path), train_data, gate_dir, num_rollout=num_rollout,
                                    fault=fault, config=config)])
    save("manifest", {"isoexec": sources.get("isoexec"), "slime": sources.get("slime"),
                      "sglang": SGLANG[1], "sglang_kernel": SGLANG_KERNEL, "sglang_router": SGLANG_ROUTER_WHEEL,
                      "image": BASE_IMAGE, "model": model, "model_path": str(model_path),
                      "dataset": {"repo": "zhuzilin/gsm8k", "revision": dataset_revision},
                      "case": case, "fault": fault, "command": command})
    (out_dir / "run_manifest.json").write_text(json.dumps(out["manifest"], indent=2))
    job = save("job", sh(command, cwd=SLIME, env=dict(env, RAY_ADDRESS="127.0.0.1:6379"), timeout=9000,
                         log=out_dir / "train.log"))
    sh(f"{ray} stop --force", env=env)
    if fault:
        log = (out_dir / "train.log").read_text(errors="replace")
        save("negative", {"failed": job["returncode"] != 0, "refusal_seen": FAULT_REFUSALS[fault] in log,
                          "pass": job["returncode"] != 0 and FAULT_REFUSALS[fault] in log})
        return out
    if job["returncode"] == 0:
        verdict = save("verify", verify(gate_dir, num_rollout=num_rollout, case=case))
        (out_dir / "one_step_gate.json").write_text(json.dumps(verdict, indent=2))
    return out


@app.local_entrypoint()
def main(case: str = "tp1pp1", case_json: str = "", fault: str = "", num_rollout: int = 2):
    """``--case-json`` runs a team-specified layout, e.g. '{"name":"tp2","model":"qwen3_5_0_8b","gpus":2,
    "trainer_tp":2,"trainer_pp":1,"trainer_ep":1,"engine_tp":2,"engine_pp":1}'."""
    if num_rollout < 2:
        raise SystemExit("--num-rollout must be at least 2: W0 training followed by a W1 forward-only probe")
    if case_json:
        spec = json.loads(case_json)
        case = spec.pop("name")
        CASES[case] = spec
    if case not in CASES:
        raise SystemExit(f"unknown case {case!r}; known: {sorted(CASES)}")
    spec = CASES[case]
    trainer = spec["trainer_tp"] * spec["trainer_pp"] * spec.get("trainer_cp", 1)
    if spec["gpus"] % (spec["engine_tp"] * spec["engine_pp"]) or spec["gpus"] % trainer:
        raise SystemExit(f"case {case}: GPUs must hold whole trainer and engine model-parallel groups")
    if fault and fault not in FAULT_REFUSALS:
        raise SystemExit(f"unknown fault {fault!r}; known: {sorted(FAULT_REFUSALS)}")
    run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{case}" + (f"-{fault}" if fault else "")
    print(f"RUN_ID={run_id} SOURCES={json.dumps(SOURCES)}")
    result = run.with_options(gpu=f"H100:{spec['gpus']}").remote(run_id, spec, fault or None, num_rollout, SOURCES)
    print("RESULT=" + json.dumps({key: result.get(key) for key in ("install", "job", "verify", "negative")},
                                 default=lambda value: value if not isinstance(value, dict) else
                                 {k: value[k] for k in value if k != "tail"}))
