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
import re
import signal
import subprocess
import time
from pathlib import Path

import modal

BASE_IMAGE = ("novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron"
              "@sha256:41c779f16c141e9eb42259a848f0a1dea4a2e0da78173b5f5bb1d4547ce2e38a")
SGLANG = ("https://github.com/sgl-project/sglang.git", "297e54fd105e974cdf401e5b4d20253a22c16f90")  # v0.5.23
SGLANG_KERNEL = "sglang-kernel==0.4.10"  # v0.5.23's python/pyproject.toml pin
# The release wheel of tag v0.5.23 (= SGLANG[1]); the source build needs a Rust toolchain the image lacks.
# The checkout stays for its pyproject (dependency pins) and the commit check.
SGLANG_WHEEL = "sglang==0.5.23"
# slime's Dockerfile replaces the PyPI router with this build (docker/Dockerfile, sglang-router 0.3.2).
SGLANG_ROUTER_WHEEL = ("https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/"
                       "sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl")
# Packages the IsoExec venv already pins; SGLang's/slime's declared versions must not replace them.
KEEP = {"torch", "torchvision", "torchaudio", "triton", "transformers", "flashinfer-python", "flashinfer-cubin",
        "flashinfer-jit-cache", "ray", "numpy", "megatron-core", "nvidia-nccl-cu13", "nvidia-cutlass-dsl",
        "sglang", "sglang-kernel", "sglang-router", "slime", "isoexec", "tokenizers", "safetensors"}
# SGLang's prebuilt CUDA extensions for its own torch: the native model runs IsoExec's kernels, and these
# would shadow or sit beside the environment's builds (sgl-flash-mla beside SkyRL's flash-mla).
SKIP = {"sgl-flash-mla", "sgl-deep-ep", "sgl-deep-gemm", "nvshmem4py-cu13", "flash-attn-4", "nvidia-mathdx"}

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
    # Wil's matrix (2026-11-10), Qwen1.5-MoE-A2.7B on the fewest H100s that hold it. 14.3B parameters do not
    # fit one GPU, so Adam states live on the host (CPU offload) and gradients stay bf16; trainer TP>1 runs SP.
    "p1": {"model": "qwen1_5_moe_a2_7b", "gpus": 4, "trainer_tp": 1, "trainer_pp": 1, "trainer_ep": 1,
           "engine_tp": 4, "engine_pp": 1, "cpu_offload": True, "engine_memory": 0.20, "host_memory_mb": 307200},
    "p2": {"model": "qwen1_5_moe_a2_7b", "gpus": 4, "trainer_tp": 4, "trainer_pp": 1, "trainer_ep": 1,
           "engine_tp": 1, "engine_pp": 1, "cpu_offload": True, "engine_memory": 0.45, "host_memory_mb": 307200},
    # The verl Model Runner V2 qualification cases (eric/experiment/verl-mrv2-paper), on slime + SGLang.
    # SGLang's tp_size counts every GPU of an engine: attention TP = engine_tp / engine_attn_dp.
    # case2: inference TP2 DP2 EP4 (engine SP is not implemented), trainer TP2 DP2 EP4 ETP1 SP.
    "case2": {"model": "qwen1_5_moe_a2_7b", "gpus": 4, "trainer_tp": 2, "trainer_pp": 1, "trainer_ep": 4,
              "engine_tp": 4, "engine_pp": 1, "engine_attn_dp": 2, "engine_ep": 4,
              "cpu_offload": True, "engine_memory": 0.25, "host_memory_mb": 307200},
    # case3 is inference PP2 PCP2 DCP2 TP1 on vLLM; SGLang v0.5.23 refuses DCP with prefill CP
    # (arg_groups/parallel_hook.py), so this layout drops DCP (Wil, 2026-11-10). trainer TP2 PP2 EP2 SP.
    "case3": {"model": "qwen1_5_moe_a2_7b", "gpus": 4, "trainer_tp": 2, "trainer_pp": 2, "trainer_ep": 2,
              "engine_tp": 2, "engine_pp": 2, "engine_prefill_cp": 2,
              "cpu_offload": True, "engine_memory": 0.35, "host_memory_mb": 307200},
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


#: A job whose log stops growing this long is treated as stuck. The engine's whole decode-graph capture
#: (the longest phase observed, 475 s for tp1pp1) fits inside it.
STALL_SECONDS = 600
JOB_TIMEOUT = 3600


def watched(command: str, *, cwd: Path, env: dict, log: Path, dump: Path, python: str) -> dict:
    """Run the training job; on a silent log or overrun, record why it is stuck before stopping it.

    The log is committed every two minutes so a running job can be read from the volume.
    """
    start = time.monotonic()
    reason = None
    with log.open("w") as stream:
        proc = subprocess.Popen(command, shell=True, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        size, grew, committed = 0, start, start
        while proc.poll() is None:
            time.sleep(10)
            now = time.monotonic()
            if log.stat().st_size != size:
                size, grew = log.stat().st_size, now
            if now - grew > STALL_SECONDS:
                reason = f"log silent for {int(now - grew)} s"
            elif now - start > JOB_TIMEOUT:
                reason = f"job still running after {JOB_TIMEOUT} s"
            if reason:
                break
            if now - committed > 120:
                volume.commit()
                committed = now
    if reason:
        stall_report(dump, log, reason, env=env, python=python)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    output = log.read_text(errors="replace")
    return {"command": command, "returncode": proc.returncode, "stalled": reason,
            "seconds": round(time.monotonic() - start, 1), "tail": output[-8000:]}


def stall_report(dump: Path, log: Path, reason: str, *, env: dict, python: str) -> None:
    """Python stacks of every process, the engine's HTTP answers and Ray's worker logs, under ``dump``."""
    dump.mkdir(parents=True, exist_ok=True)
    (dump / "reason.txt").write_text(reason)
    sh("ps -eo pid,ppid,etime,rss,args --sort=pid", log=dump / "ps.txt")
    spy = Path(python).with_name("py-spy")
    # SGLang retitles its processes (sglang::scheduler), so select by executable, not by command line.
    sh("for p in $(ls /proc | grep -E '^[0-9]+$'); do case \"$(readlink /proc/$p/exe 2>/dev/null)\" in *python*) "
       "echo \"=== $p $(tr '\\0' ' ' < /proc/$p/cmdline | cut -c1-300)\"; "
       f"timeout 60 {spy} dump --nonblocking --pid $p 2>&1;; esac; done", env=env, timeout=1800,
       log=dump / "py-spy.txt")
    ports = re.findall(r"Ports for engine \d+: \{'host': '([^']+)', 'port': (\d+)", log.read_text(errors="replace"))
    urls = [f"http://{host}:{port}{path}" for host, port in ports for path in ("/health", "/get_server_info",
                                                                              "/health_generate")]
    if urls:
        probe = ("import sys, urllib.request\nfor url in sys.argv[1:]:\n    try:\n"
                 "        print(url, urllib.request.urlopen(url, timeout=20).read()[:4000])\n"
                 "    except Exception as error:\n        print(url, 'ERROR', repr(error))\n")
        (dump / "probe.py").write_text(probe)
        sh(f"{python} {dump / 'probe.py'} {' '.join(urls)}", timeout=600, log=dump / "http.txt")
    # With faulthandler on, SIGABRT writes every thread's stack to stderr, which Ray keeps in the worker
    # logs copied next: SGLang's retitled schedulers and the HTTP process each engine actor spawned.
    sh("for p in $(pgrep -f 'ray::SGLangEngine'); do pkill -ABRT -P $p; done; pkill -ABRT -f 'sglang::'; sleep 15",
       log=dump / "abort.txt")
    sh(f"cp -r /tmp/ray/session_latest/logs {dump / 'ray-logs'}", timeout=600, log=dump / "copy.txt")
    volume.commit()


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
    """IsoExec dev venv, then SGLang and slime into it; nothing already installed may change version.

    SGLang, its kernel wheel, the router and slime go in without resolution. Their other declared
    requirements that are absent go in with dependencies, constrained to every installed version, so
    a requirement that would move an installed package fails the install instead.
    """
    steps = {"setup_dev": sh(f"make setup-dev ISOEXEC_ROOT={VENV}", cwd=ISOEXEC, timeout=5400,
                             log=out_dir / "setup-dev.log")}
    python = str(VENV / "venv/bin/python")
    if steps["setup_dev"]["returncode"]:
        return steps, python, {}
    install = f"uv pip install --no-config --python {python} --no-deps"
    steps["sglang"] = sh(f"{install} {SGLANG_WHEEL} {SGLANG_KERNEL} {SGLANG_ROUTER_WHEEL} -e {SLIME}",
                         log=out_dir / "install-sglang-slime.log")
    (out_dir / "missing.py").write_text(MISSING_REQUIREMENTS)
    missing = sh(f"{python} -I {out_dir / 'missing.py'} '{json.dumps(sorted(KEEP | SKIP))}' "
                 f"{SGLANG_ROOT}/python/pyproject.toml {SLIME}/requirements.txt")
    steps["missing_requirements"] = missing
    added = json.loads(missing["tail"].strip().splitlines()[-1]) if not missing["returncode"] else []
    conflicts: list[dict] = []
    if added:
        pins = out_dir / "constraints.txt"
        steps["constraints"] = sh(f"{python} -I -c \"from importlib import metadata; print('\\n'.join("
                                  f"sorted({{d.metadata['Name'] + '==' + d.version for d in metadata.distributions()}})))\""
                                  f" > {pins}")
        # One at a time: a requirement that conflicts with the pinned environment (e.g. outlines 0.1.11 against
        # vLLM's outlines-core) is recorded and left out; the import probe and contract checks decide whether
        # anything on the gate's path needed it.
        for item in added:
            result = sh(f"uv pip install --no-config --python {python} -c {pins} '{item}'")
            if result["returncode"]:
                conflicts.append({"requirement": item, "reason": result["tail"][-600:]})
        added = [item for item in added if item not in {c["requirement"] for c in conflicts}]
        (out_dir / "install-conflicts.json").write_text(json.dumps(conflicts, indent=2))
        steps["conflicting_requirements"] = {"returncode": 0, "seconds": 0,
                                             "tail": json.dumps([c["requirement"] for c in conflicts])}
    sh(f"uv pip freeze --no-config --python {python}", log=out_dir / "freeze.txt")
    return steps, python, {"added_requirements": added,
                           "conflicting_requirements": [c["requirement"] for c in conflicts]}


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
        # Megatron's --rotary-base is an int; HF configs write it as 1000000.0.
        if float(theta) != int(float(theta)):
            raise ValueError(f"rope_theta {theta} is not integral; Megatron takes an int --rotary-base")
        args += ["--rotary-base", int(float(theta))]
    if "partial_rotary_factor" in rope:
        args += ["--rotary-percent", rope["partial_rotary_factor"]]
    if "num_experts" in text:
        args += ["--num-experts", text["num_experts"], "--moe-router-topk", text["num_experts_per_tok"],
                 "--moe-ffn-hidden-size", text["moe_intermediate_size"], "--moe-aux-loss-coeff", 0,
                 "--moe-token-dispatcher-type", "alltoall"]
        if "shared_expert_intermediate_size" in text:
            args += ["--moe-shared-expert-intermediate-size", text["shared_expert_intermediate_size"]]
    return [str(item) for item in args]


def slime_args(case: dict, model_path: str, train_data: str, gate_dir: Path, *, num_rollout: int,
               fault: str | None, config: dict) -> list[str]:
    gpus = case["gpus"]
    engine = case["engine_tp"] * case["engine_pp"]
    # One sample per trainer DP rank at least: slime requires the global batch to divide over DP.
    samples = max(2, gpus // (case["trainer_tp"] * case["trainer_pp"] * case.get("trainer_cp", 1)))
    out = [
        *megatron_arch_args(config),
        "--hf-checkpoint", model_path, "--prompt-data", train_data, "--input-key", "messages", "--label-key", "label",
        "--apply-chat-template", "--custom-rm-path", "isoexec_slime_gate_reward.constant_reward",
        "--num-rollout", str(num_rollout), "--rollout-batch-size", "1", "--n-samples-per-prompt", str(samples),
        "--rollout-max-context-len", "256", "--rollout-max-prompt-len", "128", "--rollout-max-response-len", "8",
        "--seq-length", "256", "--rollout-temperature", "1.0", "--rollout-top-p", "1.0", "--rollout-top-k", "-1",
        "--global-batch-size", str(samples), "--micro-batch-size", "1",
        "--advantage-estimator", "grpo", "--disable-rewards-normalization",
        "--kl-coef", "0.0", "--kl-loss-coef", "0.0", "--entropy-coef", "0.0",
        "--optimizer", "adam", "--lr", "1e-6", "--lr-decay-style", "constant", "--weight-decay", "0.1",
        "--adam-beta1", "0.9", "--adam-beta2", "0.98", "--bf16", "--use-distributed-optimizer",
        "--attention-dropout", "0.0", "--hidden-dropout", "0.0",
        "--actor-num-nodes", "1", "--actor-num-gpus-per-node", str(gpus), "--num-gpus-per-node", str(gpus),
        "--rollout-num-gpus", str(gpus), "--rollout-num-gpus-per-engine", str(engine),
        "--sglang-pp-size", str(case["engine_pp"]),
        "--sglang-dcp-size", str(case.get("engine_dcp", 1)),
        "--sglang-attn-cp-size", str(case.get("engine_prefill_cp", 1)),
        "--colocate", "--no-offload-train", "--no-offload-rollout",
        "--tensor-model-parallel-size", str(case["trainer_tp"]),
        "--pipeline-model-parallel-size", str(case["trainer_pp"]),
        "--context-parallel-size", str(case.get("trainer_cp", 1)),
        # MegatronModel: expert TP equals TP at EP=1 and is one at EP>1.
        "--expert-model-parallel-size", str(case["trainer_ep"]),
        "--expert-tensor-parallel-size", str(case["trainer_tp"] if case["trainer_ep"] == 1 else 1),
        "--sglang-mem-fraction-static", str(case.get("engine_memory", 0.20)), "--sglang-max-running-requests", str(max(4, samples)),
        "--sglang-context-length", "256", "--update-weight-buffer-size", str(256 * 1024 * 1024),
        "--isoexec-model-package", MODELS[case["model"]]["package"], "--isoexec-gate-dir", str(gate_dir),
        "--isoexec-max-optimizer-steps", "1", "--isoexec-full-logprobs", "--isoexec-verify-weights",
    ]
    if case.get("cpu_offload"):
        # Megatron's hybrid-device optimizer rides the precision-aware path; bf16 gradients halve the buffer.
        out += ["--optimizer-cpu-offload", "--use-precision-aware-optimizer", "--optimizer-offload-fraction", "1.0"]
    else:
        out += ["--accumulate-allreduce-grads-in-fp32"]
    if case["trainer_tp"] > 1:
        out += ["--sequence-parallel"]
    if case.get("engine_attn_dp", 1) > 1:
        out += ["--sglang-attn-dp-size", str(case["engine_attn_dp"])]
    if case.get("engine_ep", 1) > 1:
        out += ["--sglang-ep-size", str(case["engine_ep"])]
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


def _prepare(out_dir: Path, case: dict, save) -> dict | None:
    """Install the runtime and stage the pinned model and dataset; ``None`` after a recorded failure."""
    save("sglang_head", sh(f"git -C {SGLANG_ROOT} rev-parse HEAD")["tail"].strip())
    steps, python, added = install_runtime(out_dir)
    save("install", {name: {k: step[k] for k in ("returncode", "seconds")} for name, step in steps.items()} | added)
    if any(step["returncode"] for step in steps.values()):
        save("install_failure", {name: step["tail"] for name, step in steps.items() if step["returncode"]})
        return None
    model = MODELS[case["model"]]
    source_path = CACHE / "models" / f"{model['repo'].split('/')[-1]}@{model['revision']}"
    model_path = source_path.with_name(source_path.name + "-no-mtp") if model["drop_mtp"] else source_path
    (out_dir / "prepare_model.py").write_text(PREPARE_MODEL)
    (out_dir / "prepare_data.py").write_text(PREPARE_DATA)
    prepared = save("prepare_model", sh(f"{python} -I {out_dir / 'prepare_model.py'} {model['repo']} {model['revision']} "
                                        f"{source_path} {model_path} {int(model['drop_mtp'])}"))
    data = save("prepare_data", sh(f"{python} -I {out_dir / 'prepare_data.py'} {CACHE / 'datasets/zhuzilin-gsm8k'}"))
    if prepared["returncode"] or data["returncode"]:
        return None
    lines = dict(line.split("=", 1) for line in data["tail"].splitlines()
                 if line.startswith(("TRAIN_DATA=", "DATASET_REVISION=")))
    env = dict(os.environ, PYTHONPATH=f"/tmp:{ISOEXEC}:{SLIME}", RAY_USE_UVLOOP="0", CUDA_DEVICE_MAX_CONNECTIONS="1",
               MASTER_ADDR="127.0.0.1", no_proxy="127.0.0.1", SLIME_ACCELERATOR="auto",
               # Keep scheduler snapshot sends nonblocking during startup diagnostics.
               # ZmqShmLoadSnapshotReader still writes SHM under file locks.
               SGLANG_LOAD_SNAPSHOT_USE_ZMQ="1",
               # Every Python process dumps its stacks on SIGABRT for the stall report.
               PYTHONFAULTHANDLER="1")
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    config = json.loads((Path(model_path) / "config.json").read_text())
    return {"python": python, "env": env, "model": model, "model_path": str(model_path), "config": config,
            "train_data": lines.get("TRAIN_DATA"), "dataset_revision": lines.get("DATASET_REVISION")}


def _recorder(out_dir: Path, out: dict):
    def save(name, value):
        out[name] = value
        (out_dir / "result.json").write_text(json.dumps(out, indent=2, default=str))
        volume.commit()
        return value

    return save


# CPU tests that exercise the code paths this gate runs; Linux has the triton/megatron the Mac lacks.
PREFLIGHT_TESTS = [
    "isoexec/runtimes/sglang/tests", "isoexec/integrations/slime/tests", "tools/validation/test_slime_gate_cpu.py",
    "isoexec/runtimes/megatron/tests", "isoexec/runtimes/vllm/tests/test_definition_cpu.py",
    "isoexec/runtimes/vllm/tests/test_attention_core_cpu.py", "isoexec/runtimes/vllm/tests/test_gdn_core_cpu.py",
    "isoexec/integrations/skyrl/tests/test_native_weight_sync_cpu.py", "isoexec/ops/collectives/tests",
]


@app.function(image=image, cpu=8, memory=32768, timeout=5400, volumes={str(CACHE): volume})
def preflight(run_id: str, case: dict, num_rollout: int, sources: dict) -> dict:
    """Everything decidable without a GPU, in the GPU run's exact environment."""
    out_dir = OUT / run_id / "preflight"
    volume.reload()
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"case": case, "sources": sources}
    save = _recorder(out_dir, out)
    staged = _prepare(out_dir, case, save)
    if staged is None:
        return out
    python, env = staged["python"], staged["env"]
    # A driverless host: megatron's imports dlopen libcuda (flash_mla). The toolkit's stub satisfies the
    # loader while every CUDA call still fails, so CPU-only code paths run and GPU paths stay unreachable.
    stub = Path("/tmp/libcuda-stub")
    stub.mkdir(exist_ok=True)
    if not (stub / "libcuda.so.1").exists():
        (stub / "libcuda.so.1").symlink_to("/usr/local/cuda/lib64/stubs/libcuda.so")
    env = dict(env, LD_LIBRARY_PATH=f"{stub}:{env.get('LD_LIBRARY_PATH', '')}")
    save("isoexec_tests", sh(f"{python} -m pytest -q -p no:cacheprovider {' '.join(PREFLIGHT_TESTS)}", cwd=ISOEXEC,
                             env=env, log=out_dir / "isoexec-tests.log"))
    save("slime_tests", sh(f"{python} -m pytest -q -p no:cacheprovider tests/test_weight_sync_cpu.py "
                           "tests/test_megatron_argument_validation.py", cwd=SLIME, env=env,
                           log=out_dir / "slime-tests.log"))
    args = slime_args(case, staged["model_path"], staged["train_data"], out_dir / "gate", num_rollout=num_rollout,
                      fault=None, config=staged["config"])
    spec = json.dumps({"slime_args": args})
    (out_dir / "preflight_spec.json").write_text(spec)
    save("contracts", sh(f"{python} {ISOEXEC}/tools/validation/slime_gate_preflight.py {out_dir / 'preflight_spec.json'}",
                         cwd=SLIME, env=env, log=out_dir / "contracts.log"))
    return out


@app.function(image=image, gpu="H100", cpu=16, memory=131072, timeout=10800, volumes={str(CACHE): volume})
def run(run_id: str, case: dict, fault: str | None, num_rollout: int, sources: dict) -> dict:
    out_dir = OUT / run_id
    volume.reload()
    if (out_dir / "started").exists():
        return {"restarted_after_preemption": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "started").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out: dict = {"case": case, "fault": fault, "sources": sources}
    save = _recorder(out_dir, out)
    save("host", sh("nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader; nproc"))
    staged = _prepare(out_dir, case, save)
    if staged is None:
        return out
    python, env, model_path = staged["python"], staged["env"], staged["model_path"]
    gate_dir = out_dir / "gate"
    # The contract checks again, now with CUDA: slime's ServerArgs construction resolves its accelerator.
    spec_path = out_dir / "preflight_spec.json"
    spec_path.write_text(json.dumps({"slime_args": slime_args(case, model_path, staged["train_data"], out_dir / "preflight-gate",
                                                              num_rollout=num_rollout, fault=fault,
                                                              config=staged["config"])}))
    if save("contracts", sh(f"{python} {ISOEXEC}/tools/validation/slime_gate_preflight.py {spec_path}", cwd=SLIME,
                            env=env, log=out_dir / "contracts.log"))["returncode"]:
        return out
    ray = str(Path(python).with_name("ray"))
    sh(f"{ray} stop --force", env=env)
    save("ray_start", sh(f"{ray} start --head --node-ip-address 127.0.0.1 --num-gpus {case['gpus']} "
                         "--temp-dir=/tmp/ray --disable-usage-stats", env=env))
    command = " ".join([python, "-m", "isoexec.integrations.slime.train",
                        *slime_args(case, model_path, staged["train_data"], gate_dir, num_rollout=num_rollout,
                                    fault=fault, config=staged["config"])])
    save("manifest", {"isoexec": sources.get("isoexec"), "slime": sources.get("slime"),
                      "sglang": SGLANG[1], "sglang_wheel": SGLANG_WHEEL, "sglang_kernel": SGLANG_KERNEL, "sglang_router": SGLANG_ROUTER_WHEEL,
                      "image": BASE_IMAGE, "model": staged["model"], "model_path": model_path,
                      "dataset": {"repo": "zhuzilin/gsm8k", "revision": staged["dataset_revision"]},
                      "case": case, "fault": fault, "command": command})
    (out_dir / "run_manifest.json").write_text(json.dumps(out["manifest"], indent=2))
    job = save("job", watched(command, cwd=SLIME, env=dict(env, RAY_ADDRESS="127.0.0.1:6379"),
                               log=out_dir / "train.log", dump=out_dir / "stall", python=python))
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
def main(case: str = "tp1pp1", case_json: str = "", fault: str = "", num_rollout: int = 2, stage: str = "preflight"):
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
    if stage == "preflight":
        checked = preflight.remote(run_id, spec, num_rollout, SOURCES)
        summary = {key: value.get("returncode") for key, value in checked.items()
                   if isinstance(value, dict) and "returncode" in value}
        print("PREFLIGHT_SUMMARY=" + json.dumps(summary | {"install": checked.get("install")}))
        for key in ("install_failure", "contracts", "isoexec_tests", "slime_tests"):
            value = checked.get(key)
            if isinstance(value, dict) and value.get("returncode"):
                print(f"--- {key}\n{value['tail']}")
            elif key == "install_failure" and value:
                print(f"--- {key}\n{json.dumps(value)[-6000:]}")
        return
    if stage != "gpu":
        raise SystemExit("--stage is preflight or gpu")
    result = run.with_options(gpu=f"H100:{spec['gpus']}", memory=spec.get("host_memory_mb", 131072),
                              cpu=max(16, 8 * spec["gpus"])).remote(run_id, spec, fault or None, num_rollout, SOURCES)
    print("RESULT=" + json.dumps({key: result.get(key) for key in ("install", "job", "verify", "negative")},
                                 default=lambda value: value if not isinstance(value, dict) else
                                 {k: value[k] for k in value if k != "tail"}))
