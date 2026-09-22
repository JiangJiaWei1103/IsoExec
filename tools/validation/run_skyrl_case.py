#!/usr/bin/env python3
"""Run one parallelism-campaign case through native SkyRL + IsoExec and write its evidence.

One attempt directory (``--out``) receives everything the offline verifier needs: source and
environment manifests, the pinned checkpoint manifest, the driver's expected full-row keys, the
trainer ranks' exact compared rows, the negative-control sub-run, changed-weight digests, both
sides' weight-sync acknowledgements, the raw logs and a ``gate.json`` whose status is derived
from machine-checked predicates (never copied from a log line).

The positive run performs ``--iterations`` native training iterations; the optional negative
control first flips one bit of a non-sampled engine entry and requires the production comparison
to refuse before any optimizer step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ENTRY = HERE / "skyrl_synthetic_ppo.py"
METRICS_RE = re.compile(r"(\{'policy_entropy':.*?\})")
VERIFIED_RE = re.compile(r"'policy/full_logprobs_verified_rows':\s*(\d+)")
PRESCORE_RE = re.compile(r"\[ISOEXEC-PRESCORE\] PASS (\{.*\})")
REFUSAL_RE = re.compile(
    r"full_distribution\.bits: row=(\d+) token=(\d+) trainer=0x([0-9a-f]{8}) engine=0x([0-9a-f]{8}) mismatch_count=(\d+)"
)
WEIGHTS_RE = re.compile(
    r"\[ISOEXEC-WEIGHTS\] (sent|applied) version=(\S+) sha256=([0-9a-f]+)"
    r"(?: (?:pid|rank)=(\d+))?(?: source_sha256=([0-9a-f]+))?"
)
#: identity carried by the newer weight lines: the rank a stream was cut for, and the worker that acknowledged
WEIGHTS_DST_RE = re.compile(r" dst_tp=(\d+)/(\d+)(?: dst_ep=(\d+)/(\d+))?")
WEIGHTS_AT_RE = re.compile(r" tp=(\d+)/(\d+) pp=(\d+)/(\d+)(?: ep=(\d+)/(\d+))?")
#: one replica = one server actor, or one ``EngineCore_DP<r>`` of an actor that runs vLLM data parallelism itself
ENGINE_ACTOR_RE = re.compile(r"\(VLLMServerActor pid=(\d+)\)(?:.*?\(EngineCore_DP(\d+) pid=\d+\))?")
CENSUS_RE = re.compile(
    r"\[ISOEXEC-ROWINV-LOGPROB\] CENSUS pid=(\d+) calls=(\d+) served=(\d+) declined=(\d+) tokens=(\d+)"
)
STAGE_RE = re.compile(
    r"\(MegatronPolicyWorkerBase pid=(\d+)\).*\[ISOEXEC-ISOEXEC\] trainer host built: stage=\{'offset': (\d+), "
    r"'count': (\d+), 'pre_process': (True|False), 'post_process': (True|False)\}.*?(?: pp_rank=(\d+))?(?: params=|$)"
)
SP_RE = re.compile(
    r"\[ISOEXEC-SP\] pid=(\d+) tp_rank=(\d+) tp=(\d+) packed_tokens=(\d+) stream_tokens=(\d+) chunk=\[(\d+),(\d+)\)"
)
ENGINE_STAGE_RE = re.compile(
    r"\(VLLMServerActor pid=(\d+)\).*\[ISOEXEC-ENGINE-PP\] STAGE pid=(\d+) pp_rank=(\d+) pp=(\d+) tp_rank=(\d+) tp=(\d+) "
    r"rows=\[(\d+),(\d+)\) of=(\d+) pre=(True|False) post=(True|False)"
)
ENGINE_EP_OWNER_RE = re.compile(
    r"\(VLLMServerActor pid=(\d+)\).*\[ISOEXEC-ENGINE-EP\] OWNER pid=(\d+) ep_rank=(\d+) ep=(\d+) dp_rank=(\d+) dp=(\d+) "
    r"tp_rank=(\d+) tp=(\d+) experts=\[(\d+),(\d+)\) of=(\d+)"
)
ENGINE_STAGE_FORWARD_RE = re.compile(
    r"\[ISOEXEC-ENGINE-PP\] FORWARD#(\d+) pid=(\d+) pp_rank=(\d+) rows=\[(\d+),(\d+)\) tokens=(\d+) input=(\w+)"
)
CP_RE = re.compile(
    r"\[ISOEXEC-CP\] pid=(\d+) cp_rank=(\d+) cp=(\d+) sequences=(\d+) global_tokens=(\d+) local_tokens=(\d+)"
)
EP_CENSUS_RE = re.compile(
    r"\[ISOEXEC-MOE-EP\] CENSUS pid=(\d+) ep_rank=(\d+) ep=(\d+) calls=(\d+) "
    r"routes_sent=\[([0-9, ]*)\] routes_received=\[([0-9, ]*)\](?: group=(\S+))?"
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def write_artifact_hashes(root: pathlib.Path) -> None:
    """Hash owned files; record W&B links without following targets outside the attempt."""
    links = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            name = path.relative_to(root).as_posix()
            if not name.startswith("wandb/"):
                raise ValueError(f"Only W&B telemetry may be a symlink: {name}")
            links[name] = os.readlink(path)
    write_json(root / "SYMLINKS.json", {"schema_version": 1, "links": links})
    sums = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name != "SHA256SUMS":
            sums.append(f"{sha256_file(path)}  {path.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def run_logged(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str], log: pathlib.Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[case] $ {' '.join(cmd)}", flush=True)
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line)
            print(line, end="", flush=True)
        return proc.wait()


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


# --- manifests -----------------------------------------------------------------------------------


def source_manifest(source_root: pathlib.Path, expect: dict[str, str | None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("SkyRL", "IsoExec"):
        repo = source_root / name
        head = git(repo, "rev-parse", "HEAD")
        tree = git(repo, "rev-parse", "HEAD^{tree}")
        dirty = git(repo, "status", "--porcelain")
        if dirty:
            raise RuntimeError(f"{name} job-local checkout is dirty; the tested snapshot must be exact:\n{dirty}")
        want = expect.get(name)
        if want and want != head:
            raise RuntimeError(f"{name} HEAD {head} != expected {want}")
        out[name] = {"path": str(repo), "head": head, "tree": tree, "dirty": False}
    import isoexec
    import skyrl

    out["driver_imports"] = {"isoexec": os.path.abspath(isoexec.__file__), "skyrl": os.path.abspath(skyrl.__file__)}
    return out


def environment_manifest() -> dict[str, Any]:
    from importlib import metadata

    def version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    import torch

    env: dict[str, Any] = {
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "packages": {
            name: version(name)
            for name in (
                "vllm",
                "ray",
                "transformers",
                "megatron-core",
                "megatron-bridge",
                "numpy",
                "triton",
                "nvidia-cutlass-dsl",
                "flash-attn-3",
                "flashinfer-python",
                "safetensors",
                "huggingface-hub",
            )
        },
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "env_flags": {k: v for k, v in os.environ.items() if k.startswith(("ISOEXEC", "SKYRL_", "VLLM_", "NCCL_"))},
    }
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"], text=True
        )
        env["gpus"] = [line.strip() for line in smi.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001 - evidence only
        env["gpus"] = f"unavailable: {exc}"
    # NCCL/CUDA runtime facts are read from the training log; the runner never initializes CUDA.
    return env


def fetch_checkpoint(repo: str, revision: str) -> pathlib.Path:
    from huggingface_hub import snapshot_download

    path = pathlib.Path(snapshot_download(repo_id=repo, revision=revision))
    if revision not in str(path):
        raise RuntimeError(f"snapshot path {path} does not carry revision {revision}")
    return path


SMALL_CHECKPOINT_FILES = [
    "config.json",
    "generation_config.json",
    "configuration_*.py",
    "modeling_*.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
]


def build_generated_fixture(
    generator: dict[str, Any], repo: str, revision: str, out: pathlib.Path
) -> tuple[pathlib.Path, dict]:
    """A deterministic random-weight fixture built inside the job from a released checkpoint's SMALL
    files (config, remote-code modules, tokenizer; never the weights). Only ``tiny_mimo`` exists:
    ``make_tiny_mimo.py`` keeps MiMo's attention geometry and vocabulary and shrinks depth/width.
    The case may pin the expected safetensors digest; a different digest refuses the run."""
    from huggingface_hub import snapshot_download

    if generator.get("kind") != "tiny_mimo":
        raise SystemExit(f"unknown model generator {generator.get('kind')!r}")
    source = pathlib.Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=SMALL_CHECKPOINT_FILES))
    if revision not in str(source):
        raise RuntimeError(f"snapshot path {source} does not carry revision {revision}")
    subprocess.check_call(
        [
            sys.executable,
            str(pathlib.Path(__file__).with_name("make_tiny_mimo.py")),
            "--source",
            str(source),
            "--output",
            str(out),
            "--verify",
        ]
    )
    report = json.loads((out / "tiny-mimo-manifest.json").read_text())
    expected = generator.get("safetensors_sha256")
    if expected and report["safetensors_sha256"] != expected:
        raise SystemExit(f"generated fixture digest {report['safetensors_sha256']} != pinned {expected}")
    return out, report


def model_manifest(path: pathlib.Path, repo: str | None, revision: str | None) -> dict[str, Any]:
    files = {}
    for p in sorted(path.iterdir()):
        if p.is_file():
            files[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    raw = json.loads((path / "config.json").read_text())
    text = raw.get("text_config", raw)
    tie = raw.get("tie_word_embeddings", text.get("tie_word_embeddings"))
    tok = path / "tokenizer.json"
    return {
        "repo": repo,
        "revision": revision,
        "path": str(path),
        "files": files,
        "architectures": raw.get("architectures"),
        "model_type": raw.get("model_type"),
        "vocab_size": text.get("vocab_size"),
        "hidden_size": text.get("hidden_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "tie_word_embeddings": tie,
        "mtp_num_hidden_layers": text.get("mtp_num_hidden_layers"),
        "vocabulary_mapping_digest": files.get("tokenizer.json", {}).get("sha256") if tok.exists() else None,
        "text_only_loading": "vision tower and mtp.* tensors are ignored by the text-only IsoExec importer",
    }


# --- data -----------------------------------------------------------------------------------------


def build_train_json(prompts: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    rows = []
    ids = []
    for i, line in enumerate(prompts.read_text().splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        ids.append(rec.get("prompt_id", f"p{i}"))
        rows.append(
            {
                "prompt": rec["messages"],
                "env_class": "isoexec_synthetic_checksum",
                "reward_spec": {"method": "rule", "ground_truth": "0"},
                "extra_info": {"index": i, "prompt_id": rec.get("prompt_id", f"p{i}")},
            }
        )
    payload = json.dumps(rows)
    out.write_text(payload)
    return {"path": str(out), "n_prompts": len(rows), "prompt_ids": ids, "sha256": sha256_bytes(payload.encode())}


def overrides_for(
    args,
    model: pathlib.Path,
    data: pathlib.Path,
    root: pathlib.Path,
    iterations: int,
    n_prompts: int,
    topo=None,
    placement=None,
    data_cfg=None,
):
    engine_kwargs = {
        "max_model_len": args.max_model_len,
        "max_num_seqs": n_prompts * args.samples_per_prompt,
        "seed": args.seed,
        "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"},
    }
    topo = topo or {
        "trainer": {"TP": 1, "PP": 1, "CP": 1, "dense_DP": 1, "EP": 1},
        "inference": {"TP": 1, "PP": 1, "DP": 1, "EP": 1, "num_engines": 1},
    }
    placement = placement or {"policy_gpus": 1, "engine_gpus": 1, "asymmetric_colocation": False}
    data_cfg = data_cfg or {}
    tr, inf = topo["trainer"], topo["inference"]
    if inf.get("SP"):
        engine_kwargs["compilation_config"]["pass_config"] = {"enable_sp": True, "sp_min_token_num": 1}
    if "engine_max_num_seqs" in data_cfg:
        engine_kwargs["max_num_seqs"] = int(data_cfg["engine_max_num_seqs"])
    policy_gpus = int(placement.get("policy_gpus", 1))
    train_batch = int(data_cfg.get("train_batch_size", n_prompts))
    mini_batch = int(data_cfg.get("policy_mini_batch_size", train_batch))
    micro = int(data_cfg.get("micro_batch_per_gpu", 1))
    score_temperature = float(data_cfg.get("temperature", 1.0))
    if not math.isfinite(score_temperature) or score_temperature <= 0.0:
        raise ValueError("case temperature must be finite and positive")
    wandb_project = getattr(args, "wandb_project", None)
    positive_run = pathlib.Path(root).resolve() == pathlib.Path(getattr(args, "out", root)).resolve()
    wandb_enabled = bool(wandb_project) and positive_run
    return {
        "data.train_data": str(data),
        "trainer.enable_isoexec": "true",
        "trainer.rollout_logprob_comparison": "full",
        "trainer.policy.model.path": str(model),
        "trainer.strategy": "megatron",
        "trainer.placement.colocate_all": "true" if placement.get("colocate_all", True) else "false",
        "trainer.placement.asymmetric_colocation": "true" if placement.get("asymmetric_colocation") else "false",
        "trainer.placement.policy_num_gpus_per_node": policy_gpus,
        "trainer.placement.ref_num_gpus_per_node": policy_gpus,
        "trainer.policy.megatron_config.tensor_model_parallel_size": int(tr.get("TP", 1)),
        "trainer.policy.megatron_config.pipeline_model_parallel_size": int(tr.get("PP", 1)),
        "trainer.policy.megatron_config.context_parallel_size": int(tr.get("CP", 1)),
        "trainer.policy.megatron_config.expert_model_parallel_size": int(tr.get("EP", 1)),
        # IsoExec's own sequence-parallel layout is requested through transformer_config_kwargs; SkyRL's
        # provider-level "SP whenever TP > 1" does not apply (the provider model is not the executed one).
        **(
            {"trainer.policy.megatron_config.transformer_config_kwargs.sequence_parallel": "true"}
            if tr.get("SP")
            else {}
        ),
        # Megatron resolves an unset expert TP to the dense TP; IsoExec's mesh is expert TP 1 at EP>1
        # (EP = TP x dense DP), so pin it whenever the case asks for expert parallelism.
        **({"trainer.policy.megatron_config.expert_tensor_parallel_size": 1} if int(tr.get("EP", 1)) > 1 else {}),
        "trainer.remove_microbatch_padding": "true",
        "trainer.epochs": iterations,
        "trainer.eval_before_train": "false",
        "trainer.eval_interval": -1,
        "trainer.update_epochs_per_batch": 1,
        "trainer.train_batch_size": train_batch,
        "trainer.policy_mini_batch_size": mini_batch,
        "trainer.micro_forward_batch_size_per_gpu": micro,
        "trainer.micro_train_batch_size_per_gpu": micro,
        "trainer.ckpt_interval": -1,
        "trainer.hf_save_interval": 1,
        "trainer.max_prompt_length": args.max_prompt_length,
        "trainer.seed": args.seed,
        "trainer.algorithm.advantage_estimator": "grpo",
        "trainer.algorithm.use_kl_loss": "false",
        "trainer.algorithm.kl_loss_coef": 0,
        "trainer.algorithm.temperature": score_temperature,
        "trainer.enable_ray_gpu_monitor": "false",
        "trainer.logger": "wandb" if wandb_enabled else "console",
        **({"trainer.project_name": wandb_project} if wandb_enabled else {}),
        **(
            {"trainer.run_name": f"{args.case_id}-{args.attempt_id}"}
            if wandb_enabled else {}
        ),
        "trainer.resume_mode": "null",
        "trainer.log_path": str(root / "logs"),
        "trainer.ckpt_path": str(root / "checkpoints"),
        "trainer.export_path": str(root / "exports"),
        "generator.inference_engine.backend": "vllm",
        "generator.inference_engine.num_engines": int(inf.get("num_engines", 1)),
        "generator.inference_engine.tensor_parallel_size": int(inf.get("TP", 1)),
        "generator.inference_engine.pipeline_parallel_size": int(inf.get("PP", 1)),
        "generator.inference_engine.data_parallel_size": int(inf.get("DP", 1)),
        "generator.inference_engine.expert_parallel_size": int(inf.get("EP", 1)),
        "generator.inference_engine.run_engines_locally": "true",
        # Every replica must serve checked rows at EVERY weight version, or that replica's weights at that
        # version are unverified. SkyRL's default router policy is consistent_hash, which can hash a whole
        # step onto one replica (C6-a01: 8/0 in step 1); round robin spreads a step's requests evenly.
        **(
            {"generator.inference_engine.router_init_kwargs": json.dumps({"policy": "round_robin"})}
            if int(inf.get("num_engines", 1)) * int(inf.get("DP", 1)) > 1
            else {}
        ),
        "generator.inference_engine.weight_sync_backend": "nccl",
        "generator.inference_engine.gpu_memory_utilization": args.gpu_memory_utilization,
        "generator.inference_engine.max_num_batched_tokens": args.max_num_batched_tokens,
        "generator.inference_engine.engine_init_kwargs": json.dumps(engine_kwargs),
        **({"generator.inference_engine.enable_prefix_caching": "false"} if inf.get("SP") else {}),
        "generator.inference_engine.enforce_eager": "true",
        "generator.inference_engine.logprob_output": "full",
        "generator.batched": "true",
        "generator.n_samples_per_prompt": args.samples_per_prompt,
        "generator.sampling_params.max_generate_length": args.max_generate_length,
        "generator.sampling_params.temperature": score_temperature,
        "generator.sampling_params.logprobs": 1,
        "environment.env_class": "isoexec_synthetic_checksum",
    }


def launch(overrides: dict[str, Any], *, cwd: pathlib.Path, env: dict[str, str], log: pathlib.Path) -> int:
    cmd = [sys.executable, str(ENTRY)] + [f"{k}={v}" for k, v in overrides.items()]
    return run_logged(cmd, cwd=cwd, env=env, log=log)


# --- log parsing ----------------------------------------------------------------------------------


def parse_log(text: str) -> dict[str, Any]:
    import ast

    metrics = []
    for m in METRICS_RE.finditer(text):
        try:
            metrics.append(ast.literal_eval(m.group(1)))
        except Exception:  # noqa: BLE001
            pass
    online_prescore = []
    for match in PRESCORE_RE.finditer(text):
        try:
            online_prescore.append(json.loads(match.group(1)))
        except (TypeError, ValueError):
            online_prescore.append({"malformed": True})
    weights = []
    for line in text.splitlines():
        m = WEIGHTS_RE.search(line)
        if not m:
            continue
        end, version, sha, who, src = m.groups()
        entry = {"end": end, "version": version, "sha256": sha, "who": who or None, "source": src or None}
        dst, at = WEIGHTS_DST_RE.search(line), WEIGHTS_AT_RE.search(line)
        replica = ENGINE_ACTOR_RE.search(line)
        if dst:
            entry["dst_tp"] = [int(dst.group(1)), int(dst.group(2))]
            if dst.group(3) is not None:
                entry["dst_ep"] = [int(dst.group(3)), int(dst.group(4))]
        if at:
            entry["tp"] = [int(at.group(1)), int(at.group(2))]
            entry["pp"] = [int(at.group(3)), int(at.group(4))]
            if at.group(5) is not None:
                entry["ep"] = [int(at.group(5)), int(at.group(6))]
        layout = re.search(r" layout=(local|full)\b", line)
        if layout:
            entry["layout"] = layout.group(1)
        if replica and end == "applied":
            entry["replica"] = f"{replica.group(1)}:{replica.group(2) or 0}"
        weights.append(entry)
    census = [
        {"pid": int(p), "calls": int(c), "served": int(s), "declined": int(d), "tokens": int(t)}
        for p, c, s, d, t in CENSUS_RE.findall(text)
    ]
    refusal = REFUSAL_RE.search(text)
    dp_lines = [(int(r), int(m)) for r, m in re.findall(r"dp_rank=(\d+) microbatches_this_step=(\d+)", text)]
    # Per-replica attribution: every vLLM server actor logs its own HTTP lines and every engine
    # worker its own rowinv census; steps are delimited by the driver's generate timers.
    step = 0
    generate_by_server: dict[str, dict[int, int]] = {}
    census_by_worker: dict[str, dict[int, int]] = {}
    applied_by_version: dict[str, set] = {}
    ep_census_by_worker: dict[str, dict[int, dict]] = {}
    engine_ep_census_by_worker: dict[str, dict[int, dict]] = {}
    engine_ep_owners: dict[str, dict] = {}
    stages_by_worker: dict[str, dict] = {}
    engine_stages: dict[str, dict[str, dict]] = {}  # server actor pid -> worker pid -> stage
    engine_stage_forwards: dict[str, dict] = {}  # worker pid -> first forward seen
    sp_notes: list[dict] = []
    engine_sp_notes: list[dict] = []
    cp_notes: list[dict] = []
    for line in text.splitlines():
        if "[ISOEXEC-ENGINE-SP] " in line:
            # Preserve malformed records as invalid evidence; never silently drop a failed observation.
            try:
                payload = re.sub(r"\x1b\[[0-9;]*m", "", line.split("[ISOEXEC-ENGINE-SP] ", 1)[1])
                engine_sp_notes.append(json.loads(payload))
            except (ValueError, TypeError):
                engine_sp_notes.append({"malformed": True})
        if "Started: 'generate'" in line or "[ISOEXEC-VALIDATION] START terminal_compare" in line:
            step += 1
        m = re.search(r"\(VLLMServerActor pid=(\d+)\).*\"POST /skyrl/v1/generate HTTP/1.1\" 200", line)
        if m:
            generate_by_server.setdefault(m.group(1), {}).setdefault(step, 0)
            generate_by_server[m.group(1)][step] += 1
        m = CENSUS_RE.search(line)
        if m and "VLLMServerActor" in line:  # engine workers only; trainer ranks print the same census
            census_by_worker.setdefault(m.group(1), {})[step] = int(m.group(3))
        m = re.search(r"\[ISOEXEC-WEIGHTS\] applied version=(\S+) sha256=[0-9a-f]+ pid=(\d+)", line)
        if m:
            applied_by_version.setdefault(m.group(1), set()).add(m.group(2))
        m = SP_RE.search(line)
        if m:
            sp_notes.append(
                {
                    "pid": m.group(1),
                    "tp_rank": int(m.group(2)),
                    "tp": int(m.group(3)),
                    "packed_tokens": int(m.group(4)),
                    "stream_tokens": int(m.group(5)),
                    "chunk": [int(m.group(6)), int(m.group(7))],
                }
            )
        m = CP_RE.search(line)
        if m:
            cp_notes.append(
                {
                    "pid": m.group(1),
                    "cp_rank": int(m.group(2)),
                    "cp": int(m.group(3)),
                    "sequences": int(m.group(4)),
                    "global_tokens": int(m.group(5)),
                    "local_tokens": int(m.group(6)),
                }
            )
        m = STAGE_RE.search(line)
        if m:
            stages_by_worker[m.group(1)] = {
                "offset": int(m.group(2)),
                "count": int(m.group(3)),
                "pre_process": m.group(4) == "True",
                "post_process": m.group(5) == "True",
                "pp_rank": int(m.group(6)) if m.group(6) is not None else 0,
            }
        m = ENGINE_STAGE_RE.search(line)
        if m:
            engine_stages.setdefault(m.group(1), {})[m.group(2)] = {
                "pp_rank": int(m.group(3)),
                "pp": int(m.group(4)),
                "tp_rank": int(m.group(5)),
                "tp": int(m.group(6)),
                "rows": [int(m.group(7)), int(m.group(8))],
                "of": int(m.group(9)),
                "pre": m.group(10) == "True",
                "post": m.group(11) == "True",
            }
        m = ENGINE_STAGE_FORWARD_RE.search(line)
        if m:
            engine_stage_forwards.setdefault(
                m.group(2), {"pp_rank": int(m.group(3)), "tokens": int(m.group(6)), "input": m.group(7)}
            )
        m = ENGINE_EP_OWNER_RE.search(line)
        if m:
            engine_ep_owners[m.group(2)] = {
                "replica": m.group(1),
                "ep_rank": int(m.group(3)),
                "ep": int(m.group(4)),
                "dp_rank": int(m.group(5)),
                "tp_rank": int(m.group(7)),
                "experts": [int(m.group(9)), int(m.group(10))],
                "of": int(m.group(11)),
            }
        m = EP_CENSUS_RE.search(line)
        if m:
            # Cumulative per process; the last line inside a step is that step's total. An ENGINE worker
            # (its line carries the server actor's prefix) is kept apart from the trainer's owners.
            sink = engine_ep_census_by_worker if "(VLLMServerActor" in line else ep_census_by_worker
            sink.setdefault(m.group(1), {})[step] = {
                "ep_rank": int(m.group(2)),
                "ep": int(m.group(3)),
                "calls": int(m.group(4)),
                "routes_sent": [int(v) for v in m.group(5).split(",") if v.strip()],
                "routes_received": [int(v) for v in m.group(6).split(",") if v.strip()],
                # the EP group (its first global rank); one group when the log predates the field
                "group": m.group(7) or "g0",
            }
    return {
        "training_done": "Training done!" in text,
        "dp_rank_microbatches": dp_lines,
        "generate_by_server": generate_by_server,
        "census_by_worker": census_by_worker,
        "applied_pids_by_version": {k: sorted(v) for k, v in applied_by_version.items()},
        "ep_census_by_worker": ep_census_by_worker,
        "engine_ep_census_by_worker": engine_ep_census_by_worker,
        "engine_ep_owners": engine_ep_owners,
        "stages_by_worker": stages_by_worker,
        "engine_stages": engine_stages,
        "engine_stage_forwards": engine_stage_forwards,
        "sp_notes": sp_notes,
        "engine_sp_notes": engine_sp_notes,
        "cp_notes": cp_notes,
        "metrics": metrics,
        "verified_rows_per_step": [int(v) for v in VERIFIED_RE.findall(text)],
        "online_prescore": online_prescore,
        "weights": weights,
        "rowinv_census": census,
        "generate_200": len(re.findall(r'"POST /skyrl/v1/generate HTTP/1.1" 200', text)),
        "sleep_200": len(re.findall(r'"POST /sleep\?level=\d HTTP/1.1" 200', text)),
        "wake_weights_200": len(re.findall(r'"POST /wake_up\?tags=weights HTTP/1.1" 200', text)),
        "wake_kv_200": len(re.findall(r'"POST /wake_up\?tags=kv_cache HTTP/1.1" 200', text)),
        "refusal": (
            {
                "row": int(refusal.group(1)),
                "token": int(refusal.group(2)),
                "trainer_u32": int(refusal.group(3), 16),
                "engine_u32": int(refusal.group(4), 16),
                "mismatch_count": int(refusal.group(5)),
            }
            if refusal
            else None
        ),
        "cuda_invalid_argument": ("CUDA Error: invalid argument" in text)
        or ("cuMemMap" in text and "invalid argument" in text),
        "optimizer_started": "Started: 'train_critic_and_policy'" in text,
    }


def engine_sequence_parallel_coverage(observations, applied, tp: int, layers: int) -> dict[str, bool]:
    """Judge actual norm execution and token ownership at every acknowledged weight version."""
    expected_norms = {(layer, site) for layer in range(layers) for site in ("attn.pre_norm", "mlp.pre_norm")}
    groups = {}
    valid = bool(observations) and bool(applied) and tp > 1 and layers > 0
    required = {"weight_version", "pid", "phase", "tp", "tp_rank", "actual_tokens", "padded_tokens",
                "stream_tokens", "chunk", "norms", "reconstructed_tokens"}
    for note in observations:
        if not isinstance(note, dict) or not required <= note.keys():
            valid = False
            continue
        version = note["weight_version"]
        if version not in applied:
            continue  # an unacknowledged profiling version cannot establish any required coverage
        try:
            rank, chunk, total, actual = (note[key] for key in ("tp_rank", "stream_tokens", "padded_tokens", "actual_tokens"))
            shape_ok = (
                all(type(value) is int for value in (rank, chunk, total, actual, note["tp"]))
                and note["tp"] == tp and 0 <= rank < tp and chunk > 0 and chunk * tp == total
                and 0 < actual <= total and note["chunk"] == [rank * chunk, (rank + 1) * chunk]
                and note["reconstructed_tokens"] == total
            )
            norms_ok = len(note["norms"]) == len(expected_norms) and {
                (item["layer"], item["site"]) for item in note["norms"]
            } == expected_norms and all(item["tokens"] == chunk for item in note["norms"])
            key = (version, note["phase"])
            ranks = groups.setdefault(key, {})
            if rank in ranks or note["phase"] not in ("prefill", "decode"):
                valid = False
            ranks[rank] = note
            valid = valid and shape_ok and norms_ok
        except (KeyError, TypeError, ValueError):
            valid = False
    covered = bool(applied)
    single = padded = padding_only_rank = False
    for version, pids in applied.items():
        for phase in ("prefill", "decode"):
            ranks = groups.get((version, phase), {})
            covered = covered and set(ranks) == set(range(tp)) and {
                str(note["pid"]) for note in ranks.values()
            } == set(map(str, pids))
            if ranks:
                covered = covered and len({(n["actual_tokens"], n["padded_tokens"]) for n in ranks.values()}) == 1
                single = single or any(n["actual_tokens"] == 1 for n in ranks.values())
                padded = padded or any(n["actual_tokens"] < n["padded_tokens"] for n in ranks.values())
                padding_only_rank = padding_only_rank or any(n["chunk"][0] >= n["actual_tokens"] for n in ranks.values())
    return {
        "engine_sp_every_version_phase_worker": bool(covered),
        "engine_sp_norms_are_rank_local": bool(valid),
        "engine_sp_single_token_executed": single,
        "engine_sp_padded_stream_executed": padded,
        "engine_sp_padding_only_rank_executed": padding_only_rank,
    }


def online_prescore_predicates(receipts, comparison_passes: int, vocab_size: int, shape: list[int]) -> dict[str, bool]:
    """Judge the live gate's compact receipts, never merely its PASS banner."""
    try:
        versions = [receipt.get("trainer_weight_version") for receipt in receipts]
        version_runs = [version.rsplit(":", 1)[0] for version in versions]
        plan_ids = [receipt.get("plan_id") for receipt in receipts]
        valid = (
            len(receipts) == comparison_passes
            and [receipt.get("global_step") for receipt in receipts] == list(range(1, comparison_passes + 1))
            and len(set(plan_ids)) == comparison_passes
            and all(isinstance(plan_id, str) and plan_id for plan_id in plan_ids)
            and len(set(version_runs)) == 1
            and all(
                receipt.get("status") == "PASS"
                and type(receipt.get("rows")) is int
                and receipt["rows"] > 0
                and receipt.get("vocab_size") == vocab_size
                and receipt.get("compared_elements") == receipt.get("rows") * vocab_size
                and receipt.get("shape_dp_pp_cp_tp") == shape
                and type(receipt.get("forward_calls")) is int
                and receipt["forward_calls"] > 0
                and receipt.get("participant_completions") == math.prod(shape) * receipt["forward_calls"]
                and isinstance(receipt.get("trainer_weight_version"), str)
                and int(receipt["trainer_weight_version"].rsplit(":", 1)[-1])
                == receipt.get("weight_version") == receipt.get("global_step")
                for receipt in receipts
            )
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        valid = False
    return {"online_prescore_every_compared_version": bool(valid)}


def context_parallel_case_refusal(trainer: dict, data_cfg: dict, negative_control: bool) -> str | None:
    """Why this harness cannot judge a context-parallel case's negative control, or ``None``.

    The owner derivation reproduces ONE sample's zigzag cut. With dense DP > 1 the sample-to-replica
    map would also have to be reproduced, and with more than one sample per microbatch the ranks
    expected clean would have to be reconciled per sample of the refused microbatch (a CP rank may
    own rows of one sample and none of the other). Neither is implemented, so neither is run."""
    if int(trainer.get("CP", 1)) <= 1 or not negative_control:
        return None
    if int(trainer.get("dense_DP", 1)) != 1:
        return "context-parallel case with dense_DP > 1: the negative-control owner is derived for dense_DP=1 only"
    if int(data_cfg.get("micro_batch_per_gpu", 1)) != 1:
        return (
            "context-parallel case with micro_batch_per_gpu != 1: the ranks expected clean are derived from the "
            "injected sample alone, which is the whole refused microbatch only at micro_batch_per_gpu=1"
        )
    return None


def context_parallel_ownership(
    data_jsonl: pathlib.Path, injection: dict | None, trainer: dict, vocab_size: int
) -> dict[str, Any]:
    """Who compares the injected sample under context parallelism: ``owner`` is the GLOBAL trainer rank
    that must refuse the bit-flip, ``ranks_with_rows`` every rank that compares at least one row of it.

    A row belongs to the CP rank that holds its PREDICTOR token (the token before the target). SkyRL
    pads a sequence of ``real_length`` tokens to a multiple of ``tp * cp * 2``, cuts it into ``2*cp``
    chunks and gives rank ``r`` chunks ``r`` and ``2cp-1-r``, so a CP rank may hold NO selected row of a
    sample and then records no comparison at all. Every TP rank of an owning CP rank compares the row
    (its vocabulary slice); the flipped index picks the one that refuses. mcore orders ranks tp-fastest,
    then cp, then pp, and only the last pipeline stage scores rows. Dense DP = 1 only: beyond that the
    sample-to-replica map would also have to be reproduced."""
    tp, cp, pp = int(trainer.get("TP", 1)), int(trainer.get("CP", 1)), int(trainer.get("PP", 1))
    if int(trainer.get("dense_DP", 1)) != 1:
        raise ValueError("the context-parallel negative-control owner is derived for dense_DP=1 only")
    unknown = {"owner": -1, "ranks_with_rows": []}
    if not injection or not data_jsonl.exists():
        return unknown
    records = [json.loads(line) for line in data_jsonl.read_text().splitlines() if line.strip()]
    step, sample, col = injection["global_step"], injection["sample_index"], injection["response_token_index"]
    record = next((r for r in records if r["global_step"] == step and r["sample_index"] == sample), None)
    rows = (record or {}).get("expected_rows", [])
    row = next((x for x in rows if x["response_token_index"] == col), None)
    if record is None or row is None:
        return unknown
    align = tp * cp * 2
    padded = -(-int(record["real_length"]) // align) * align
    chunk_len = padded // (2 * cp)

    def cp_rank_of(prefix_length: int) -> int:
        chunk = (int(prefix_length) - 1) // chunk_len
        return chunk if chunk < cp else 2 * cp - 1 - chunk

    base = (pp - 1) * tp * cp
    tp_rank = int(injection["vocab_index"]) // (vocab_size // tp)
    return {
        "owner": base + tp_rank + tp * cp_rank_of(row["prefix_length"]),
        "ranks_with_rows": sorted({base + t + tp * cp_rank_of(x["prefix_length"]) for x in rows for t in range(tp)}),
    }


def context_parallel_owner(data_jsonl: pathlib.Path, injection: dict | None, trainer: dict, vocab_size: int) -> int:
    """The GLOBAL trainer rank that must refuse a bit-flip under context parallelism."""
    return int(context_parallel_ownership(data_jsonl, injection, trainer, vocab_size)["owner"])


def trainer_stage_predicates(
    stages_by_worker: dict[str, dict[str, Any]], trainer_pp: int, workers_per_stage: int, decoder_rows: int
) -> dict[str, Any]:
    """Judge the trainer's pipeline stages from one ``trainer host built`` line per WORKER.

    A stage is held by every tensor/data/context-parallel worker of that pipeline rank, so a stage
    appears ``workers_per_stage`` times (dense DP x TP x CP), each time with the same rows. The
    workers of one stage must agree, every stage must be fully staffed, and the distinct stages must
    be nonempty, tile the WHOLE decoder (``decoder_rows``, the checkpoint's layer count: contiguous
    stages that stop short are a truncated model) in pipeline order, and own exactly one end each.
    """
    by_rank: dict[int, list[dict[str, Any]]] = {}
    for st in stages_by_worker.values():
        by_rank.setdefault(int(st["pp_rank"]), []).append(st)
    shape = lambda st: (st["offset"], st["count"], st["pre_process"], st["post_process"])  # noqa: E731
    agree = bool(by_rank) and all(len({shape(st) for st in group}) == 1 for group in by_rank.values())
    stages = [by_rank[rank][0] for rank in sorted(by_rank)]
    tiles = bool(stages)
    pos = 0
    for st in stages:
        tiles = tiles and st["count"] > 0 and st["offset"] == pos
        pos = st["offset"] + st["count"]
    return {
        "predicates": {
            "pp_stage_count_matches": sorted(by_rank) == list(range(trainer_pp))
            and all(len(group) == workers_per_stage for group in by_rank.values()),
            "pp_stage_workers_agree": agree,
            "pp_stages_tile_decoder": agree and tiles and pos == int(decoder_rows),
            "pp_one_first_one_last_stage": (
                agree
                and bool(stages)
                and sum(st["pre_process"] for st in stages) == 1
                and sum(st["post_process"] for st in stages) == 1
                and stages[0]["pre_process"]
                and stages[-1]["post_process"]
            ),
        },
        "workers_per_stage": {str(rank): len(group) for rank, group in sorted(by_rank.items())},
        "rows_covered": pos,
    }


def expert_route_predicates(
    ep_census: dict[str, dict[int, dict[str, Any]]],
    trainer_ep: int,
    iterations: int,
    expert_dp: int = 1,
    pipeline_stages: int = 1,
) -> dict[str, Any]:
    """Judge expert-parallel routing from each worker's CUMULATIVE ``[ISOEXEC-MOE-EP] CENSUS`` lines.

    ``routes_received[r]`` of a worker is what THAT OWNER received from requester ``r`` and
    ``routes_sent[r]`` what it sent to owner ``r``. Per step (the delta of the cumulative vectors): every
    owner must have received routes -- its OWN total, indexed by its ``ep_rank``, never an elementwise
    sum over workers, which is indexed by requester and stays positive when one owner starves -- every
    rank must have sent some, and some routes must have crossed a rank boundary.

    With expert data parallelism there are ``expert_dp`` EP GROUPS and the same ``ep_rank`` exists once
    in each; coverage is judged per ``(group, owner)`` so an owner starved in one group cannot hide
    behind its twin. Every pipeline stage holds its own experts and therefore its own EP groups, so
    exactly ``expert_dp x pipeline_stages`` groups must have spoken."""
    groups = sorted({c.get("group", "g0") for by_step in ep_census.values() for c in by_step.values()})
    owners_by_group = {
        g: sorted({c["ep_rank"] for by_step in ep_census.values() for c in by_step.values() if c.get("group", "g0") == g})
        for g in groups
    }
    by_owner: dict[int, dict[str, list[int]]] = {}
    from_others: dict[int, dict[str, list[int]]] = {}
    every_rank_sent = True
    for by_step in ep_census.values():
        prev = None
        for st in sorted(by_step):
            cur = by_step[st]
            delta = lambda key: (  # noqa: E731
                list(cur[key]) if prev is None else [a - b for a, b in zip(cur[key], prev[key])]
            )
            recv, sent, owner, group = delta("routes_received"), delta("routes_sent"), int(cur["ep_rank"]), cur.get("group", "g0")
            if 0 <= owner < trainer_ep and len(recv) == trainer_ep:
                by_owner.setdefault(st, {}).setdefault(group, [0] * trainer_ep)[owner] += sum(recv)
                from_others.setdefault(st, {}).setdefault(group, [0] * trainer_ep)[owner] += sum(recv) - recv[owner]
            every_rank_sent = every_rank_sent and sum(sent) > 0
            prev = cur
    steps = sorted(by_owner)
    enough = len(steps) >= iterations
    return {
        "predicates": {
            "expert_owner_count_matches_ep": len(groups) == int(expert_dp) * int(pipeline_stages)
            and all(owners == list(range(trainer_ep)) for owners in owners_by_group.values()),
            "every_expert_owner_receives_routes_each_step": enough
            and all(
                sorted(by_owner[st]) == groups and all(all(v > 0 for v in row) for row in by_owner[st].values())
                for st in steps
            )
            and every_rank_sent,
            "expert_routes_cross_ranks_each_step": enough
            and all(all(sum(row) > 0 for row in from_others[st].values()) for st in steps),
        },
        "groups": groups,
        "received_by_owner_per_step": {str(st): v for st, v in by_owner.items()},
        "received_from_others_per_step": {str(st): v for st, v in from_others.items()},
    }


def engine_expert_parallel_predicates(
    owners: dict[str, dict[str, Any]], census: dict[str, dict[int, dict[str, Any]]], engine_ep: int
) -> dict[str, Any]:
    """Judge the ENGINE's own expert parallelism from its ``[ISOEXEC-ENGINE-EP] OWNER`` lines and its
    cumulative EP census.

    Owners: exactly ``engine_ep`` workers, EP ranks ``0..ep-1`` once each, whose expert ranges are
    disjoint and tile the model's experts in rank order. Routes are judged over the WHOLE run, not per
    step: vLLM keeps idle DP ranks stepping with dummy batches, so a step's census mixes request and
    dummy traffic, and an owner that receives nothing in one step is valid. Over the run every owner
    must have received routes and some of them from another rank -- otherwise nothing was dispatched."""
    ranked = sorted(owners.values(), key=lambda o: o["ep_rank"])
    tiles = bool(ranked)
    pos = 0
    for o in ranked:
        tiles = tiles and o["experts"][0] == pos and o["experts"][1] > pos
        pos = o["experts"][1]
    tiles = tiles and bool(ranked) and pos == ranked[0]["of"]
    last = {pid: by_step[max(by_step)] for pid, by_step in census.items() if by_step}
    received = {c["ep_rank"]: sum(c["routes_received"]) for c in last.values()}
    crossed = {
        c["ep_rank"]: sum(c["routes_received"]) - c["routes_received"][c["ep_rank"]]
        for c in last.values()
        if len(c["routes_received"]) > c["ep_rank"]
    }
    return {
        "predicates": {
            "engine_ep_owner_count_matches": len(ranked) == int(engine_ep)
            and [o["ep_rank"] for o in ranked] == list(range(int(engine_ep)))
            and all(o["ep"] == int(engine_ep) for o in ranked),
            "engine_ep_owners_tile_the_experts": tiles,
            "engine_ep_every_owner_received_routes": sorted(received) == list(range(int(engine_ep)))
            and all(v > 0 for v in received.values()),
            "engine_ep_routes_crossed_ranks": bool(crossed) and all(v > 0 for v in crossed.values()),
        },
        "received_by_owner": {str(k): v for k, v in sorted(received.items())},
        "received_from_other_ranks": {str(k): v for k, v in sorted(crossed.items())},
    }


def wait_for_quiescent_evidence(
    rows_dir: pathlib.Path, *, quiet_s: float = 5.0, timeout_s: float = 90.0, poll_s: float = 1.0, sleep=None, clock=None
) -> dict[str, Any]:
    """Wait until the evidence directory stops changing (every file's size and mtime stable for
    ``quiet_s``), at most ``timeout_s``. Says what it saw; never raises -- the judgement that follows
    reads whatever is there, and an incomplete record fails it on its own."""
    import time

    sleep = sleep or time.sleep
    clock = clock or time.monotonic

    def snapshot():
        if not rows_dir.exists():
            return ()
        return tuple(sorted((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in rows_dir.rglob("*") if f.is_file()))

    start = clock()
    last, last_change = snapshot(), start
    while True:
        now = clock()
        if now - last_change >= quiet_s:
            return {"quiescent": True, "waited_s": round(now - start, 2), "files": len(last)}
        if now - start >= timeout_s:
            return {"quiescent": False, "waited_s": round(now - start, 2), "files": len(last)}
        sleep(poll_s)
        current = snapshot()
        if current != last:
            last, last_change = current, clock()


def weight_sync_pairs(weights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per weight version: the digests the senders emitted and what every receiver acknowledged.

    A sharded or staged destination makes both sides plural. Under the CUDA-IPC ``local`` layout every
    trainer rank emits the stream for ITS engine TP rank, so one version has one ``sent`` digest per
    engine TP rank; a receiver's applied digest covers only the bytes it installed (its shards, its
    pipeline stage), while its ``source_sha256`` is the received stream's digest -- the number the
    receiver itself compared with the sender's before acknowledging. So agreement is: every
    acknowledgement's source digest is one of the version's sent digests AND every sent digest was
    acknowledged by some receiver (two engine TP ranks that both acknowledge rank 0's stream agree with
    a sender and still leave rank 1's stream undelivered). Logs written before the receiver printed
    ``source_sha256`` fall back to the applied digest, which is the same number whenever the
    destination is unsharded or the layout is ``local``."""
    by_version: dict[str, dict[str, Any]] = {}
    for w in weights:
        entry = by_version.setdefault(
            w["version"], {"version": w["version"], "sent": [], "acks": [], "sent_for": {},
                           "sent_for_destination": {}, "full_streams": []}
        )
        if w["end"] == "sent":
            entry["sent"].append(w["sha256"])
            if w.get("dst_tp"):
                entry["sent_for"].setdefault("/".join(map(str, w["dst_tp"])), set()).add(w["sha256"])
            if w.get("dst_tp") and w.get("dst_ep"):
                key = ",".join("/".join(map(str, w[axis])) for axis in ("dst_tp", "dst_ep"))
                entry["sent_for_destination"].setdefault(key, set()).add(w["sha256"])
            if w.get("layout") == "full" and w.get("dst_tp", [0, 1]) == w.get("dst_ep", [0, 1]) == [0, 1]:
                entry["full_streams"].append(w["sha256"])
        else:
            ack = {"pid": w.get("who"), "applied": w["sha256"], "source": w.get("source") or w["sha256"]}
            ack.update({k: w[k] for k in ("tp", "pp", "ep", "replica", "layout") if w.get(k) is not None})
            entry["acks"].append(ack)
    pairs = []
    for version in sorted(by_version):
        e = by_version[version]
        sent = set(e["sent"])
        e["sent"] = sorted(sent)
        e["unacknowledged"] = sorted(sent - {a["source"] for a in e["acks"]})
        # Identity (newer logs): a stream cut for destination TP rank r of n must be acknowledged by a
        # worker that IS TP rank r of n. A stream cut for an unsharded destination (``0/1``, the
        # ``full`` layout) is the same bytes for every worker, so membership is the whole judgement.
        sent_for = {k: sorted(v) for k, v in e["sent_for"].items()}
        e["sent_for"] = sent_for
        destinations = {k: sorted(v) for k, v in e["sent_for_destination"].items()}
        e["sent_for_destination"] = destinations
        e["full_streams"] = sorted(set(e["full_streams"]))
        misdelivered = []
        for a in e["acks"]:
            if destinations:
                # Full streams carry unsharded bytes for every receiver; a local TP=1 stream still
                # selects one EP owner and must never take the historical 0/1 shortcut below.
                if a.get("layout") == "full" and a["source"] in e["full_streams"]:
                    continue
                key = ",".join("/".join(map(str, a[axis])) for axis in ("tp", "ep")) if a.get("tp") and a.get("ep") else None
                if a["source"] not in destinations.get(key, []):
                    misdelivered.append(a["pid"])
                continue
            if not sent_for or a.get("tp") is None or set(sent_for) == {"0/1"}:
                continue
            if a["source"] not in sent_for.get("/".join(map(str, a["tp"])), []):
                misdelivered.append(a["pid"])
        e["misdelivered"] = sorted(misdelivered, key=str)
        e["agree"] = (
            bool(sent)
            and bool(e["acks"])
            and all(a["source"] in sent for a in e["acks"])
            and not e["unacknowledged"]
            and not misdelivered
        )
        pairs.append(e)
    return pairs


def weight_ack_coverage(
    pairs: list[dict[str, Any]], engine_dp: int, engine_pp: int, engine_tp: int, engine_ep: int = 1
) -> bool | None:
    """Every version acknowledged by exactly the workers ``replica x pp x tp`` names, once each.

    ``None`` when the log predates the identity fields (the count predicate is then the only judge)."""
    if not pairs or any(a.get("tp") is None or a.get("pp") is None or a.get("replica") is None
                        for p in pairs for a in p["acks"]):
        return False if engine_ep > 1 else None
    for p in pairs:
        seen = sorted((a["replica"], a["pp"][0], a["tp"][0]) for a in p["acks"])
        replicas = sorted({r for r, _, _ in seen})
        want = sorted((r, s, t) for r in replicas for s in range(engine_pp) for t in range(engine_tp))
        sizes_ok = all(a["tp"][1] == engine_tp and a["pp"][1] == engine_pp for a in p["acks"])
        if len(replicas) != engine_dp or seen != want or not sizes_ok:
            return False
        if engine_ep > 1 or any(a.get("ep") is not None for a in p["acks"]):
            if any(a.get("ep") is None or a["ep"][1] != engine_ep or not 0 <= a["ep"][0] < engine_ep
                   for a in p["acks"]):
                return False
            if engine_ep > 1:
                # Each server owns one DP rank's TP workers. Count EP owners across all deployments,
                # and require every server's EP ranks to describe the same DP rank.
                if engine_ep % engine_tp or (engine_dp * engine_tp) % engine_ep:
                    return False
                counts = {rank: sum(a["ep"][0] == rank for a in p["acks"]) for rank in range(engine_ep)}
                if set(counts.values()) != {engine_dp * engine_tp * engine_pp // engine_ep}:
                    return False
                for replica in replicas:
                    workers = [a for a in p["acks"] if a["replica"] == replica]
                    if (any(a["ep"][0] % engine_tp != a["tp"][0] for a in workers)
                            or len({a["ep"][0] // engine_tp for a in workers}) != 1):
                        return False
    return True


# --- evidence reconciliation ----------------------------------------------------------------------


def load_evidence(rows_dir: pathlib.Path) -> dict[str, Any]:
    import numpy as np

    events = []
    ranks = []
    files = {}
    for rank_dir in sorted(rows_dir.glob("rank*")):
        ranks.append(rank_dir.name)
        ev_path = rank_dir / "events.jsonl"
        if ev_path.exists():
            for line in ev_path.read_text().splitlines():
                if line.strip():
                    ev = json.loads(line)
                    ev["rank_dir"] = rank_dir.name
                    events.append(ev)
        for npz in sorted(rank_dir.glob("rows-*.npz")):
            files[f"{rank_dir.name}/{npz.name}"] = {"sha256": sha256_file(npz), "bytes": npz.stat().st_size}
    return {"ranks": ranks, "events": events, "files": files, "np": np}


def reconcile(driver_jsonl: pathlib.Path, rows_dir: pathlib.Path, vocab_size: int) -> dict[str, Any]:
    """Recompute bit equality and coverage from the saved artifacts (no trust in log lines)."""
    import numpy as np

    expected: dict[int, set[tuple]] = {}
    expected_meta: dict[tuple, dict[str, Any]] = {}
    scopes = set()
    for line in driver_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        scopes.add(rec["sample_index_scope"])
        for row in rec["expected_rows"]:
            key = (
                rec["global_step"],
                rec["sample_index"],
                row["response_token_index"],
                row["token_id"],
                row["prefix_digest"],
            )
            if key in expected_meta:
                raise RuntimeError(f"duplicate expected key {key}")
            expected.setdefault(rec["global_step"], set()).add(key)
            expected_meta[key] = row
    verified: dict[int, set[tuple]] = {}
    slices: dict[tuple, set[tuple]] = {}
    duplicates = 0
    mismatched_rows = 0
    nonfinite_rows = 0
    sampled_disagree = 0
    width_violations = 0
    rows_checked = 0
    per_rank: dict[str, int] = {}
    samples_by_rank: dict[str, set] = {}
    for rank_dir in sorted(rows_dir.glob("rank*")):
        ev_path = rank_dir / "events.jsonl"
        if not ev_path.exists():
            continue
        for line in ev_path.read_text().splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev["event"] != "compare":
                continue
            data = np.load(rank_dir / ev["file"])
            t = data["trainer"]
            e = data["engine"]
            v_start = int(data["vocab_start"]) if "vocab_start" in data.files else 0
            v_end = int(data["vocab_end"]) if "vocab_end" in data.files else vocab_size
            owner = data["sampled_owner"] if "sampled_owner" in data.files else np.ones(t.shape[0], dtype=bool)
            if t.shape != e.shape or t.shape[1] != v_end - v_start or not (0 <= v_start < v_end <= vocab_size):
                width_violations += 1
            step = ev["context"].get("global_step")
            for i in range(t.shape[0]):
                rows_checked += 1
                per_rank[rank_dir.name] = per_rank.get(rank_dir.name, 0) + 1
                samples_by_rank.setdefault(rank_dir.name, set()).add((step, int(data["sample_index"][i])))
                if not (np.isfinite(t[i]).all() and np.isfinite(e[i]).all()):
                    nonfinite_rows += 1
                if not np.array_equal(t[i].view(np.int32), e[i].view(np.int32)):
                    mismatched_rows += 1
                if data["sampled_logprob_bits"][i] != data["engine_sampled_bits"][i]:
                    sampled_disagree += 1
                if owner[i] and data["trainer_sampled_bits"][i] != data["engine_sampled_bits"][i]:
                    sampled_disagree += 1
                key = (
                    step,
                    int(data["sample_index"][i]),
                    int(data["response_token_index"][i]),
                    int(data["token_id"][i]),
                    str(data["prefix_digest"][i]),
                )
                bucket = verified.setdefault(step, set())
                bucket.add(key)
                slice_set = slices.setdefault(key, set())
                if (v_start, v_end) in slice_set:
                    duplicates += 1
                slice_set.add((v_start, v_end))

    # A key is covered only when its verified vocabulary slices tile [0, V) exactly.
    def _tiles(key) -> bool:
        parts = sorted(slices.get(key, ()))
        pos = 0
        for a, b in parts:
            if a != pos:
                return False
            pos = b
        return pos == vocab_size and bool(parts)

    uncovered = [k for k in slices if not _tiles(k)]
    steps = sorted(set(expected) | set(verified))
    per_step = {}
    all_equal = not uncovered
    for step in steps:
        exp = expected.get(step, set())
        got = verified.get(step, set())
        missing = sorted(exp - got)
        unknown = sorted(got - exp)
        all_equal = all_equal and not missing and not unknown and len(exp) > 0
        per_step[str(step)] = {
            "expected": len(exp),
            "verified": len(got),
            "missing": len(missing),
            "unknown": len(unknown),
            "missing_examples": [list(k) for k in missing[:3]],
            "unknown_examples": [list(k) for k in unknown[:3]],
        }
    return {
        "sample_index_scope": sorted(scopes),
        "steps": per_step,
        "rows_checked": rows_checked,
        "rows_by_rank": per_rank,
        "samples_by_rank": {r: sorted(f"{st}:{si}" for st, si in v) for r, v in samples_by_rank.items()},
        "ranks_with_rows": len(samples_by_rank),
        "rank_samples_disjoint": all(
            samples_by_rank[a].isdisjoint(samples_by_rank[b])
            for i, a in enumerate(sorted(samples_by_rank))
            for b in sorted(samples_by_rank)[i + 1 :]
        ),
        "mismatched_rows": mismatched_rows,
        "nonfinite_rows": nonfinite_rows,
        "sampled_disagreements": sampled_disagree,
        "duplicate_keys": duplicates,
        "width_violations": width_violations,
        "keys_without_full_vocab_coverage": len(uncovered),
        "vocab_slices_seen": sorted({sl for v in slices.values() for sl in v}),
        "coverage_exact": all_equal,
        "bit_exact": mismatched_rows == 0 and rows_checked > 0,
    }


# --- changed weights ------------------------------------------------------------------------------


def tensor_digests(dir_or_file: pathlib.Path) -> dict[str, dict[str, Any]]:
    import torch
    from safetensors.torch import load_file

    files = [dir_or_file] if dir_or_file.is_file() else sorted(dir_or_file.glob("*.safetensors"))
    out: dict[str, dict[str, Any]] = {}
    for f in files:
        for name, tensor in load_file(str(f)).items():
            cpu = tensor.detach().contiguous().cpu()
            out[name] = {
                "sha256": sha256_bytes(
                    cpu.view(torch.uint8).numpy().tobytes() if cpu.dtype != torch.uint8 else cpu.numpy().tobytes()
                ),
                "dtype": str(cpu.dtype),
                "shape": list(cpu.shape),
                "finite": bool(torch.isfinite(cpu.float()).all()),
            }
    return out


def changed_weights(model_dir: pathlib.Path, exports: pathlib.Path, keep: bool) -> dict[str, Any]:
    w0 = tensor_digests(model_dir)
    versions = {
        "W0": {"source": str(model_dir), "tensors": len(w0), "nonfinite": sum(not v["finite"] for v in w0.values())}
    }
    prev = w0
    transitions = []
    step_dirs = sorted(exports.glob("global_step_*/policy"), key=lambda p: int(p.parent.name.split("_")[-1]))
    for step_dir in step_dirs:
        step = int(step_dir.parent.name.split("_")[-1])
        cur = tensor_digests(step_dir)
        common = sorted(set(prev) & set(cur))
        changed = [n for n in common if prev[n]["sha256"] != cur[n]["sha256"]]
        versions[f"W{step}"] = {
            "source": str(step_dir),
            "tensors": len(cur),
            "nonfinite": sum(not v["finite"] for v in cur.values()),
            "export_only_names": sorted(set(cur) - set(prev))[:10],
            "missing_from_export": sorted(set(prev) - set(cur))[:10],
        }
        transitions.append(
            {
                "from": f"W{step - 1}",
                "to": f"W{step}",
                "common_tensors": len(common),
                "changed_tensors": len(changed),
                "changed_examples": changed[:8],
                "lm_head_or_embed_changed": any(("lm_head" in n or "embed_tokens" in n) for n in changed),
            }
        )
        prev = cur
    digests = {k: {n: v["sha256"] for n, v in tensors.items()} for k, tensors in [("W0", w0)]}
    deleted = None
    if not keep and exports.exists():
        size = sum(p.stat().st_size for p in exports.rglob("*") if p.is_file())
        shutil.rmtree(exports)
        deleted = {
            "path": str(exports),
            "bytes": size,
            "reason": "exported weights hashed above; deleted to respect Ocean quota",
        }
    return {"versions": versions, "transitions": transitions, "w0_digests": digests["W0"], "exports_deleted": deleted}


# --- main -----------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--campaign-id", required=True)
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--ray-address", required=True)
    ap.add_argument("--checkpoint-repo")
    ap.add_argument("--checkpoint-revision")
    ap.add_argument("--checkpoint", type=pathlib.Path, help="local checkpoint directory (skips the download)")
    ap.add_argument("--prompts", type=pathlib.Path, required=True)
    ap.add_argument(
        "--source-root",
        type=pathlib.Path,
        required=True,
        help="directory holding the job-local SkyRL and IsoExec clones",
    )
    ap.add_argument("--expect-skyrl-sha")
    ap.add_argument("--expect-isoexec-sha")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--single-update", action="store_true", help="One optimizer update, full compares at W0 and W1")
    ap.add_argument("--samples-per-prompt", type=int, default=2)
    ap.add_argument("--max-generate-length", type=int, default=8)
    ap.add_argument("--max-prompt-length", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--negative-control", dest="negative_control", action="store_true", default=True)
    ap.add_argument("--no-negative-control", dest="negative_control", action="store_false")
    ap.add_argument("--keep-exports", action="store_true")
    ap.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT"))
    ap.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    ap.add_argument(
        "--case-json", type=pathlib.Path, help="campaign case definition (topology, placement, data, negative control)"
    )
    args = ap.parse_args()
    if args.wandb_project:
        if not args.wandb_entity or not os.environ.get("WANDB_API_KEY"):
            raise ValueError("W&B qualification requires WANDB_ENTITY and an available WANDB_API_KEY")
        if os.environ.get("WANDB_MODE", "online") != "online":
            raise ValueError("W&B qualification requires WANDB_MODE=online")
        os.environ["WANDB_ENTITY"] = args.wandb_entity
        os.environ["WANDB_PROJECT"] = args.wandb_project
    case = json.loads(args.case_json.read_text()) if args.case_json else None
    topo = (case or {}).get("requested_topology") or {
        "trainer": {"TP": 1, "PP": 1, "CP": 1, "dense_DP": 1, "EP": 1, "ETP": 1, "SP": False},
        "inference": {"TP": 1, "PP": 1, "DP": 1, "EP": 1, "PCP": 1, "DCP": 1, "num_engines": 1},
    }
    # A case may resolve the requested row to an explicitly reviewed alternative (PLAN §7 note on
    # inference DP); the overrides and replica predicates follow the resolved topology, the receipt
    # records both.
    resolved = (case or {}).get("resolved_topology") or topo
    placement = (case or {}).get("placement") or {
        "colocate_all": True,
        "asymmetric_colocation": False,
        "policy_gpus": 1,
        "engine_gpus": 1,
    }
    data_cfg = (case or {}).get("data") or {}
    args.single_update = args.single_update or data_cfg.get("validation_mode") == "single_update"
    if args.single_update and args.iterations != 1:
        raise ValueError("single-update validation requires --iterations=1; it performs two comparison passes")
    comparison_passes = args.iterations + int(args.single_update)
    ncfg = (case or {}).get("negative_control") or {"kind": "bitflip", "sample_index": 0, "expected_owner_rank": 0}
    dense_dp = int(resolved["trainer"]["dense_DP"])
    trainer_tp = int(resolved["trainer"].get("TP", 1))
    trainer_cp = int(resolved["trainer"].get("CP", 1))
    # Last-stage trainer ranks that produce rows: every TP rank of every CP rank of every DP replica.
    # A CP rank scores the rows whose predictor token it holds, so a CP case must generate long enough
    # responses for BOTH ranks to own rows (the case files say so); a rank without rows fails the count.
    trainer_ranks = dense_dp * trainer_tp * trainer_cp
    unjudgeable = context_parallel_case_refusal(resolved["trainer"], data_cfg, args.negative_control)
    if unjudgeable:
        # Before a GPU is touched: a run whose negative control cannot be attributed is a wasted run.
        raise ValueError(unjudgeable)

    if not args.out.resolve().is_relative_to(pathlib.Path("/mnt/local_store").resolve()):
        raise ValueError("Output must be under /mnt/local_store")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    os.environ["RAY_ADDRESS"] = args.ray_address
    os.environ.setdefault("SKYRL_RAY_PG_TIMEOUT_IN_S", "600")
    write_json(
        root / "command.json",
        {
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "started": started,
            "env": {
                k: v
                for k, v in os.environ.items()
                if k.startswith(("ISOEXEC", "SKYRL", "SLURM", "HPC_", "CUDA", "RAY", "PYTHONPATH", "UV_"))
            },
        },
    )

    # 1. identity
    src = source_manifest(args.source_root, {"SkyRL": args.expect_skyrl_sha, "IsoExec": args.expect_isoexec_sha})
    write_json(root / "source-manifest.json", src)
    env = environment_manifest()
    write_json(root / "environment.json", env)

    # 2. checkpoint
    if args.checkpoint:
        model = args.checkpoint.resolve()
    else:
        if not (args.checkpoint_repo and args.checkpoint_revision):
            raise SystemExit("--checkpoint or --checkpoint-repo/--checkpoint-revision is required")
        generator = ((case or {}).get("model") or {}).get("generator")
        if generator:
            model, fixture = build_generated_fixture(
                generator, args.checkpoint_repo, args.checkpoint_revision, root / "model-fixture"
            )
        else:
            fixture = None
            model = fetch_checkpoint(args.checkpoint_repo, args.checkpoint_revision)
    manifest = model_manifest(model, args.checkpoint_repo, args.checkpoint_revision)
    if not args.checkpoint and fixture:
        manifest["generated_fixture"] = fixture
    write_json(root / "model-manifest.json", manifest)
    vocab_size = int(manifest["vocab_size"])

    # 3. data
    data_info = build_train_json(args.prompts, root / "train.json")
    data_info["prompts_sha256"] = sha256_file(args.prompts)
    shutil.copy2(args.prompts, root / "prompts.jsonl")
    write_json(root / "data-manifest.json", data_info)
    n_prompts = data_info["n_prompts"]

    base_env = dict(os.environ)
    # This harness IS a qualification run: shapes listed in isoexec/checks/topology.QUALIFYING are
    # admitted for it and only for it (every use prints one [ISOEXEC-TOPOLOGY] QUALIFYING line, which
    # the receipt keeps). SkyRL forwards ISOEXEC* variables to every Ray actor, trainer and engine.
    base_env["ISOEXEC_TOPOLOGY_QUALIFYING"] = "1"
    base_env.pop("ISOEXEC_VALIDATION_DUMP_DIR", None)
    base_env.pop("ISOEXEC_VALIDATION_INJECT_BITFLIP", None)
    base_env.pop("ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR", None)
    base_env.pop("ISOEXEC_VALIDATION_SINGLE_UPDATE", None)
    cwd = args.source_root / "SkyRL"
    predicates: dict[str, bool] = {}
    notes: dict[str, Any] = {}

    # 4. negative control: one flipped bit in a non-sampled engine entry must refuse before the optimizer
    negative = None
    if args.negative_control:
        nroot = root / "negative-controls" / "bitflip"
        nroot.mkdir(parents=True, exist_ok=True)
        nenv = dict(base_env)
        nenv["ISOEXEC_VALIDATION_DUMP_DIR"] = str(nroot / "driver")
        nenv["ISOEXEC_VALIDATION_INJECT_BITFLIP"] = (
            f"{int(ncfg.get('sample_index', 0))}:auto:{ncfg.get('vocab_index', 'auto')}"
        )
        nenv["ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR"] = str(nroot / "rows")
        noverrides = overrides_for(args, model, root / "train.json", nroot, 1, n_prompts, resolved, placement, data_cfg)
        write_json(nroot / "argv.json", noverrides)
        ncode = launch(noverrides, cwd=cwd, env=nenv, log=nroot / "run.log")
        ntext = (nroot / "run.log").read_text(errors="replace")
        nparsed = parse_log(ntext)
        injection = (
            json.loads((nroot / "driver" / "injection.json").read_text())
            if (nroot / "driver" / "injection.json").exists()
            else None
        )
        optimizer_calls = (nroot / "driver" / "optimizer-calls.jsonl").exists()
        exports_present = any((nroot / "exports").glob("global_step_*"))
        refusal = nparsed["refusal"]
        matches = bool(
            injection
            and refusal
            and refusal["token"] == injection["vocab_index"]
            and refusal["mismatch_count"] == 1
            and refusal["trainer_u32"] == injection["before_u32"]
            and refusal["engine_u32"] == injection["after_u32"]
        )
        # The driver exits on the owner's refusal while the other ranks may still be writing the rows
        # they compared (a rank's npz is megabytes; C6-a01's CP ranks held 18 and 6 rows and the two
        # slower ones were judged absent). Judge the evidence once it has stopped changing.
        settled = wait_for_quiescent_evidence(nroot / "rows")
        rows_events = load_evidence(nroot / "rows")["events"] if (nroot / "rows").exists() else []
        recorded_first_mismatch = any(
            ev.get("event") == "compare" and ev.get("first_mismatch") and ev["first_mismatch"]["mismatch_count"] == 1
            for ev in rows_events
        )
        refusing_ranks = sorted({ev["rank"] for ev in rows_events if ev.get("event") == "refusal"})
        clean_ranks = sorted(
            {ev["rank"] for ev in rows_events if ev.get("event") == "compare" and not ev.get("first_mismatch")}
        )
        expected_owner = ncfg.get("expected_owner_rank", 0)
        expected_clean = None
        if trainer_cp > 1:
            # Under context parallelism the owner is the CP rank that holds the injected row's PREDICTOR
            # token, which depends on the generated lengths: computed from the driver's own records. A
            # CP rank that holds none of the sample's selected rows compares nothing and records
            # nothing, so the ranks expected clean are the ones that own rows, not all the others.
            ownership = context_parallel_ownership(
                nroot / "driver" / "data.jsonl", injection, resolved["trainer"], vocab_size
            )
            expected_owner = ownership["owner"]
            expected_clean = sorted(set(ownership["ranks_with_rows"]) - {int(expected_owner)})
        expected_owner = int(expected_owner)
        owner_ok = refusing_ranks == [expected_owner]
        if expected_clean is not None:
            others_ok = clean_ranks == expected_clean
        else:
            others_ok = trainer_ranks == 1 or (
                len(clean_ranks) == trainer_ranks - 1 and expected_owner not in clean_ranks
            )
        negative = {
            "exit_code": ncode,
            "injection": injection,
            "refusal": refusal,
            "refusal_matches_injection": matches,
            "optimizer_entered": optimizer_calls or nparsed["optimizer_started"],
            "exports_present": exports_present,
            "trainer_rank_recorded_first_mismatch": recorded_first_mismatch,
            "refusing_ranks": refusing_ranks,
            "expected_owner_rank": expected_owner,
            "other_ranks_compared_clean": clean_ranks,
            "other_ranks_expected_clean": expected_clean,
            "evidence_settled": settled,
            "training_done": nparsed["training_done"],
            "passed": bool(
                ncode != 0
                and matches
                and not optimizer_calls
                and not nparsed["optimizer_started"]
                and not exports_present
                and recorded_first_mismatch
                and not nparsed["training_done"]
                and owner_ok
                and others_ok
            ),
        }
        write_json(nroot / "result.json", negative)
        predicates["negative_control_refused_before_optimizer"] = negative["passed"]
        print(f"[case] negative control: {json.dumps(negative, sort_keys=True)}", flush=True)
        time.sleep(20)  # let the refused job's actors release the GPU before the positive run

    # 5. positive run
    penv = dict(base_env)
    penv["ISOEXEC_VALIDATION_DUMP_DIR"] = str(root / "driver")
    penv["ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR"] = str(root / "rows")
    if args.single_update:
        penv["ISOEXEC_VALIDATION_SINGLE_UPDATE"] = "1"
    poverrides = overrides_for(
        args, model, root / "train.json", root, args.iterations, n_prompts, resolved, placement, data_cfg
    )
    write_json(root / "argv.json", poverrides)
    code = launch(poverrides, cwd=cwd, env=penv, log=root / "run.log")
    text = (root / "run.log").read_text(errors="replace")
    parsed = parse_log(text)
    write_json(root / "log-summary.json", {k: v for k, v in parsed.items()})
    predicates["positive_exit_zero"] = code == 0
    predicates["training_done"] = parsed["training_done"]
    predicates["optimizer_updates_complete"] = len(parsed["metrics"]) == args.iterations and all(
        ("grad_norm" in m and m["grad_norm"] > 0 and m["grad_norm"] == m["grad_norm"]) for m in parsed["metrics"]
    )
    lifecycle_events = []
    if args.single_update:
        from single_update import lifecycle_predicates

        lifecycle_path = root / "driver" / "single-update-lifecycle.jsonl"
        if lifecycle_path.exists():
            lifecycle_events = [json.loads(line) for line in lifecycle_path.read_text().splitlines() if line.strip()]
        predicates.update(lifecycle_predicates(lifecycle_events))
        parsed["verified_rows_per_step"] = [
            e["verified_rows"] for e in lifecycle_events if e.get("event") == "comparison_complete"
        ]
    calls_path = root / "driver" / "optimizer-calls.jsonl"
    optimizer_calls = (
        [json.loads(line) for line in calls_path.read_text().splitlines() if line.strip()]
        if calls_path.exists()
        else []
    )
    predicates["optimizer_calls_match_iterations"] = len(optimizer_calls) == args.iterations
    predicates["no_cuda_invalid_argument"] = not parsed["cuda_invalid_argument"]
    predicates["rowinv_never_declined"] = bool(parsed["rowinv_census"]) and all(
        c["declined"] == 0 for c in parsed["rowinv_census"]
    )
    expected_trainer_shape = [dense_dp, int(resolved["trainer"].get("PP", 1)), trainer_cp, trainer_tp]
    online = parsed["online_prescore"]
    predicates.update(online_prescore_predicates(online, comparison_passes, vocab_size, expected_trainer_shape))
    notes["online_prescore"] = online
    pairs = weight_sync_pairs(parsed["weights"])
    predicates["weight_sync_receiver_acks"] = len(pairs) >= args.iterations + 1 and all(p["agree"] for p in pairs)
    if args.single_update:
        predicates["exactly_two_weight_versions"] = len(pairs) == 2
    predicates["generate_calls_returned_200"] = parsed["generate_200"] >= comparison_passes
    notes["weight_sync"] = pairs
    notes["sleep_wake"] = {k: parsed[k] for k in ("sleep_200", "wake_weights_200", "wake_kv_200")}

    # 6. artifacts: exact rows and coverage
    recon = None
    if (root / "driver" / "data.jsonl").exists() and (root / "rows").exists():
        recon = reconcile(root / "driver" / "data.jsonl", root / "rows", vocab_size)
        recon["files"] = load_evidence(root / "rows")["files"]
        write_json(root / "reconciliation.json", recon)
    predicates["rows_bit_exact"] = bool(recon and recon["bit_exact"])
    predicates["coverage_exact_per_step"] = bool(
        recon and recon["coverage_exact"] and len(recon["steps"]) == comparison_passes
    )
    predicates["rows_finite"] = bool(recon and recon["nonfinite_rows"] == 0)
    predicates["sampled_entry_agrees"] = bool(recon and recon["sampled_disagreements"] == 0)
    predicates["no_duplicate_keys"] = bool(recon and recon["duplicate_keys"] == 0)
    predicates["vocabulary_width_matches_config"] = bool(recon and recon["width_violations"] == 0)
    predicates["global_sample_identity"] = bool(recon and recon["sample_index_scope"] == ["global"])
    predicates["driver_metric_matches_artifacts"] = bool(
        recon
        and parsed["verified_rows_per_step"]
        == [recon["steps"][str(s)]["verified"] for s in sorted(int(k) for k in recon["steps"])]
    )
    evidence_events = load_evidence(root / "rows")["events"] if (root / "rows").exists() else []
    worker_files = sorted({ev.get("isoexec_file") for ev in evidence_events if ev.get("isoexec_file")})
    predicates["workers_used_job_local_isoexec"] = bool(worker_files) and all(
        f.startswith(str(args.source_root.resolve())) for f in worker_files
    )
    notes["worker_isoexec_files"] = worker_files
    trained_ranks = sorted({r for r, m in parsed["dp_rank_microbatches"] if m > 0})
    predicates["trainer_rank_count_matches_dp"] = bool(recon and recon["ranks_with_rows"] == trainer_ranks)
    # Across DP replicas samples are disjoint; across TP ranks the same samples appear with
    # different vocabulary slices, and the slice tiling check (coverage_exact_per_step) covers that.
    # ... and across CP ranks the same samples appear with different TOKEN rows (disjoint keys).
    predicates["rank_sample_ownership_disjoint"] = bool(
        recon and (trainer_tp > 1 or trainer_cp > 1 or recon["rank_samples_disjoint"])
    )
    predicates["tp_slices_tile_vocabulary"] = bool(
        recon and recon["keys_without_full_vocab_coverage"] == 0 and len(recon["vocab_slices_seen"]) == trainer_tp
    )
    predicates["all_dp_ranks_trained"] = (dense_dp == 1) or (trained_ranks == list(range(dense_dp)))
    notes["dp_rank_microbatches"] = parsed["dp_rank_microbatches"]
    # Engine workers only: trainer ranks print the same census line (attributed by the VLLMServerActor prefix).
    notes["engine_worker_pids"] = sorted(int(pid) for pid in parsed["census_by_worker"])
    engine_dp = int(resolved["inference"].get("DP", 1)) * int(resolved["inference"].get("num_engines", 1))
    # Every TP rank of every replica runs the V1 sampler on the all-gathered full row (vLLM's
    # LogitsProcessor; IsoExec refuses a gather-to-rank-0 platform at install), so each rank is a
    # rowinv worker with its own census and applies every weight version itself.
    engine_tp = int(resolved["inference"].get("TP", 1))
    # Pipeline stages multiply the WORKERS (each applies every weight version) but not the ROW SERVERS:
    # the sampler runs where the logits exist, on the TP ranks of the last stage only.
    engine_pp = int(resolved["inference"].get("PP", 1))
    engine_row_workers = engine_dp * engine_tp
    engine_workers = engine_row_workers * engine_pp
    notes["engine_tp"] = engine_tp
    notes["engine_pp"] = engine_pp
    notes["expected_engine_workers"] = engine_workers
    notes["expected_engine_row_workers"] = engine_row_workers
    servers = parsed["generate_by_server"]
    steps_seen = sorted({st for counts in servers.values() for st in counts})
    predicates["engine_replica_count_matches_dp"] = len(servers) == engine_dp
    predicates["every_replica_served_every_step"] = (
        bool(servers)
        and len(steps_seen) >= comparison_passes
        and all(counts.get(st, 0) > 0 for counts in servers.values() for st in steps_seen)
    )
    workers_served = {
        pid: [c for st, c in sorted(counts.items())] for pid, counts in parsed["census_by_worker"].items()
    }
    predicates["every_replica_worker_served_rows"] = len(workers_served) == engine_row_workers and all(
        v and v[-1] > 0 for v in workers_served.values()
    )
    predicates["every_replica_applied_every_version"] = bool(parsed["applied_pids_by_version"]) and all(
        len(pids) == engine_workers for pids in parsed["applied_pids_by_version"].values()
    )
    coverage = weight_ack_coverage(pairs, engine_dp, engine_pp, engine_tp, engine_ep=resolved["inference"].get("EP", 1))
    if coverage is not None:
        predicates["weight_acks_cover_every_engine_worker_once"] = coverage
    notes["generate_by_server"] = servers
    notes["census_by_worker"] = parsed["census_by_worker"]
    notes["applied_pids_by_version"] = parsed["applied_pids_by_version"]
    if resolved["inference"].get("SP"):
        predicates.update(engine_sequence_parallel_coverage(
            parsed["engine_sp_notes"], parsed["applied_pids_by_version"], engine_tp,
            int(manifest["num_hidden_layers"]),
        ))
        notes["engine_sp_notes"] = parsed["engine_sp_notes"]
    if resolved["trainer"].get("SP"):
        # Sequence parallelism: every TP rank reports its residual-stream chunk on its first forwards.
        # Each chunk must be the equal rank-ordered slice of the packed stream, and every TP rank of
        # the group must have spoken (a config boolean alone is not evidence).
        notes_sp = parsed["sp_notes"]
        ranks_seen = sorted({n["tp_rank"] for n in notes_sp})
        predicates["sp_every_tp_rank_reported"] = bool(notes_sp) and ranks_seen == list(range(trainer_tp))
        predicates["sp_chunks_are_equal_rank_ordered_slices"] = bool(notes_sp) and all(
            n["tp"] == trainer_tp
            and n["stream_tokens"] * n["tp"] == n["packed_tokens"]
            and n["chunk"] == [n["tp_rank"] * n["stream_tokens"], (n["tp_rank"] + 1) * n["stream_tokens"]]
            for n in notes_sp
        )
        notes["sp_notes"] = notes_sp[:12]
    if trainer_cp > 1:
        # Context parallelism: every CP rank reports the token slice it holds on its first forwards; the
        # slices of one microbatch must be equal halves of the same global stream.
        notes_cp = parsed["cp_notes"]
        ranks_seen = sorted({n["cp_rank"] for n in notes_cp})
        predicates["cp_every_rank_reported"] = bool(notes_cp) and ranks_seen == list(range(trainer_cp))
        predicates["cp_local_streams_are_equal_shares"] = bool(notes_cp) and all(
            n["cp"] == trainer_cp and n["local_tokens"] * n["cp"] == n["global_tokens"] for n in notes_cp
        )
        notes["cp_notes"] = notes_cp[:12]
    trainer_pp = int(resolved["trainer"].get("PP", 1))
    if trainer_pp > 1:
        # Pipeline parallelism: every stage reports its decoder rows; the stages must be nonempty,
        # disjoint and tile the decoder in pipeline order, with exactly one first and one last
        # stage. Only last-stage ranks produce rows (trainer_ranks = dense DP x TP already excludes
        # PP), so the row predicates above stay as they are.
        judged = trainer_stage_predicates(
            parsed["stages_by_worker"], trainer_pp, trainer_ranks, int(manifest["num_hidden_layers"])
        )
        predicates.update(judged["predicates"])
        notes["pp_stages"] = parsed["stages_by_worker"]
        notes["pp_workers_per_stage"] = judged["workers_per_stage"]
        notes["pp_decoder_rows_covered"] = judged["rows_covered"]
    if engine_pp > 1:
        # Engine pipeline stages: every worker of every replica states the rows it holds. Per replica the
        # stages must tile the decoder once per TP rank, exactly one stage owns each end, the rows are
        # served by last-stage workers only, and every later stage really ran on a received stream.
        replicas = parsed["engine_stages"]
        tiles, ends, counts = bool(replicas), bool(replicas), bool(replicas)
        for stages in replicas.values():
            counts = counts and len(stages) == engine_tp * engine_pp
            for tp_rank in range(engine_tp):
                chain = sorted((st for st in stages.values() if st["tp_rank"] == tp_rank), key=lambda st: st["pp_rank"])
                pos = 0
                for st in chain:
                    tiles = tiles and st["rows"][0] == pos and st["rows"][1] > pos
                    pos = st["rows"][1]
                # ... and the decoder the stages tile is the CHECKPOINT's, not only the stage's own claim
                tiles = tiles and bool(chain) and pos == chain[0]["of"] == int(manifest["num_hidden_layers"])
                ends = ends and [st["pp_rank"] for st in chain] == list(range(engine_pp))
                ends = ends and [st["pre"] for st in chain] == [i == 0 for i in range(engine_pp)]
                ends = ends and [st["post"] for st in chain] == [i == engine_pp - 1 for i in range(engine_pp)]
        last_stage_pids = {pid for stages in replicas.values() for pid, st in stages.items() if st["post"]}
        forwards = parsed["engine_stage_forwards"]
        later = {pid for stages in replicas.values() for pid, st in stages.items() if not st["pre"]}
        predicates["engine_replica_count_matches_stage_reports"] = len(replicas) == engine_dp
        predicates["engine_pp_every_worker_reported_a_stage"] = counts
        predicates["engine_pp_stages_tile_decoder"] = tiles
        predicates["engine_pp_one_first_one_last_stage"] = ends
        predicates["engine_pp_rows_served_by_last_stage_only"] = bool(workers_served) and set(workers_served) == last_stage_pids
        predicates["engine_pp_later_stages_ran_on_the_previous_stream"] = bool(later) and all(
            forwards.get(pid, {}).get("input") == "previous_stage" for pid in later
        )
        notes["engine_pp_stages"] = replicas
        notes["engine_pp_first_forwards"] = forwards
    engine_ep = int(resolved["inference"].get("EP", 1))
    if engine_ep > 1:
        judged = engine_expert_parallel_predicates(
            parsed["engine_ep_owners"], parsed["engine_ep_census_by_worker"], engine_ep
        )
        predicates.update(judged["predicates"])
        notes["engine_ep_owners"] = parsed["engine_ep_owners"]
        notes["engine_ep_routes_received_by_owner"] = judged["received_by_owner"]
        notes["engine_ep_routes_received_from_other_ranks"] = judged["received_from_other_ranks"]
    trainer_ep = int(resolved["trainer"].get("EP", 1))
    if trainer_ep > 1:
        # Expert parallelism: every trainer rank prints a cumulative routing census per EP dispatch.
        # Per step (delta of the cumulative vectors) every expert owner must have received routes
        # and every rank must have sent some, i.e. routed tokens really cross the owner boundary.
        ep_census = parsed["ep_census_by_worker"]
        # replicas per expert shard: EP groups tile TP x dense DP (expert TP 1), so there are TP x DP / EP of them
        expert_dp = max(1, trainer_tp * dense_dp // trainer_ep)
        judged = expert_route_predicates(ep_census, trainer_ep, comparison_passes, expert_dp, trainer_pp)
        notes["expert_dp"] = expert_dp
        notes["ep_groups_expected"] = expert_dp * trainer_pp
        notes["ep_groups"] = judged["groups"]
        predicates.update(judged["predicates"])
        notes["ep_census_by_worker"] = ep_census
        notes["ep_routes_received_by_owner_per_step"] = judged["received_by_owner_per_step"]
        notes["ep_routes_received_from_other_ranks_per_step"] = judged["received_from_others_per_step"]

    # 7. changed weights
    weights = None
    try:
        weights = changed_weights(model, root / "exports", args.keep_exports)
        write_json(root / "changed-weights.json", weights)
        predicates["weights_changed_each_update"] = len(weights["transitions"]) == args.iterations and all(
            t["changed_tensors"] > 0 for t in weights["transitions"]
        )
        predicates["exported_weights_finite"] = all(v["nonfinite"] == 0 for v in weights["versions"].values())
    except Exception as exc:  # noqa: BLE001
        notes["changed_weights_error"] = repr(exc)
        predicates["weights_changed_each_update"] = False
        predicates["exported_weights_finite"] = False

    # 8. receipt
    for log_name in ("run.log",):
        (root / "logs").mkdir(exist_ok=True)
        shutil.copy2(root / log_name, root / "logs" / log_name)
    status = "PASS_LOCAL" if all(predicates.values()) else "FAIL"
    receipt = {
        "schema_version": 1,
        "campaign_id": args.campaign_id,
        "case_id": args.case_id,
        "attempt_id": args.attempt_id,
        "status": status,
        "failed_predicates": sorted(k for k, v in predicates.items() if not v),
        "predicates": predicates,
        "identity": {
            "model": {
                k: manifest[k]
                for k in ("repo", "revision", "vocab_size", "tie_word_embeddings", "vocabulary_mapping_digest")
            },
            "source": {k: v for k, v in src.items() if k in ("SkyRL", "IsoExec")},
            "driver_imports": src["driver_imports"],
        },
        "execution": {
            "slurm": env["slurm"],
            "hostname": env["hostname"],
            "gpus": env["gpus"],
            "requested_topology": topo,
            "resolved_topology": resolved,
            "placement": placement,
            "observed": {
                "trainer_ranks_with_evidence": (recon or {}).get("ranks_with_rows"),
                "rows_by_rank": (recon or {}).get("rows_by_rank"),
                "samples_by_rank": (recon or {}).get("samples_by_rank"),
                "dp_rank_microbatches": parsed["dp_rank_microbatches"],
                "engine_worker_pids": notes["engine_worker_pids"],
                "generate_by_server": notes["generate_by_server"],
                "census_by_worker": notes["census_by_worker"],
                "applied_pids_by_version": notes["applied_pids_by_version"],
            },
            "config_hash": sha256_bytes(json.dumps(poverrides, sort_keys=True).encode()),
            "data_hash": data_info["sha256"],
            "environment_hash": sha256_bytes(json.dumps(env["packages"], sort_keys=True).encode()),
            "iterations": args.iterations,
            "validation_mode": "single_update" if args.single_update else "legacy",
            "comparison_passes": comparison_passes,
            "wall_seconds": time.time() - started,
        },
        "comparison": {
            "full_distribution": True,
            "vocab_size": vocab_size,
            "vocabulary_mapping_digest": manifest["vocabulary_mapping_digest"],
            "reconciliation": recon,
            "verified_rows_per_step_metric": parsed["verified_rows_per_step"],
            "rowinv_census": parsed["rowinv_census"],
        },
        "lifecycle": {
            "native_call_events": lifecycle_events,
            "metrics_per_step": parsed["metrics"],
            "optimizer_calls": optimizer_calls,
            "weight_sync": pairs,
            "sleep_wake": notes["sleep_wake"],
            "changed_weights": (weights or {}).get("transitions"),
            "exports_deleted": (weights or {}).get("exports_deleted"),
        },
        "failure_controls": {"bitflip": negative},
        "integrity": {"worker_isoexec_files": worker_files, "notes": notes},
    }
    write_json(root / "gate.json", receipt)
    write_artifact_hashes(root)
    print(f"[case] status={status} failed={receipt['failed_predicates']}", flush=True)
    print(json.dumps({k: receipt[k] for k in ("status", "failed_predicates", "predicates")}, indent=2), flush=True)
    return 0 if status == "PASS_LOCAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
