#!/usr/bin/env python3
"""Run native SkyRL 35B DAPO using a recorded W&B baseline configuration.

Source the SkyRL-enabled bootstrap env and W&B authentication first. All generated
state goes under --out in /mnt/local_store. --prepare-only validates the migrated
configuration without starting Ray workers. Historical config keys removed by the
framework are recorded explicitly in config-migration.json.
"""

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict) and item:
            result.update(flatten(item, name))
        else:
            result[name] = item
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines", type=Path, required=True)
    p.add_argument("--baseline-id", default="dpkax8ti")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skyrl", type=Path, default=Path("/home/ray/default/SkyRL"))
    p.add_argument("--steps", type=int, help="Optional short-run limit; otherwise retain the baseline horizon")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if (a.steps is not None and a.steps < 1) or not a.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        p.error("positive steps and output under /mnt/local_store required")
    if (a.out / "exit.json").exists() or (a.out / "run.log").exists():
        p.error("Choose a fresh --out; existing run configuration and logs will not be overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(a.skyrl), str(a.skyrl / "skyrl-gym")]
    from examples.train.algorithms.dapo.main_dapo import DAPOConfig
    from skyrl.train.config.config import overrides_dict_to_dotlist
    from skyrl.train.utils import validate_cfg

    from isoexec.integrations.skyrl.config import resolve

    baseline = next(r for r in json.loads(a.baselines.read_text()) if r["id"] == a.baseline_id)
    defaults = dataclasses.asdict(DAPOConfig())
    removed = {}

    def migrate(old, current, prefix=""):
        result = copy.deepcopy(current)
        for key, value in old.items():
            name = f"{prefix}.{key}" if prefix else key
            if key not in current:
                removed[name] = value
            elif isinstance(value, dict) and isinstance(current[key], dict) and current[key]:
                result[key] = migrate(value, current[key], name)
            else:
                result[key] = copy.deepcopy(value)
        return result

    merged = migrate(baseline["config"], defaults)
    original = flatten(merged)
    settings = {
        "data.train_data": [str(a.data_dir / "dapo-math-17k-cleaned.parquet")],
        "data.val_data": [str(a.data_dir / "aime-2024-cleaned.parquet")],
        "trainer.enable_isoexec": True,
        "trainer.policy.model.path": str(a.checkpoint),
        "trainer.ref.model.path": str(a.checkpoint),
        "trainer.resume_mode": None,
        "trainer.project_name": "qwen3.5-35b-dapo",
        "trainer.run_name": a.out.name,
        "trainer.logger": "wandb",
        "trainer.log_path": str(a.out / "logs"),
        "trainer.ckpt_path": str(a.out / "checkpoints"),
        "trainer.export_path": str(a.out / "exports"),
        "generator.inference_engine.distributed_executor_backend": "mp",
        "generator.inference_engine.engine_init_kwargs": {
            "gdn_prefill_backend": "triton",
            "max_model_len": 10240,
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        },
    }
    if a.steps is not None:
        settings["trainer.max_training_steps"] = a.steps
    # Preserve recorded baseline behavior, including dynamic_sampling.type=null.
    # Changes are deployment/schema migration, not changes to DAPO's objective.
    flat_defaults = flatten(defaults)
    differences = {k: v for k, v in original.items() if flat_defaults.get(k) != v}
    for key in settings:
        differences = {k: v for k, v in differences.items() if not k.startswith(key + ".")}
    differences.update(settings)
    args = overrides_dict_to_dotlist(differences)
    cfg = DAPOConfig.from_cli_overrides(args)
    validate_cfg(cfg)
    resolve(cfg)
    from isoexec.integrations.skyrl.megatron import validate_model_options

    validate_model_options(cfg.trainer.policy.megatron_config)
    effective = dataclasses.asdict(cfg)
    changed = {k: {"baseline": original.get(k), "current": v} for k, v in settings.items() if original.get(k) != v}
    (a.out / "config-migration.json").write_text(
        json.dumps(
            {
                "baseline_url": baseline["url"], "removed_schema_fields": removed, "explicit_changes": changed,
                "feature_resolution": getattr(cfg.trainer, "_isoexec_feature_resolution", {}),
            }, indent=2
        )
    )
    (a.out / "config.json").write_text(json.dumps(effective, indent=2, default=str))
    command = [sys.executable, "-m", "examples.train.algorithms.dapo.main_dapo", *args]
    (a.out / "argv.json").write_text(json.dumps(command, indent=2))
    data_receipt = {}
    for f in [*cfg.data.train_data, *cfg.data.val_data]:
        path = Path(f)
        data_receipt[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (a.out / "data-receipt.json").write_text(json.dumps(data_receipt, indent=2))
    sources = {}
    for name, repo in (("isoexec", Path(__file__).resolve().parents[2]), ("skyrl", a.skyrl.resolve())):
        paths = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=repo, text=True
        ).splitlines()
        sources[name] = {
            "path": str(repo),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "files": {
                p: hashlib.sha256((repo / p).read_bytes()).hexdigest()
                for p in paths
                if Path(p).suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".toml") and (repo / p).is_file()
            },
        }
    (a.out / "source-receipt.json").write_text(json.dumps(sources, indent=2))
    print(f"Validated production configuration: {a.out}", flush=True)
    if a.prepare_only:
        return
    if (a.out / "exit.json").exists() or (a.out / "run.log").exists():
        raise RuntimeError("Choose a fresh --out for each attempt; existing logs will not be overwritten")
    env = dict(os.environ)
    env.update(
        PYTHONPATH=":".join(
            [
                str(a.skyrl),
                str(a.skyrl / "skyrl-gym"),
                str(Path(__file__).resolve().parents[2]),
                env.get("PYTHONPATH", ""),
            ]
        ),
        SKYRL_PYTHONPATH_EXPORT="1",
        SKYRL_LD_LIBRARY_PATH_EXPORT="1",
        RAY_ADDRESS="auto",
        WANDB_DIR=str(a.out),
        SKYRL_LOG_FILE=str(a.out / "infra.log"),
        OMP_NUM_THREADS="24",
        SKYRL_RAY_PG_TIMEOUT_IN_S="600",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1800",
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
    )
    # IsoExec explicitly selects the qualified interpreter for every Ray actor.
    # Ray's automatic uv hook otherwise replaces it with a new empty environment.
    env.pop("RAY_RUNTIME_ENV_HOOK", None)
    secrets = [v for k, v in env.items() if v and any(t in k for t in ("API_KEY", "TOKEN", "SECRET", "PASSWORD"))]
    with (a.out / "run.log").open("w") as log:
        proc = subprocess.Popen(
            command, cwd=a.out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        (a.out / "driver.pid").write_text(str(proc.pid))
        for line in proc.stdout:
            for secret in secrets:
                line = line.replace(secret, "[REDACTED]")
            log.write(line)
            log.flush()
        code = proc.wait()
    (a.out / "exit.json").write_text(json.dumps({"exit_code": code}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
