"""Prepare by default; explicit --execute is required after GPU allocation."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from performance_common import digest, external, positive, write_json
from ppo_common import validate_fixture, validate_ppo_manifest
from run_training_performance import gpu_preflight, make_environment


def cudnn_preflight(env):
    """Check the actual dynamic-loader result without initializing CUDA."""
    code = """import json, pathlib, sysconfig, torch
assert not torch.cuda.is_initialized(), 'CUDA initialized during CPU preflight'
version = torch.backends.cudnn.version()
assert version == 92301, f'Unexpected pinned cuDNN version: {version}'
assert not torch.cuda.is_initialized(), 'cuDNN version query initialized CUDA'
expected = (pathlib.Path(sysconfig.get_paths()['purelib']) / 'nvidia/cudnn/lib').resolve()
paths = sorted({line.split(maxsplit=5)[5].strip() for line in pathlib.Path('/proc/self/maps').read_text().splitlines() if '/libcudnn' in line})
assert paths and all(pathlib.Path(p).resolve().is_relative_to(expected) for p in paths), f'cuDNN loaded outside pinned environment: {paths}'
print(json.dumps({'torch_version': torch.__version__, 'cudnn_version': version, 'cuda_initialized': torch.cuda.is_initialized(), 'cudnn_paths': paths}))
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, CUDA_VISIBLE_DEVICES=""),
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"CPU-only cuDNN compatibility preflight failed: {result.stderr}")
    import json
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "inputs", "out", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--create-reference", action="store_true")
    parser.add_argument("--warmup-updates", type=positive, default=1)
    parser.add_argument("--measured-updates", type=positive, default=2)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = validate_ppo_manifest(args.manifest)
    validate_fixture(args.inputs, args.config)
    out, reference = external(args.out), external(args.reference)
    if out.exists() and any(p.name not in {"build", "prepared.json", "cache-clone.json", "cache-clone-receipt.json"} for p in out.iterdir()):
        raise ValueError("output has prior execution state")
    if args.create_reference and reference.exists():
        raise ValueError("reference output must be new")
    if not args.create_reference and not all((reference / f"dp{i}.pt").is_file() for i in range(2)):
        raise ValueError("common reference score files are missing")
    env = make_environment(manifest, out, 24)
    env["SKYRL_DUMP_INFRA_LOG_TO_STDOUT"] = "1"
    env.pop("SKYRL_LOG_FILE", None)
    here = Path(__file__).resolve().parent
    command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8", str(here / "ppo_confirmation_probe.py")]
    for name in ("manifest", "config", "inputs", "out", "reference"):
        command += [f"--{name}", str(getattr(args, name).resolve())]
    command += ["--warmup-updates", str(args.warmup_updates), "--measured-updates", str(args.measured_updates)]
    if args.create_reference:
        command.append("--create-reference")
    disclosed = {"PYTHONPATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE", "TMPDIR", "TRITON_CACHE_DIR",
                 "TORCH_EXTENSIONS_DIR", "PIK_CACHE", "CUDA_CACHE_PATH", "SKYRL_DUMP_INFRA_LOG_TO_STDOUT",
                 "LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_HOME"}
    disclosed.update(k for k in env if k == "ISOEXEC" or k.startswith("ISOEXEC_"))
    runtime = cudnn_preflight(env)
    runtime_environment = {k: env.get(k, "") for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_HOME")}
    note = {"runtime_environment": runtime_environment, "runtime_preflight": runtime, "environment": {k: env[k] for k in sorted(disclosed) if k in env}, "command": command, "manifest_sha256": digest(args.manifest), "inputs_sha256": digest(args.inputs),
            "config_sha256": digest(args.config), "tool_hashes": {p.name: digest(p) for p in here.iterdir() if p.suffix in (".py", ".sh")},
            "scope": "actual native PPO worker timing; synthetic controls; no generation/Ray lifecycle"}
    prepared = out / "prepared.json"
    if prepared.exists():
        import json
        if {k: v for k, v in json.loads(prepared.read_text()).items() if k != "environment"} != {k: v for k, v in note.items() if k != "environment"}:
            raise ValueError("prepared identity changed; use new output")
    write_json(prepared, note)
    if not args.execute:
        print(f"Prepared only: {prepared}")
        return
    gpu_preflight(out)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=False)
    Path(env["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    code = 1
    try:
        with (out / "run.log").open("w") as log:
            subprocess.run([sys.executable, "-B", "-c", "from triton.backends.nvidia.driver import CudaUtils; CudaUtils()"],
                           env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT, check=True)
            code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    finally:
        write_json(out / "exit.json", {"returncode": code, "finished_unix": time.time()})
    raise SystemExit(code)


if __name__ == "__main__":
    main()
