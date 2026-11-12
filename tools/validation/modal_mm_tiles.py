"""One bounded H100 run: validate the implemented GEMM tiling, then measure it.

uvx --from modal modal run --profile n26100456 --env main tools/validation/modal_mm_tiles.py
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/IsoExec")
SOURCE = Path(os.environ.get("ISOEXEC_VALIDATION_SOURCE", str(ROOT)))
app = modal.App("isoexec-mm-tiles-parity")
image = (
    modal.Image.from_registry(
        "novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron"
        "@sha256:41c779f16c141e9eb42259a848f0a1dea4a2e0da78173b5f5bb1d4547ce2e38a")
    .run_commands(
        "python -m pip install --no-cache-dir pytest",
        "python -m pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130",
        "python -m pip install --no-cache-dir vllm==0.33.0",
        "python -m pip install --no-cache-dir --no-deps transformers==5.22.0",
        "python -c 'from vllm.model_executor.determinism import batch_invariant; print(batch_invariant.__file__)'")
    .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(SOURCE / "isoexec"), "/root/IsoExec/isoexec", ignore=["**/__pycache__/**", "**/*.pyc"])
)


@app.function(image=image, gpu="H100!", cpu=(2, 4), memory=(8192, 24576), timeout=300,
              startup_timeout=60, retries=0, max_containers=1, scaledown_window=2, single_use_containers=True)
def verify():
    import torch

    start = time.monotonic()
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "gpu_timeout_s": 300}), flush=True)
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "MAX_JOBS": "4", "OMP_NUM_THREADS": "4",
                        "ISOEXEC_MM_CUBLASLT": "0", "ISOEXEC_MM_TILES": "1",
                        "ISOEXEC_MM_TILES_DECODE_BUCKET": "1"}
    commands = [
        ["python", "-m", "pytest", "-q", "--disable-warnings", "-p", "no:cacheprovider",
         "isoexec/ops/mm/tests/test_mm_vendor_provenance_cpu.py",
         "isoexec/ops/mm/tests/test_mm_runtime_seam_cpu.py"],
        ["python", "isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py"],
        ["python", "-m", "isoexec.ops.mm.tests.bench_mm_tiles"],
    ]
    results = []
    for command in commands:
        print("RUN " + " ".join(command), flush=True)
        remaining = max(1, int(240 - (time.monotonic() - start)))
        done = subprocess.run(command, check=False, cwd="/root/IsoExec", env=env, capture_output=True, text=True,
                              timeout=remaining)
        print(done.stdout, flush=True)
        print(done.stderr[-6000:], flush=True)
        results.append({"command": command, "returncode": done.returncode,
                        "stdout": done.stdout, "stderr": done.stderr})
        if done.returncode:
            break
    seconds = time.monotonic() - start
    return {"results": results, "seconds": seconds,
            "resource_cost_estimate_usd": seconds * (0.001097 + 4 * 0.0000131 + 24 * 0.00000222)}


@app.local_entrypoint()
def main():
    result = verify.remote()
    path = Path("/tmp/isoexec-mm-tiles-result.json")
    path.write_text(json.dumps(result, indent=2))
    print(f"Result: {path}; function seconds={result['seconds']:.1f}; "
          f"resource estimate=${result['resource_cost_estimate_usd']:.3f} (excludes image build)")
    if any(r["returncode"] for r in result["results"]):
        raise RuntimeError("Parity check failed; do not use the candidate tiles")
