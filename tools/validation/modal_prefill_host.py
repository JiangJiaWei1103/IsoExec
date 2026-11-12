"""Implement first, then one bounded two-GPU parity/benchmark run. No cluster operations.

uvx --from modal modal run --profile n26100456 --env main tools/validation/modal_prefill_host.py
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/IsoExec")
SOURCE = Path(os.environ.get("ISOEXEC_VALIDATION_SOURCE", str(ROOT)))
TEST_SOURCE = Path(os.environ.get("ISOEXEC_VALIDATION_TEST_SOURCE", str(SOURCE)))
app = modal.App("isoexec-prefill-host")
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
    .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "ISOEXEC_PIK_FASTLAUNCH": "1"})
    .add_local_dir(str(SOURCE / "isoexec"), "/root/IsoExec/isoexec", copy=True,
                   ignore=["**/__pycache__/**", "**/*.pyc"])
    .run_commands(
        "cd /root/IsoExec && PYTHONPATH=/root/IsoExec python -m pytest -q --disable-warnings -p no:cacheprovider "
        "isoexec/core/tests/test_device_capability_cache_cpu.py "
        "isoexec/nn/tests/test_dual_arch_placement_cpu.py "
        "isoexec/ops/tests/test_resolve_cpu.py isoexec/ops/tests/test_family_facades_cpu.py "
        "isoexec/ops/collectives/tests/test_group_metadata_cache_cpu.py "
        "isoexec/ops/collectives/tests/test_pik_fastlaunch_cpu.py "
        "isoexec/ops/collectives/tests/test_pik_sym_pool_key_cpu.py "
        "isoexec/ops/collectives/tests/test_pik_transport_observability_cpu.py "
        "isoexec/ops/collectives/tests/test_pik_fused_barrier_cpu.py "
        "isoexec/ops/moe/tests/test_engine_ep_dispatch_cpu.py "
        "isoexec/compiler/tests/test_output_contract_cpu.py "
        "isoexec/compiler/tests/test_capture_cpu.py "
        "isoexec/runtimes/sglang/tests/test_state_rows_cpu.py",
        "cd /root/IsoExec && mkdir -p /tmp/isoexec-driver-stub && "
        "ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/isoexec-driver-stub/libcuda.so.1 && "
        "PYTHONPATH=/root/IsoExec LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH "
        "LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH MAX_JOBS=4 "
        "python -c 'from isoexec.ops.moe.moe_sm90._extension import extension; extension(); print(\"CPU MoE precompile complete\")'")
)
for test_path in ("isoexec/ops/moe/tests/test_engine_ep_dispatch_gpu.py",
                  "isoexec/ops/collectives/tests/test_pik_decode_gpu.py"):
    image = image.add_local_file(str(TEST_SOURCE / test_path), "/root/IsoExec/" + test_path, copy=True)


@app.function(image=image, gpu=["H100!:2", "H200:2"], cpu=(4, 8), memory=(16384, 32768), timeout=300,
              startup_timeout=60, retries=0, max_containers=1, scaledown_window=2, single_use_containers=True)
def verify():
    import torch

    start = time.monotonic()
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "count": torch.cuda.device_count(),
                      "torch": torch.__version__, "max_gpu_seconds": 300}), flush=True)
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1",
                        "ISOEXEC_TEST_EP_WORLD": str(torch.cuda.device_count()),
                        "ISOEXEC_PIK_FUSED_BARRIER": "0", "ISOEXEC_PIK_FASTLAUNCH": "1"}
    commands = [
        ["python", "-m", "pytest", "-q", "-s", "--disable-warnings", "-p", "no:cacheprovider",
         "isoexec/ops/mm/tests/test_launch_memo_gpu.py"],
        ["python", "isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py"],
        ["python", "-m", "pytest", "-q", "--disable-warnings", "-p", "no:cacheprovider",
         "isoexec/ops/moe/tests/test_engine_dispatch_gpu.py"],
        ["python", "-m", "pytest", "-q", "-s", "--disable-warnings", "-p", "no:cacheprovider",
         "isoexec/ops/moe/tests/test_engine_ep_dispatch_gpu.py"],
        ["python", "-m", "pytest", "-q", "-s", "--disable-warnings", "-p", "no:cacheprovider",
         "isoexec/ops/collectives/tests/test_pik_decode_gpu.py"],
    ]
    results = []
    for command in commands:
        print("RUN " + " ".join(command), flush=True)
        remaining = max(1, int(265 - (time.monotonic() - start)))
        done = subprocess.run(command, check=False, cwd="/root/IsoExec", env=env,
                              capture_output=True, text=True, timeout=remaining)
        print(done.stdout, flush=True)
        print(done.stderr[-6000:], flush=True)
        results.append({"command": command, "returncode": done.returncode,
                        "stdout": done.stdout, "stderr": done.stderr})
        if done.returncode:
            break
    seconds = time.monotonic() - start
    gpu_rate = 4.54 if "H200" in torch.cuda.get_device_name() else 3.95
    return {"results": results, "seconds": seconds,
            "resource_cost_estimate_usd": seconds * (torch.cuda.device_count() * gpu_rate + 8 * 0.0473 + 32 * 0.008) / 3600}


@app.local_entrypoint()
def main():
    result = verify.remote()
    path = Path("/tmp/isoexec-prefill-host.json")
    path.write_text(json.dumps(result, indent=2))
    print(f"Result: {path}; resource estimate=${result['resource_cost_estimate_usd']:.3f}, excludes image build")
    if any(r["returncode"] for r in result["results"]):
        raise RuntimeError("Checks failed; do not use the candidate paths")
