"""Compile on CPU, then run one bounded four-rank decode correctness check."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/IsoExec")
SOURCE = Path(os.environ.get("ISOEXEC_VALIDATION_SOURCE", str(ROOT)))
READY = os.environ.get("ISOEXEC_DECODE_PREPARED_IMAGE")
app = modal.App("isoexec-decode-fixed-cost")


def _prepare_image():
    """No CUDA context: build the changed conv and existing GDN libraries with the driver stub."""
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "OMP_NUM_THREADS": "1", "MAX_JOBS": "4",
        "LD_LIBRARY_PATH": "/tmp/isoexec-driver-stub:" + os.environ.get("LD_LIBRARY_PATH", "")}
    script = r'''
import importlib,json,subprocess,shutil,torch
from importlib import metadata
from pathlib import Path
from isoexec.ops.gdn.conv_sm90._extension import extension as conv
from isoexec.ops.gdn.gdn_cpr_sm90._extension import extension as gdn
from isoexec.ops.norms.norms_sm90._extension import extension as norms
result={'conv_library':conv().__file__,'gdn_library':gdn().__file__,'norms_library':norms().__file__,
        'torch':torch.__version__,'cuda':torch.version.cuda,'triton':metadata.version('triton'),
        'sglang':metadata.version('sglang')}
dump=shutil.which('cuobjdump')
if dump:
    raw=subprocess.check_output([dump,'--dump-resource-usage',result['gdn_library']],text=True)
    lines=raw.splitlines();keep=[]
    for i,line in enumerate(lines):
        if 'decode_kernel' in line:keep.extend(lines[i:i+5])
    result['decode_resources']='\n'.join(keep)
manifest=json.loads(Path('/root/IsoExec/validation-source.json').read_text())
for entry in manifest.get('precompile',[]):
    module,fn=entry.rsplit('.',1);getattr(importlib.import_module(module),fn)()
Path('/root/IsoExec/decode-compile.json').write_text(json.dumps(result,indent=2))
print('CPU_COMPILE='+json.dumps(result),flush=True)
'''
    result = subprocess.run(["python", "-c", script], env=env, cwd="/root/IsoExec", timeout=850,
                            capture_output=True, text=True, check=False)
    print(result.stdout[-14000:], flush=True)
    print(result.stderr[-5000:], flush=True)
    if result.returncode:
        raise RuntimeError(f"CPU compilation failed ({result.returncode})")


def _prepare_triton_only():
    """Reuse unchanged C++ libraries; compile only updated Python-generated kernels."""
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "OMP_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": "/tmp/isoexec-driver-stub:" + os.environ.get("LD_LIBRARY_PATH", "")}
    script = r'''
import importlib,json
from pathlib import Path
manifest=json.loads(Path('/root/IsoExec/validation-source.json').read_text())
for entry in manifest.get('precompile',[]):
    module,fn=entry.rsplit('.',1);getattr(importlib.import_module(module),fn)()
print('Updated Triton kernels compiled; parent C++ libraries retained.',flush=True)
'''
    result = subprocess.run(["python", "-c", script], cwd="/root/IsoExec", env=env,
                            capture_output=True, text=True, timeout=300, check=False)
    print(result.stdout[-6000:], flush=True)
    print(result.stderr[-4000:], flush=True)
    if result.returncode:
        raise RuntimeError("Updated Triton CPU compilation failed")


if READY:
    image = modal.Image.from_id(READY)
elif modal.is_local():
    image = modal.Image.from_id(os.environ.get("ISOEXEC_DECODE_BASE_IMAGE", "im-66ERS6uo9U4chcLhHZBkFu"))
    source_manifest = json.loads((SOURCE / "validation-source.json").read_text())
    incremental = source_manifest.get("python_file_overlay") or source_manifest.get("test_file_overlay")
    if incremental:
        if any(not path.endswith(".py") or "/csrc/" in path for path in incremental):
            raise RuntimeError("Incremental validation overlay accepts Python files only")
        image = image.add_local_dir(str(SOURCE / "image-overlay"), "/root/IsoExec", copy=True)
    else:
        image = image.add_local_dir(str(SOURCE / "isoexec"), "/root/IsoExec/isoexec", copy=True,
            ignore=["**/__pycache__/**", "**/*.pyc", "**/build/**"])
    image = image.add_local_file(str(SOURCE / "validation-source.json"),
                                 "/root/IsoExec/validation-source.json", copy=True)
    if not incremental:
        image = image.run_function(_prepare_image, cpu=4, memory=16384, timeout=900)
    elif source_manifest.get("python_file_overlay"):
        image = image.run_function(_prepare_triton_only, cpu=4, memory=8192, timeout=360)
else:
    image = modal.Image.from_id("im-66ERS6uo9U4chcLhHZBkFu")


def _manifest():
    manifest = json.loads((SOURCE / "validation-source.json").read_text())
    for path, digest in manifest["sha256"].items():
        if hashlib.sha256((SOURCE / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen source changed: {path}")
    return manifest


def _check_sources(manifest):
    for path, digest in manifest["sha256"].items():
        if hashlib.sha256((Path("/root/IsoExec") / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Prepared source differs: {path}")


@app.function(image=image, cpu=(2, 4), memory=(8192, 16384), timeout=240, retries=0,
              max_containers=1, single_use_containers=True)
def cpu_checks(manifest):
    _check_sources(manifest)
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "OMP_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": "/tmp/isoexec-driver-stub:" + os.environ.get("LD_LIBRARY_PATH", "")}
    paths = manifest.get("cpu_tests", [
        "isoexec/runtimes/sglang/tests/test_residual_norm_cpu.py",
        "isoexec/runtimes/sglang/tests/test_gdn_decode_slots_cpu.py",
        "isoexec/runtimes/sglang/tests/test_inputs_cpu.py",
        "isoexec/runtimes/sglang/tests/test_state_rows_cpu.py",
    ])
    result = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths],
        cwd="/root/IsoExec", env=env, timeout=210, capture_output=True, text=True, check=False)
    print(result.stdout[-12000:], flush=True)
    print(result.stderr[-5000:], flush=True)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
            "compiled": json.loads(Path("/root/IsoExec/decode-compile.json").read_text())}


@app.function(image=image, cpu=1, memory=2048, timeout=45, retries=0,
              max_containers=1, single_use_containers=True)
def inspect_cast():
    import re

    header = Path("/usr/local/cuda/include/cuda_bf16.hpp")
    source = header.read_text()
    match = re.search(r"float\s+__internal_device_bfloat162float\s*\([^)]*\)\s*\{", source)
    snippet = source[max(0, match.start()-100):match.start()+1700] if match else "definition not found"
    variants = []
    roots = {Path(os.environ.get("TRITON_CACHE_DIR", "/root/.triton/cache")),
             Path.home()/".triton/cache", Path.home()/".cache/triton"}
    for root in roots:
        if root.exists():
            for path in root.rglob("_columns.ptx"):
                ptx = path.read_text()
                if "bf16" in ptx:
                    variants.append({"path": str(path), "instructions": [line for line in ptx.splitlines()
                        if any(op in line for op in ("bf16", "shl.b32", "mov.b32", "ld.global.b16"))][:80]})
    return {"header": str(header), "snippet": snippet, "column_cast_ptx": variants}


def _run_gpu(manifest, child_timeout):
    _check_sources(manifest)
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                       "ISOEXEC_PIK_FASTLAUNCH": "1",
                       "ISOEXEC_DECODE_GPU_PHASE": manifest.get("gpu_phase", "all"),
                       "ISOEXEC_DECODE_GPU_SHORT": "1" if manifest.get("gpu_short") else "0"}
    try:
        result = subprocess.run(["python", "-m", "isoexec.ops.collectives.tests.bench_decode_fixed_cost_gpu"],
            cwd="/root/IsoExec", env=env, timeout=child_timeout, capture_output=True, text=True, check=False)
        record = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as exc:
        record = {"returncode": 124, "stdout": (exc.stdout or b"").decode(),
                  "stderr": (exc.stderr or b"").decode() + "\nbounded GPU check timed out"}
    print(record["stdout"][-16000:], flush=True)
    print(record["stderr"][-6000:], flush=True)
    return record


@app.function(image=image, gpu=["H200:4", "H100!:4"], cpu=(4, 8), memory=(16384, 32768),
              timeout=30, startup_timeout=15, retries=0, max_containers=1,
              single_use_containers=True, scaledown_window=2)
def gpu_check(manifest):
    return _run_gpu(manifest, 25)


@app.function(image=image, gpu=["H200:4", "H100!:4"], cpu=(4, 8), memory=(16384, 32768),
              timeout=18, startup_timeout=8, retries=0, max_containers=1,
              single_use_containers=True, scaledown_window=2)
def gpu_check_short(manifest):
    if manifest.get("gpu_phase") != "reductions":
        raise RuntimeError("The short GPU allocation only admits the already-prepared reduction proof")
    return _run_gpu(manifest, 15)


@app.local_entrypoint()
def main(stage: str = "cpu"):
    manifest = _manifest()
    if stage == "cpu":
        result = cpu_checks.remote(manifest)
        Path("/tmp/isoexec-decode-fixed-cpu.json").write_text(json.dumps(result, indent=2))
        if result["returncode"]:
            raise RuntimeError("CPU checks failed; GPU allocation refused")
        Path("/tmp/isoexec-decode-fixed-image.json").write_text(json.dumps(
            {"image_id": image.object_id, "source": str(SOURCE), "manifest": manifest}, indent=2))
        print("GPU-ready " + image.object_id)
    elif stage == "gpu":
        receipt = json.loads(Path("/tmp/isoexec-decode-fixed-image.json").read_text())
        if not READY or receipt["image_id"] != READY or receipt["manifest"] != manifest:
            raise RuntimeError("Matching CPU checks are required before GPU allocation")
        result = gpu_check_short.remote(manifest) if manifest.get("gpu_short") else gpu_check.remote(manifest)
        result["manifest"] = manifest
        Path("/tmp/isoexec-decode-fixed-gpu.json").write_text(json.dumps(result, indent=2))
        if result["returncode"]:
            raise RuntimeError("GPU correctness check did not pass")
    elif stage == "inspect":
        result = inspect_cast.remote()
        Path("/tmp/isoexec-decode-cast-source.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    else:
        raise ValueError("stage must be cpu, gpu or inspect")
