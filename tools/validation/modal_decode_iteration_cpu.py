"""CPU-only compilation and checks for a frozen decode iteration.

There are no GPU functions in this app. A matching source manifest is required;
one four-core, 16-GiB function with a 260-second timeout is the only execution.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import modal

SOURCE = Path(os.environ.get("ISOEXEC_VALIDATION_SOURCE", "/tmp/isoexec-decode-iteration"))
BASE = "im-S5M2w5MDw0aKfUz0fBeU25"
app = modal.App("isoexec-decode-iteration-cpu")
image = modal.Image.from_id(BASE)
if modal.is_local():
    image = image.add_local_dir(str(SOURCE / "overlay"), "/root/IsoExec", copy=True)


@app.function(image=image, cpu=4, memory=16384, timeout=260, startup_timeout=30,
              retries=0, max_containers=1, single_use_containers=True)
def check_cpu(manifest):
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((Path("/root/IsoExec") / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Prepared source differs: {name}")
    env = os.environ | {"PYTHONPATH": "/root/IsoExec", "OMP_NUM_THREADS": "1", "MAX_JOBS": "4",
                       "LD_LIBRARY_PATH": "/tmp/isoexec-driver-stub:" + os.environ.get("LD_LIBRARY_PATH", "")}
    script = r'''
import importlib,json,shutil,subprocess,sys,torch
from pathlib import Path
from isoexec.ops.gdn.gdn_cpr_sm90._extension import build_dir,extension
# The parent image already compiled this extension at the same source paths,
# compiler flags and module name. Preserve Ninja's dependency metadata and
# objects: only changed bindings/decode translation units need recompilation.
# Never copy the old shared library into the new source-hash directory.
destination=build_dir()
destination.mkdir(parents=True,exist_ok=True)
parent=destination.parent/'torch-2.14.0+cu130-py312-c50d1565838de4be'
if parent.exists() and parent!=destination:
    for source in parent.iterdir():
        if source.suffix=='.o' or source.name in ('.ninja_log','.ninja_deps'):
            target=destination/source.name
            if not target.exists():shutil.copy2(source,target)
library=extension()
record={'torch':torch.__version__,'cuda':torch.version.cuda,'library':library.__file__,
        'has_decode_late':hasattr(library,'decode_late'),'GPU_allocated':False}
dump=shutil.which('cuobjdump')
if dump:
    raw=subprocess.check_output([dump,'--dump-resource-usage',library.__file__],text=True)
    rows=raw.splitlines()
    record['decode_resources']='\n'.join(line for i,line in enumerate(rows)
        if 'decode_kernel' in line or (i and 'decode_kernel' in rows[i-1]))
print('CPU_BUILD='+json.dumps(record),flush=True)
manifest=json.loads(Path('/root/IsoExec/decode-iteration-source.json').read_text())
for entry in manifest['precompile']:
    module,name=entry.rsplit('.',1)
    getattr(importlib.import_module(module),name)()
print('CPU_PRECOMPILE=passed',flush=True)
result=subprocess.run([sys.executable,'-m','pytest','-q','--import-mode=importlib','-p','no:cacheprovider',*manifest['cpu_tests']],check=False)
raise SystemExit(result.returncode)
'''
    try:
        result = subprocess.run(["python", "-c", script], cwd="/root/IsoExec", env=env,
                                timeout=235, capture_output=True, text=True, check=False)
        record = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as exc:
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        record = {"returncode": 124, "stdout": decoded(exc.stdout), "stderr": decoded(exc.stderr),
                  "timed_out": True}
    print(record["stdout"][-12000:], flush=True)
    print(record["stderr"][-8000:], flush=True)
    return record


@app.local_entrypoint()
def main():
    destination = SOURCE / "cpu-result.json"
    if destination.exists():
        raise RuntimeError("Refusing to run again for an existing CPU result")
    manifest = json.loads((SOURCE / "overlay/decode-iteration-source.json").read_text())
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((SOURCE / "overlay" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen source changed: {name}")
    record = check_cpu.remote(manifest)
    record.update(source_manifest=manifest, base_image=BASE, GPU_allocated=False)
    destination.write_text(json.dumps(record, indent=2) + "\n")
    print(f"CPU result: {destination}")
    if record["returncode"]:
        raise RuntimeError("CPU compilation/checks did not pass")
