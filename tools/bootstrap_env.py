#!/usr/bin/env python3
"""Rebuild the pinned CUDA 13 numerical environment on a fresh x86_64 Linux machine.

Run with system Python (3.12), then source ROOT/env.sh. Downloads, environments,
build products, and caches all stay under ROOT, default /mnt/local_store/isoexec-bringup.
The numerical wheels are checked against the repository's SHA256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MIRROR = "https://github.com/zanderjiang/SkyRL-IsoExec/releases/download/wheels-20260620"
PINS = [
    # TODO(jiangjiawei1103): Qualify CUTLASS DSL 4.7.1 for models bound to
    # torch.nn.functional.rms_norm; they currently require the verified 4.5.2 rounding.
    "nvidia-cutlass-dsl[cu13]==4.7.1",
    "nvidia-cutlass-dsl-libs-cu13==4.7.1",
    "transformers==5.16.1",
    "tokenizers==0.23.2",
    "ray==2.57.0",
    "flashinfer-python==0.6.18.post1",
    "apache-tvm-ffi==0.1.12",
    "tilelang==0.1.13",
    "xgrammar==0.2.3",
    "quack-kernels[cu13]==0.6.5",
    "nvidia-nccl-cu13==2.29.7",
    "nvidia-cudnn-cu13==9.20.0.48",
    "nvidia-cublas==13.1.1.3",
    "datasets==5.0.1",
    "torchvision==0.28.0",
    "outlines-core==0.2.14",
    "nvidia-cuda-nvcc==13.0.88",
    "nvidia-cuda-crt==13.0.88",
    "nvidia-nvvm==13.0.88",
    "nvidia-cuda-cccl==13.0.85",
    "nvidia-cuda-runtime==13.0.96",
    "protobuf==6.33.6",
    "grpcio-health-checking==1.81.1",
    "grpcio-reflection==1.81.1",
    "opentelemetry-sdk==1.44.0",
    "opentelemetry-exporter-otlp-common==0.65b0",
]
DEPS = [
    "build",
    "ruff",
    "transformer-engine==2.19.0",
    "transformer-engine-cu13==2.19.0",
    "megatron-core @ git+https://github.com/NVIDIA/Megatron-LM.git@d476c21be396dc666d2e04fa8c199c3851a1551f",
    "ray[default]==2.57.0",
    "safetensors",
    "numpy",
    "packaging",
    "pytest",
    "einops",
    "accelerate",
    "codetiming",
    "datasets",
    "dill",
    "hydra-core==1.3.4",
    "pandas",
    "peft==0.18.1",
    "pyarrow",
    "pybind11",
    "pylatexenc",
    "torchdata",
    "tensordict==0.14.2",
    "wandb",
    "tensorboard",
    "mathruler",
    "qwen-vl-utils",
    "nvtx",
    "pytest-asyncio",
    "onnxscript",
    "blobfile",
    "easydict",
    "interegular",
    "orjson",
    "scipy",
    "sglang-kernel==0.4.6.post1",
    "torch-memory-saver==0.0.9.post1",
    "msgpack",
    "ipython",
    "soundfile",
    "smg-grpc-servicer>=0.5.0",
    "modelscope",
    "timm",
    "kernels>=0.14.1,<0.15",
]


def run(*args: str, env: dict[str, str]) -> None:
    subprocess.run(args, env=env, check=True)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/mnt/local_store/isoexec-bringup"))
    ap.add_argument("--python", default="3.12")
    ap.add_argument("--wheel-mirror", default=MIRROR)
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--sglang-source", type=Path)
    ap.add_argument("--verl-source", type=Path)
    ap.add_argument("--skyrl-source", type=Path)
    ap.add_argument("--fla-source", type=Path, default=REPO.parent / "flash-linear-attention")
    args = ap.parse_args()
    root = args.root.expanduser()
    if not Path("/mnt/local_store").is_dir():
        ap.error("/mnt/local_store is unresolved; provision it before creating generated state")
    if not root.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        ap.error("--root must be under /mnt/local_store")
    for name in ("wheels", "envs", "cache", "tmp", "logs", "hf", "triton", "torch_extensions"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        UV_CACHE_DIR=str(root / "cache"),
        TMPDIR=str(root / "tmp"),
        HF_HOME=str(root / "hf"),
        XDG_CACHE_HOME=str(root / "cache"),
        TRITON_CACHE_DIR=str(root / "triton"),
        TORCH_EXTENSIONS_DIR=str(root / "torch_extensions"),
        TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
        CUDA_CACHE_PATH=str(root / "cache/cuda"),
        TORCH_HOME=str(root / "cache/torch"),
        PYTHONPYCACHEPREFIX=str(root / "cache/pycache"),
    )
    wheels = []
    for line in (REPO / "isoexec/pinned-wheels/wheels.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sha, name, upstream = line.split()
        dest = root / "wheels" / name
        if not dest.exists():
            # GitHub release assets normalize local-version '+' into '.'. Keep
            # the original filename locally so pip parses the wheel version.
            mirror_url = f"{args.wheel_mirror.rstrip('/')}/{name.replace('+', '.')}"
            urls = [upstream, mirror_url] if upstream != "-" else [mirror_url]
            partial = dest.with_suffix(dest.suffix + ".partial")
            print(f"Downloading {name}", flush=True)
            for i, url in enumerate(urls):
                try:
                    urllib.request.urlretrieve(url, partial)
                    break
                except urllib.error.URLError:
                    if i == len(urls) - 1:
                        raise
            if digest(partial) != sha:
                raise RuntimeError(f"SHA256 mismatch for downloaded {name}; retained {partial}")
            partial.replace(dest)
        if digest(dest) != sha:
            raise RuntimeError(f"SHA256 mismatch for cached {name}")
        wheels.append(dest)
    if args.download_only:
        print("All numerical wheels match the SHA256 manifest.")
        return
    venv = root / "envs/core"
    py = venv / "bin/python"
    if not py.exists():
        run("uv", "venv", "--python", args.python, str(venv), env=env)
    overrides = root / "overrides.txt"
    # uv must see the exact wheel sources on EVERY dependency solve. Otherwise
    # registry requirements can replace them; flashinfer-cubin and
    # flashinfer-jit-cache are not published on PyPI at these versions.
    overrides.write_text(
        "\n".join(
            [f"{p.name.split('-')[0]} @ {p.resolve().as_uri()}" for p in wheels] + PINS
        )
        + "\n"
    )
    run(
        "uv",
        "pip",
        "install",
        "--python",
        str(py),
        "--override",
        str(overrides),
        *map(str, wheels),
        *PINS,
        *DEPS,
        env=env,
    )
    run("uv", "pip", "install", "--python", str(py), "--no-deps", "-e", str(REPO), env=env)
    if args.sglang_source:
        source = args.sglang_source.resolve()
        actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        expected = "0f18d389b46bdb8d8860481019f55b402ec65a06"
        if actual != expected:
            raise RuntimeError(f"SGLang source drift: expected {expected}, got {actual}")
        run(
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            "--no-deps",
            "-e",
            str(source / "python"),
            env=dict(env, SGLANG_BUILD_RUST_EXTS="none", CARGO_TARGET_DIR=str(root / "cache/cargo-target")),
        )
    if args.verl_source:
        run(
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            "--override",
            str(overrides),
            "TransferQueue @ git+https://github.com/Ascend/TransferQueue.git@434f8c476b4be24bc087e6e95070e64efcc739f9",
            env=env,
        )
        patch_receipt = subprocess.check_output(
            [str(py), str(REPO / "tools/patch_transfer_queue.py")], env=env, text=True
        )
        (root / "transfer-queue-patch.json").write_text(patch_receipt)
        run("uv", "pip", "install", "--python", str(py), "--no-deps", "-e", str(args.verl_source.resolve()), env=env)
    if args.skyrl_source:
        source = args.skyrl_source.resolve()
        run(
            "uv",
            "sync",
            "--project",
            str(source),
            "--frozen",
            "--extra",
            "megatron",
            "--inexact",
            env=dict(env, UV_PROJECT_ENVIRONMENT=str(venv), VIRTUAL_ENV=str(venv)),
        )
        # Use SkyRL's lock instead of copying its changing `megatron` dependency list here.
        # Even with `--inexact`, `uv sync` replaces shared packages and upgrades nvcc to 13.4.
        # This bootstrap uses CUDA 13.0 headers and SHA-checked IsoExec wheels, so restore those
        # wheels and the CUDA 13.0 compiler pins before the compile and import checks below.
        run(
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            "--override",
            str(overrides),
            *map(str, wheels),
            *PINS,
            env=env,
        )
    site = venv / "lib/python3.12/site-packages"
    cuda = site / "nvidia/cu13"
    (cuda / "lib64").symlink_to("lib", target_is_directory=True) if not (cuda / "lib64").exists() else None
    for lib in (cuda / "lib").glob("lib*.so.*"):
        link = lib.parent / (lib.name.split(".so.")[0] + ".so")
        if not link.exists():
            link.symlink_to(lib.name)
    exports = {
        k: env[k]
        for k in (
            "UV_CACHE_DIR",
            "TMPDIR",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "CUDA_CACHE_PATH",
            "TORCH_HOME",
            "PYTHONPYCACHEPREFIX",
        )
    }
    exports.update(
        PY=str(py),
        ISOEXEC_RUNTIME_VENV=str(venv),
        CUDA_HOME=str(cuda),
        CUDA_LIB_PATH=str(cuda / "lib"),
        SKYRL_FLASHINFER_JIT_CUDA_HOME=str(cuda),
        PIK_CACHE=str(root / "cache/pik"),
        FLASHINFER_WORKSPACE_BASE=str(root / "cache/flashinfer"),
        SGLANG_CACHE_DIR=str(root / "cache/sglang"),
        RUFF_CACHE_DIR=str(root / "cache/ruff"),
        LD_LIBRARY_PATH=":".join(
            str(site / p)
            for p in ("torch/lib", "nvidia/cu13/lib", "nvidia/nccl/lib", "nvidia/cudnn/lib", "nvidia/nvshmem/lib")
        ),
        ISOEXEC_FLA_SOURCE=str(args.fla_source.resolve()),
        NVTE_FLASH_ATTN="0",
    )
    (root / "env.sh").write_text(
        "# Generated by IsoExec/tools/bootstrap_env.py\n"
        + "".join(f"export {k}={shlex.quote(v)}\n" for k, v in exports.items())
        + f'export PATH={shlex.quote(str(venv / "bin"))}:"$PATH"\n'
    )
    env.update(exports)
    probe = root / "tmp/cuda-header-probe.cu"
    probe.write_text(
        "#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n"
        "#include <cuda/std/type_traits>\n__global__ void probe(int* p) { *p = 1; }\n"
    )
    run(
        str(cuda / "bin/nvcc"),
        "-std=c++17",
        "-arch=sm_90",
        "-I" + str(site / "flashinfer/data/cccl/libcudacxx/include"),
        "-c",
        str(probe),
        "-o",
        str(root / "tmp/cuda-header-probe.o"),
        env=env,
    )
    run(
        str(py),
        "-c",
        "import torch,triton,transformers,flash_attn_interface,isoexec,tilelang,vllm,xgrammar; "
        "import megatron.core.tensor_parallel.random; "
        "import importlib.metadata as m,json; "
        "print(json.dumps({n:m.version(n) for n in "
        "['torch','triton','vllm','transformers','nvidia-cutlass-dsl','ray',"
        "'apache-tvm-ffi','tilelang','xgrammar']},indent=2))",
        env=env,
    )
    if args.verl_source:
        run(
            str(py),
            "-c",
            "import verl.trainer.main_ppo,transfer_queue; print('verl PPO and TransferQueue import OK')",
            env=env,
        )
    if args.sglang_source:
        run(str(py), "-c", "import sglang.srt.entrypoints.engine; print('SGLang engine import OK')", env=env)
    if args.skyrl_source:
        run(
            str(py),
            "-c",
            "import skyrl.train.config; "
            "import skyrl.backends.skyrl_train.workers.megatron.megatron_worker; "
            "import skyrl.backends.skyrl_train.inference_servers.setup; print('SkyRL worker/server imports OK')",
            env=env,
        )
    result = subprocess.check_output(["uv", "pip", "freeze", "--python", str(py)], env=env, text=True)
    (root / "requirements-resolved.txt").write_text(result)
    sources = {}
    for label, path in (
        ("isoexec", REPO),
        ("sglang", args.sglang_source),
        ("verl", args.verl_source),
        ("skyrl", args.skyrl_source),
        ("fla", args.fla_source),
    ):
        if path is None or not path.is_dir():
            continue

        def git(*argv, source_path=path):
            return subprocess.run(["git", "-C", str(source_path), *argv], capture_output=True, check=False).stdout

        tree_hash = hashlib.sha256()
        for name in sorted(set(git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0"))):
            if not name:
                continue
            source_file = path / os.fsdecode(name)
            if source_file.is_symlink():
                content = os.readlink(source_file).encode()
            elif source_file.is_file():
                content = bytes.fromhex(digest(source_file))
            else:
                continue
            tree_hash.update(name + b"\0" + content + b"\0")
        sources[label] = {
            "path": str(path.resolve()),
            "commit": git("rev-parse", "HEAD").decode().strip(),
            "diff_sha256": hashlib.sha256(git("diff", "HEAD")).hexdigest(),
            "source_tree_sha256": tree_hash.hexdigest(),
            "status": git("status", "--short").decode(),
        }
    check = subprocess.run(
        ["uv", "pip", "check", "--python", str(py)], env=env, text=True, capture_output=True, check=False
    )
    (root / "pip-check.txt").write_text(check.stdout + check.stderr)
    (root / "environment-receipt.json").write_text(
        json.dumps(
            {
                "wheels": {p.name: digest(p) for p in wheels},
                "python": str(py),
                "sources": sources,
                "pip_check_exit_code": check.returncode,
                "cuda_available": subprocess.check_output(
                    [str(py), "-c", "import torch;print(torch.cuda.is_available())"], env=env, text=True
                ).strip(),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Environment ready. Source {root / 'env.sh'}")


if __name__ == "__main__":
    main()
