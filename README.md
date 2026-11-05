# IsoExec

> One model. One numerical path. Same bits.

IsoExec is a cross-framework execution layer that enables RL trainers and rollout engines to compute bit-identical
logprobs. It eliminates training-inference mismatch by introducing:

- **One model definition.** An `nn.Module` built from `isoexec.nn` components and shared between the trainer and rollout
  engine.
- **One numerical path.** Operations bind to architecture-specific kernels with matching numerical behavior across
  runtimes.
- **Exact verification.** The trainer independently recomputes logprobs and checks them against the rollout's before
  policy updates. When enabled, full-vocabulary verification compares every logprob bit for bit and fails fast on any
  mismatch.

## Supported Environment

### Host requirements

IsoExec setup runs directly on a compatible Linux GPU host.

- Linux x86_64 with glibc 2.28 or newer
- NVIDIA SM90 GPU; the tested host used H100 80GB
- Driver 580.65.06 or newer
- CUDA 13 toolkit installed at `/usr/local/cuda`, with `nvcc` at `/usr/local/cuda/bin/nvcc`
- `gcc` and `g++`
- `git`, `make` and `uv`

Setup does not install the driver, the CUDA toolkit or the compilers. The toolkit and `gcc`/`g++` are required because
setup compiles FA3 from pinned source, and IsoExec compiles its own CUDA sources with `torch.utils.cpp_extension` the
first time they are used. The `nvidia-cuda-nvcc` package in the SkyRL lock is not used for either. Check the host with
`/usr/local/cuda/bin/nvcc --version` (release 13.x) and `g++ --version`; setup checks these requirements before
installing anything.

### Tested models

- Qwen3.5-0.8B
- Qwen1.5-MoE-A2.7B

## Installation

Install `isoexec` and its dependencies:

```sh
git clone https://github.com/zanderjiang/IsoExec.git
cd IsoExec
git checkout v0.1.0
make setup
```

The complete runtime is created under `~/.isoexec`.

Before v0.1.0 is published, maintainers can install a locally built candidate with
`make setup WHEEL="$PWD/dist/isoexec-0.1.0-py3-none-any.whl"`.

## Development

```sh
make setup-dev
```

After changing the SkyRL lock or `[overrides]` in `environments/default.toml`, run `make setup-dev` with a new 
`ISOEXEC_ROOT` on a GPU host: only this path checks `[[metadata_conflicts]]` against the
installed lock; `make setup` does not rerun this check.

## License

[Apache-2.0](LICENSE).

The native [Qwen3.5 MoE text model](isoexec/models/v2/qwen3_5_moe/README.md)
supports the 35B-A3B configuration with Hugging Face checkpoint conversion.
