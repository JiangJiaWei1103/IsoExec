# IsoExec: A Cross-Framework Abstraction for Training-Inference Determinism

> One model. One numerical path. Same bits.

IsoExec is a cross-framework execution layer that enables RL trainers and rollout engines to compute bit-identical
IsoExec is a cross-framework execution layer that enables RL trainers and rollout engines to compute bit-identical
execution. It eliminates training-inference mismatch by introducing:

- **One model definition.** An `nn.Module` built from `isoexec.nn` components and shared between the trainer and rollout
  engine.
- **One numerical path.** Operations bind to architecture-specific kernels with matching numerical behavior across
  runtimes.
- **Bit-identical verification.** Trainer and inference compare full-vocabulary
  logprobs and ensure zero mismatch.

## Quickstart

Install `isoexec` and its dependencies:

```sh
git clone https://github.com/FirstLight-org/IsoExec.git
cd IsoExec
git checkout v0.1.0
make setup
```

Next, train Qwen3.5-0.8B for one GRPO step on GSM8K using one GPU:

```sh
make run-tiny
```

## Supported Hardware

| Platform | Specification |
| --- | --- |
| NVIDIA | B200; H100/H200 |

## Supported Models

| Model | SM90 | SM100 |
| --- | --- | --- |
| Qwen3.5 | Yes | Yes |
| GLM-5.3-Flash | No | Yes |
| DeepSeek-V4.1-Flash | No | Yes |

## Host Requirements

- Linux x86_64 (glibc 2.28 or newer)
- NVIDIA driver 580.65.06 or newer (the CUDA 13.0 minimum)
- CUDA 13 toolkit; setup uses `$CUDA_HOME`, or `/usr/local/cuda` when it is unset
- `gcc`, `g++`, `git`, `make`, `uv`, and `libnuma` (Debian/Ubuntu: `libnuma1`)

## Development

```sh
make setup-dev
```

After changing the SkyRL lock or `[overrides]` in `environments/default.toml`, run `make setup-dev` with a new 
`ISOEXEC_ROOT`: only this path checks `[[metadata_conflicts]]` against the installed lock; `make setup` does not rerun
this check.

## Documentation

- [Support a new model](./docs/support-new-model.md)

## License

[Apache-2.0](LICENSE).
