# IsoExec: A Cross-Framework Abstraction for Training-Inference Determinism

> One model. One numerical path. Same bits.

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

| Model | Package | Checkpoints |
| --- | --- | --- |
| Qwen3.5 | `isoexec.models.qwen3_5` | `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-9B` |
| Qwen3.5 MoE | `isoexec.models.qwen3_5_moe` | `Qwen/Qwen3.5-35B-A3B-Base` |
| Qwen2 MoE | `isoexec.models.qwen2_moe` | `Qwen/Qwen1.5-MoE-A2.7B` |

Select a package with `isoexec_model.source.package` in a SkyRL Megatron/vLLM recipe. See
[STATUS](./STATUS.md) for what is natively qualified.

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
- [Compiler design](./isoexec/compiler/DESIGN.md)
- [Status and limits](./STATUS.md)

## License

[Apache-2.0](LICENSE).
