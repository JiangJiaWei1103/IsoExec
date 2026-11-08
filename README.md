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
- CUDA 13 toolkit; setup uses `$CUDA_HOME`, else `$CUDA_PATH`, else the toolkit whose `nvcc` is on `PATH`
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

## Acknowledgements

IsoExec builds on the work of these projects:

- [FlashMLA](https://github.com/deepseek-ai/FlashMLA) (DeepSeek): the SM90 and SM100 MLA kernels
  are derived from it.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) (Tri Dao): FA3 (vendored in
  `isoexec/ops/attention/gqa_sm90/fa3`) is the SM90 GQA attention kernel for trainer and engine, and an
  FA3 helper is used in the MLA kernels. FA4's SM100 backward (vendored in
  `isoexec/ops/_vendor/flash_attn_cute`) is the SM100 GQA backward, and the SM100 GQA forward's
  execution is derived from FA4's forward.
- [QuACK](https://github.com/Dao-AILab/quack) (Tri Dao and contributors): the CuTe DSL helpers FA4's
  backward imports, vendored beside it.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (Songlin Yang, Yu
  Zhang and contributors) and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) (Tri Dao):
  the GDN kernels. The forward and convolution kernels are vendored by way of vLLM; the trainer's GDN
  backward is vendored directly from flash-linear-attention 0.5.2 (`isoexec/ops/gdn/shared/vendored_fla_bwd`).
- [vLLM](https://github.com/vllm-project/vllm): the inference runtime, and the source of the vendored
  GDN, convolution and batch-invariant GEMM kernels.
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (NVIDIA): the training runtime, and the source
  of the vendored RoPE and attention output-gate references.
- [CUTLASS](https://github.com/NVIDIA/cutlass) (NVIDIA): CuTe/CUTLASS headers for the native kernels,
  fetched at a pinned commit by `make setup`.
- [SkyRL](https://github.com/NovaSky-AI/SkyRL) and [torchtitan](https://github.com/pytorch/torchtitan):
  the RL integration, and the packed-sequence logprob and varlen attention code adapted from them.

## License

[Apache-2.0](LICENSE). Third-party code included in this repository keeps its own license; see
[NOTICE](NOTICE) for the files, copyright holders and full license texts.
