# IsoExec status

This release ships one model API, two runtimes and one RL integration:

| Area | Shipped |
| --- | --- |
| Model packages | `isoexec.models.qwen3_5` (Qwen3.5 dense), `isoexec.models.qwen3_5_moe` (Qwen3.5 MoE text), `isoexec.models.qwen2_moe` (Qwen1.5-MoE) |
| Trainer runtime | Megatron (`isoexec.runtimes.megatron`) |
| Inference runtime | vLLM (`isoexec.runtimes.vllm`) |
| Integration | SkyRL (`isoexec.integrations.skyrl`): Megatron training with vLLM rollouts |

A model package is an `nn.Module` built from `isoexec.nn` components (`model.py`) plus its
Hugging Face checkpoint conversions (`weight.py`), selected with
`isoexec_model.source.package`. See [Support a new model](docs/support-new-model.md) and the
[compiler design](isoexec/compiler/DESIGN.md).

## Native qualification

On H100, Qwen/Qwen3.5-0.8B (revision `2fc06364715b967f1860aea9cf38778875588b17`) completed real
SkyRL runs at PP1 (4 GPUs) and PP2 (8 GPUs): Megatron TP2/DP2 with SP, two vLLM TP2 engines,
colocated, text-only, BF16, MTP off. Each run passed the W0 full-vocabulary logprob comparison,
one native optimizer update, W1 weight sync and the W1 comparison. Details and the remaining
one-ULP BF16 weight differences after the update are recorded in the
[native qualification snapshot](isoexec/compiler/DESIGN.md#skyrl-native-qualification-snapshot).

`make run-tiny` repeats a one-GPU, one-step GRPO run of Qwen3.5-0.8B on GSM8K.

## Limits

- Larger models, PP4 and other parallel layouts are not natively qualified; CPU tests cover
  `qwen3_5_moe` and `qwen2_moe` geometry, checkpoint conversion and partitioning only.
- Native training checkpoint save/restore and Hugging Face export are unsupported; SkyRL
  refuses positive `trainer.ckpt_interval`/`trainer.hf_save_interval` and resume requests.
- MTP and speculative decoding are unsupported.
- Performance and long-run endurance are not qualified. Native Hugging Face bitwise fidelity
  is not claimed.
