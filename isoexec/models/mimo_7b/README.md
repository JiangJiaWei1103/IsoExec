MiMo-7B-RL decoder bringup

Validation scripts referenced below are preserved on the `debug` branch.
=======================

The importer consumes the released XiaomiMiMo/MiMo-7B-RL architecture: 36 dense
4096-wide layers, 32 query heads / 8 KV heads of width 128, full NeoX RoPE at
640000, ordinary RMSNorm epsilon 1e-5, biased QKV, and ungated attention without
QK normalization. All 435 decoder tensors map directly to HF checkpoint weights.
The 16 known auxiliary MTP tensors are excluded explicitly; MTP training is not
supported. Unknown configuration keys and unknown weight names still refuse.

The source checkpoint revision is pinned in `tools/validation/download_mimo.py`.
`examples/validation/gate_mimo.py` exercises a real checkpoint's strict load,
packed-batch invariance and finite decoder backward on one GPU. It is a model
bringup gate, not a vLLM/SGLang transport or RL training certificate.

Config serialization omits the new attention bias field only when it is false,
preserving historical Qwen fingerprints. MiMo's true value is serialized and
hashed. Missing original architecture fields still refuse.

Fresh H100 validation (2026-09-09): the real checkpoint gate passed with all 435
finite parameter gradients, loss 8.079079628, and exact full-vocabulary logits
for a 5-token sequence alone versus packed with an unrelated 3-token sequence.
Peak allocated memory was 33,682,236,928 bytes. Receipt:
`/mnt/local_store/isoexec-bringup/mimo/gate.json`. The cuBLASLt install certified
all 12 derived MiMo projection shapes and covered all three live projection
census sites.

The real vLLM and SGLang eager gates also passed exact trainer/engine prefill
and decode logprobs and batch invariance. Receipts are under
`/mnt/local_store/isoexec-bringup/mimo/{vllm-eager-r2,sglang-eager-r3}/gate.json`.
SGLang also passed sampled temperature-0.7 scores. Its spawned scheduler needs
the released MiMo HF configuration subclass before model registry import; the
MiMo deployment enables that metadata code, while the verified IsoExec wrapper
continues to own decoder execution.

The real vLLM lifecycle gate additionally passed 14 actual decode graph replays
across two captured sizes, exact sleep/wake scores, and an update of all 435
decoder parameters that changes the policy. A fresh trainer process reproduced
all six changed-policy token scores bitwise. Sleep freed 15,948,840,960 bytes,
leaving 2,245,001,216 bytes resident. Receipt:
`/mnt/local_store/isoexec-bringup/mimo/vllm-lifecycle.json`.
Reproduce with `tools/validation/run_mimo_vllm_lifecycle.py` after sourcing the bringup
environment; it reserves one GPU through Ray and releases its actor on exit.
The native HF SDPA BF16 baseline has identical greedy IDs on the five-token
diagnostic, with mean absolute logit difference 0.0718252 and maximum 0.6875.
This is a semantic comparison, not an exact arithmetic certificate: native HF
eager attention rounds scores to BF16 whereas the admitted FA3 implementation
keeps the score reduction in FP32. Saved first-layer traces and a CPU
reconstruction in `tools/validation/analyze_mimo_fidelity.py` isolate that difference.

The native SkyRL Megatron/vLLM run subsequently passed five real GSM8K GRPO
updates on four GPUs (TP4, batch 4, four samples per prompt, maximum 2048 response
tokens, full decode graphs). Native filtering retains reward-variable groups;
no rewards or advantages are fabricated. Each explicit W&B global step 1–5 has
zero maximum trainer/rollout logprob difference and a finite nonzero gradient
norm: 1.7193792, 1.9865292, 1.7033590, 1.8812103, and 1.7797979.
The native step 5 checkpoint saved successfully; resume is untested.
Receipt: `/mnt/local_store/isoexec-bringup/skyrl-mimo-five-step-r5/gate.json`.
W&B: https://wandb.ai/zander-jiang/isoexec-bringup/runs/po1u0t08.
Reproduction uses `tools/validation/run_skyrl_production.py` and the SkyRL-enabled
environment `/mnt/local_store/isoexec-build-clean/env.sh`. This bounded five-step
validation does not establish long-run training stability.
