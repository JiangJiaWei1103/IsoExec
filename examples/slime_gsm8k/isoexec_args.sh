# File: isoexec_args.sh. Sourced by run_isoexec.sh, not executed: defines ARGS, the argv of the IsoExec arm (slime
# feat/gsm8k-e2e-metrics-vibe-slime + IsoExec feat/vibe-slime, SGLang v0.5.23). Do not edit: the comparison is
# defined by these values. The two engine settings that depend on GPU memory come from config.env.
#
# Each line names where the value comes from:
#   [native]   identical to the Native arm's argv (native_args.sh)
#   [isoexec]  differs from the Native arm; the reason is on the line
#   [gate]     STAGE=gate only: the check that must pass before the 50 steps
#
# Required variables: SLIME_ROOT (the slime tree), MODEL_VIEW, TRAIN_FILE, TEST_FILE, ATTEMPT_DIR, STAGE
# (gate | run), GATE_DIR (receipts of the IsoExec actor), ENGINE_MAX_RUNNING_REQUESTS, ENGINE_MEM_FRACTION, and for
# STAGE=run WANDB_GROUP, WANDB_ENTITY, WANDB_PROJECT. gsm8k_verl_reward.py must be importable (PYTHONPATH).

: "${SLIME_ROOT:?}" "${MODEL_VIEW:?}" "${TRAIN_FILE:?}" "${TEST_FILE:?}" "${ATTEMPT_DIR:?}" "${STAGE:?}" "${GATE_DIR:?}"
: "${ENGINE_MAX_RUNNING_REQUESTS:?}" "${ENGINE_MEM_FRACTION:?}"
case "$STAGE" in gate | run) ;; *) echo "slime_args: unknown STAGE=$STAGE" >&2; return 64 ;; esac

# shellcheck disable=SC1091
source "$SLIME_ROOT/scripts/models/qwen3.5-27B.sh"   # [native] MODEL_ARGS, unchanged (slime's parser needs them)

CKPT_ARGS=(
   --hf-checkpoint "$MODEL_VIEW"                     # [native] the native trainer loads these HF weights itself
   --load "$MODEL_VIEW"                              # [native] accepted because it names the HF checkpoint
   --ref-load "$MODEL_VIEW"                          # [native] the reference of the KL loss = W0
)

ROLLOUT_ARGS=(
   --prompt-data "$TRAIN_FILE"                       # [native]
   --input-key messages
   --label-key label
   --apply-chat-template
   --apply-chat-template-kwargs '{"enable_thinking": false}'   # [native]
   --custom-rm-path gsm8k_verl_reward.gsm8k_reward             # [native]
   --num-steps-per-rollout 2                         # [native]
   --n-samples-per-prompt 5                          # [native]
   --rollout-max-response-len 1024                   # [native]
   --rollout-temperature 1.0                         # [native]
   --balance-data                                    # [native]
)
if [[ "$STAGE" == run ]]; then
  ROLLOUT_ARGS+=(
   --num-rollout 50                                  # [native]
   --rollout-batch-size 64                           # [native]
  )
else
  ROLLOUT_ARGS+=(
   --num-rollout 2                                   # [gate] rollout 0 trains its two steps, rollout 1 only compares
   --rollout-batch-size 4                            # [gate] 20 samples: about 8 GB of full-vocabulary rows a rollout
  )
fi

EVAL_ARGS=()
if [[ "$STAGE" == run ]]; then
  EVAL_ARGS=(
   --eval-interval 10                                # [native]
   --eval-prompt-data gsm8k "$TEST_FILE"             # [native]
   --n-samples-per-eval-prompt 1                     # [native]
   --eval-max-response-len 1024                      # [native]
   --eval-top-k 1                                    # [native]
  )
fi

PERF_ARGS=(
   --tensor-model-parallel-size 4                    # [native]
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --decoder-last-pipeline-num-layers 30             # [native] not read by the native model: 64 layers split 32/32 (memory only)
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full                      # [native]
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size                          # [native]
   --calculate-per-token-loss                        # [native] honored by the native trainer from IsoExec 3526eff9
   --max-tokens-per-gpu 8192                         # [native]
)

GRPO_ARGS=(
   --advantage-estimator grpo                        # [native]
   --use-kl-loss                                     # [native] the reference model: IsoExec 6b1a6b74
   --kl-loss-coef 0.01
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-c 3
)

OPTIMIZER_ARGS=(
   --optimizer adam                                  # [native]
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --clip-grad 1.0
   --optimizer-cpu-offload                           # [native]
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=()
if [[ "$STAGE" == run ]]; then
  : "${WANDB_GROUP:?}" "${WANDB_ENTITY:?}" "${WANDB_PROJECT:?}"
  WANDB_ARGS=(
   --use-wandb                                       # [native]
   --wandb-team "$WANDB_ENTITY"
   --wandb-project "$WANDB_PROJECT"
   --wandb-group "$WANDB_GROUP"
   --disable-wandb-random-suffix
   --wandb-mode online
   --wandb-dir "$ATTEMPT_DIR/wandb"
  )                                                  # never --wandb-key and never --wandb-run-id
fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2                   # [native] 4 engines x TP2
   --sglang-max-running-requests "$ENGINE_MAX_RUNNING_REQUESTS"   # [isoexec] must be pinned: it sizes the engine's GDN state pools
   --sglang-context-length 8192                      # [isoexec] capture bound 2 x 8192 = 16384 = Native's resolved max_prefill_tokens
   --sglang-mem-fraction-static "$ENGINE_MEM_FRACTION"   # [isoexec] below Native's 0.75: trainer and engines both stay on the GPUs
)                                                    # no --sglang-mamba-radix-cache-strategy: [isoexec] the radix cache stays off

MISC_ARGS=(
   --attention-dropout 0.0                           # [native]
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

ISOEXEC_ARGS=(
   --no-offload-train                                # [isoexec] the IsoExec actor has only run without offload
   --no-offload-rollout
   --isoexec-model-package isoexec.models.qwen3_5
   --isoexec-gate-dir "$GATE_DIR"
   --isoexec-overlap                                 # [isoexec] = SGLang's own default, which the Native engines ran with
)
if [[ "$STAGE" == gate ]]; then
  ISOEXEC_ARGS+=(
   --isoexec-full-logprobs                           # [gate] engine rows against the trainer's, every vocabulary entry
   --isoexec-verify-weights                          # [gate] every sync compares the applied bytes
   --isoexec-max-optimizer-steps 2                   # [gate] the two steps of rollout 0
  )
  if [[ -n "${GATE_FAULT:-}" ]]; then ISOEXEC_ARGS+=(--isoexec-fault "$GATE_FAULT"); fi   # [gate] a negative check
fi

ARGS=(
   --actor-num-nodes 1                               # [native]
   --actor-num-gpus-per-node 8
   --colocate
   --seed 42                                         # [native]
   "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
   "${WANDB_ARGS[@]}" "${PERF_ARGS[@]}" "${EVAL_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "${ISOEXEC_ARGS[@]}"
)
