# File: native_args.sh. Sourced by run_native.sh, not executed: defines ARGS, the argv of the Native arm (slime
# v0.4.0 as released + the metric commits). The values are aligned to the verl run zander-jiang/qwen3_8_verl/js7yb5ba
# and ran unchanged in Native job 480239 (8 x H200). Do not edit: the comparison is defined by these values.
#
# Each line names where the value comes from:
#   [verl]    the verl run's config
#   [recipe]  slime v0.4.0 scripts/run-qwen3.5-27B.sh / scripts/models/qwen3.5-27B.sh
#   [8gpu]    the 8-GPU layout of this comparison: trainer TP4/PP2/SP, 4 engines x TP2 (the verl run used 4 GPUs)
#   [slime]   needed by slime to express the setting; the file:line is in v0.4.0
#
# Required variables: SLIME_ROOT (the slime tree), MODEL_VIEW, TRAIN_FILE, TEST_FILE, ATTEMPT_DIR, WANDB_GROUP,
# WANDB_ENTITY, WANDB_PROJECT. gsm8k_verl_reward.py must be importable (PYTHONPATH of the Ray job).
: "${SLIME_ROOT:?}" "${MODEL_VIEW:?}" "${TRAIN_FILE:?}" "${TEST_FILE:?}" "${ATTEMPT_DIR:?}" "${WANDB_GROUP:?}" "${WANDB_ENTITY:?}" "${WANDB_PROJECT:?}"

source "$SLIME_ROOT/scripts/models/qwen3.5-27B.sh"   # MODEL_ARGS [recipe], unchanged

CKPT_ARGS=(
   --hf-checkpoint "$MODEL_VIEW"                     # [recipe] --hf-checkpoint; Qwen3.8-27B no-MTP view
   --load "$MODEL_VIEW"                              # [slime] W0 read from HF weights (checkpoint.py:174-180)
   --ref-load "$MODEL_VIEW"                          # [verl] use_kl_loss=true needs a reference = W0 (actor.py:133-134)
)                                                    # no --save / --save-interval: [verl] trainer.save_freq=-1

ROLLOUT_ARGS=(
   --prompt-data "$TRAIN_FILE"                # [verl] data.train_files (stock verl GSM8K prompt)
   --input-key messages
   --label-key label
   --apply-chat-template
   --apply-chat-template-kwargs '{"enable_thinking": false}'   # [verl] data.apply_chat_template_kwargs.enable_thinking=false
   --custom-rm-path gsm8k_verl_reward.gsm8k_reward             # [verl] stock GSM8K scorer ("#### <number>")
   --num-rollout 50                                  # [verl] trainer.total_training_steps=50
   --rollout-batch-size 64                           # [verl] data.train_batch_size=64
   --n-samples-per-prompt 5                          # [verl] actor_rollout_ref.rollout.n=5
   --num-steps-per-rollout 2                         # [verl] ppo_mini_batch_size=32 of 64 prompts, ppo_epochs=1
   --rollout-max-response-len 1024                   # [verl] data.max_response_length=1024
   --rollout-temperature 1.0                         # [verl] rollout.temperature=1 (top_p 1, top_k -1 are slime defaults)
   --balance-data                                    # [recipe]
)                                                    # no --rollout-shuffle: [verl] data.shuffle=false

EVAL_ARGS=(
   --eval-interval 10                                # [verl] trainer.test_freq=10 (and eval before training, slime default)
   --eval-prompt-data gsm8k "$TEST_FILE"   # [verl] data.val_files
   --n-samples-per-eval-prompt 1                     # [verl] val_kwargs.n=1
   --eval-max-response-len 1024                      # [verl] data.max_response_length=1024
   --eval-top-k 1                                    # [verl] val_kwargs.do_sample=false (greedy)
)

PERF_ARGS=(
   --tensor-model-parallel-size 4                    # [8gpu] = [recipe]
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --decoder-last-pipeline-num-layers 30
   --context-parallel-size 1                         # [8gpu]
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full                      # [recipe] = [verl] override_transformer_config
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size                          # [recipe]; verl uses fixed micro-batches of 4 sequences
   --calculate-per-token-loss                        # [recipe] ~ [verl] loss_agg_mode=token-mean
   --max-tokens-per-gpu 8192                         # [recipe]
)

GRPO_ARGS=(
   --advantage-estimator grpo                        # [verl] algorithm.adv_estimator=grpo (std normalization on in both)
   --use-kl-loss                                     # [verl] actor.use_kl_loss=true
   --kl-loss-coef 0.01                               # [verl] actor.kl_loss_coef=0.01
   --kl-loss-type low_var_kl                         # [verl] actor.kl_loss_type=low_var_kl
   --kl-coef 0.00                                    # [verl] algorithm.use_kl_in_reward=false
   --entropy-coef 0.00                               # [verl] actor.entropy_coeff=0
   --eps-clip 0.2                                    # [verl] actor.clip_ratio=0.2
   --eps-clip-c 3                                    # [verl] actor.clip_ratio_c=3
)

OPTIMIZER_ARGS=(
   --optimizer adam                                  # [verl] optim.optimizer=adam
   --lr 1e-6                                         # [verl] optim.lr=1e-06
   --lr-decay-style constant                         # [verl] optim.lr_decay_style=constant
   --weight-decay 0.01                               # [verl] optim.weight_decay=0.01
   --adam-beta1 0.9                                  # [verl] optim.betas=[0.9, 0.999]
   --adam-beta2 0.999
   --clip-grad 1.0                                   # [verl] optim.clip_grad=1 (also slime's default)
   --optimizer-cpu-offload                           # [recipe] = [verl] override_optimizer_config
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   --use-wandb
   --wandb-team "$WANDB_ENTITY"
   --wandb-project "$WANDB_PROJECT"
   --wandb-group "$WANDB_GROUP"                      # also the run name with the next flag (wandb_utils.py:45-50)
   --disable-wandb-random-suffix
   --wandb-mode online
   --wandb-dir "$ATTEMPT_DIR/wandb"
)                                                    # never --wandb-key and never --wandb-run-id

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2                   # [recipe] = [8gpu]: 4 engines x TP2
   --sglang-mem-fraction-static 0.75                 # [recipe]
   --sglang-mamba-radix-cache-strategy extra_buffer  # [recipe] value; the recipe's flag name
                                                     # --sglang-mamba-scheduler-strategy is a deprecated alias in SGLang v0.5.15.post1
)                                                    # no --sglang-speculative-*: [verl] mtp.enable=false

MISC_ARGS=(
   --attention-dropout 0.0                           # [recipe]
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

ARGS=(
   --actor-num-nodes 1                               # [8gpu]
   --actor-num-gpus-per-node 8
   --colocate
   --seed 42                                         # [verl] megatron.seed=42 / rollout.seed=42
   "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
   "${WANDB_ARGS[@]}" "${PERF_ARGS[@]}" "${EVAL_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}"
)
