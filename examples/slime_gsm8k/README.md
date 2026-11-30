# slime GSM8K, 50 steps: Native arm against IsoExec arm (Qwen3.8-27B, 8 GPUs)

This directory reproduces one comparison: the same slime GRPO run on GSM8K, once with stock slime and once
with IsoExec's models inside slime. Every value is aligned to the verl run `zander-jiang/qwen3_8_verl/js7yb5ba`.

State on 2026-11-19:

- The Native arm ran once on 8 x H200 (job 480239); its numbers are in section 9.
- The IsoExec arm has **never run on 27B on a GPU**. Only Qwen3.5-0.8B smokes ran (section 9).
- This comparison has not run on H100. The run scripts here are adapted from the ones that ran under Slurm
  with Apptainer and have not run on a GPU in this form. Section 12 lists what was checked and what was not.

State on 2026-11-29 (IsoExec `aee17946`):

- The sampled tokens' log probabilities come from IsoExec's logprob recipe in the engines and in the trainer
  (section 10, pitfall 2). On H200 the gate and a short run logged
  `train/rollout_train_logprobs_abs_diff_max` = 0 at every step: Qwen3.5-0.8B at trainer TP1 and at TP2 + SP,
  and Qwen3.8-27B on 4 GPUs at trainer TP4 + SP / PP1 with 2 engines x TP2 (section 9).
- That 27B job is the first run of the IsoExec arm on 27B on Tillicum. The 8-GPU layout of this directory
  (PP2, 4 engines) and the 50 steps have not run there. The engine memory values of `config.env` do not start
  on H200 (section 6).

## 0. Rules

1. Do not edit `native_args.sh`, `isoexec_args.sh`, `gsm8k_verl_reward.py`, `make_gsm8k_data.py` or the
   "Fixed" section of `config.env`. The comparison is defined by them. Machine paths and the engine memory
   settings live in the "This machine" section of `config.env`.
2. The IsoExec gate (step 5) must pass before the IsoExec 50 steps. Correctness is never traded for speed.
3. Every attempt gets a new `RUN_TAG`. Never delete or reuse an attempt directory. Never reuse a W&B run name.
4. Never pass `--wandb-key` or `--wandb-run-id` (section 8). Never print, read or copy the netrc file.
5. One slime run on the machine at a time (section 10, item 1).
6. No unattended retries. When a step fails: stop, keep the attempt directory, report what failed.
7. Ask before any change this file does not describe.

## 1. Terms

- **Native arm**: slime v0.4.0 as released: Megatron trainer + SGLang engines. IsoExec is not importable.
- **IsoExec arm**: slime with IsoExec's trainer model and SGLang engine model.
- In IsoExec's own code and comments, `native` means IsoExec's model (for example "the native trainer" in
  `isoexec_args.sh`). That is the opposite of the Native arm here.
- **Gate**: a 2-rollout run of the IsoExec arm that compares, bit for bit, the engines' full-vocabulary log
  probabilities and the sampled tokens' log probabilities they report with the trainer's, and every synced
  weight byte (`STAGE=gate`).
- **Attempt**: one execution of a run script; its files are in `ATTEMPTS/<arm>-<stage>-<RUN_TAG>/`.

## 2. Source and environments

| Use | Repository | Branch | Commit |
|---|---|---|---|
| IsoExec arm | `JiangJiaWei1103/IsoExec` (private; head of PR `zanderjiang/IsoExec#164`) | `feat/vibe-slime` | code at `aee17946987b8bea64be8c1e66c1eb84ebeec3d0`; later commits change only this directory |
| slime, IsoExec arm | `JiangJiaWei1103/slime` | `feat/gsm8k-e2e-metrics-vibe-slime` | `fa0d72b3824726bd237f72a5cc83809fc04af492` |
| slime, Native arm | `JiangJiaWei1103/slime` | `feat/gsm8k-e2e-metrics-v0.4.0` | `c599dc3443472e62105745a95f6b1be1c9fe3b35` |

slime has two branches because the Native arm must be the released v0.4.0 (it runs in the v0.4.0 image),
while IsoExec's hooks sit on a newer slime `main`; both branches carry the same six metric commits, so both
arms log the same keys. Native = tag `v0.4.0` (`0b0c277d`) + 6 commits. IsoExec = `feat/vibe-slime`
(`aaeaceda` = upstream `79aa41a8` + 5 hook commits) + the same 6 commits, cherry-picked without conflicts.

The run scripts refuse to start when a slime checkout is not exactly its commit, or when IsoExec differs from
`aee17946` anywhere outside this directory. `aee17946` is `6b1a6b74` plus one change: the sampled tokens' log
probabilities come from IsoExec's logprob recipe on both sides (pitfall 2 in section 10).

### 2.1 Native environment

- Image `slimerl/slime@sha256:18a84672ca67ddcf611528399c2cda2c2520b52c31c82256597c056af4ee6411`
  (Docker Hub tag `v0.4.0-cu130`).
- Mount the Native slime checkout over the image's `/root/slime`. The image installs slime from that path;
  without the mount the run uses stock v0.4.0 and logs none of the comparison keys. `first_contact.py` checks it.
- Nothing is installed. Observed in the reference run: torch 2.11.0+cu130, sglang 0.5.15.post1, megatron-core
  0.19.2+4b4acac9a (`/root/Megatron-LM`), transformer_engine 2.18.0, transformers 5.12.1, ray 2.59.0,
  triton 3.6.0, wandb 0.30.0, slime 0.4.0.

### 2.2 IsoExec environment

- Base image `novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron@sha256:41c779f16c141e9eb42259a848f0a1dea4a2e0da78173b5f5bb1d4547ce2e38a`
  (it has `uv` 0.9.4, `make`, `git` and `nvcc` 13.0).
- Build the environment inside that image, at the path it will be used from (`VENV` in `config.env` is
  `<root>/venv`):

```bash
cd "$ISOEXEC_SRC"
make setup-dev ISOEXEC_ROOT="$WORK/env/isoexec"          # creates $WORK/env/isoexec/venv
PY="$WORK/env/isoexec/venv/bin/python"
uv pip install --no-config --python "$PY" --no-deps sglang==0.5.23 sglang-kernel==0.4.10 \
  https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl
# What slime imports and the environment lacks, in a directory of its own (EXTRA_SITE); the venv is not touched:
uv pip install --no-config --python "$PY" --no-deps --target "$WORK/env/slime-extra" pylatexenc==2.11 straw-queue==0.1.8
```

- slime and IsoExec are not installed; the run script puts both checkouts on `PYTHONPATH`. No SGLang patch.
- No other installed version may change. Expected, as `first_contact.py` prints them: python 3.12.13, torch
  2.14.0+cu130, sglang 0.5.23, sglang-kernel 0.4.10, megatron-core 0.20.0+d476c21be, transformers 5.22.0,
  ray 2.57.0, triton 3.8.0, transformer_engine 2.19.0, torch_memory_saver 0.0.10, numpy 2.3.5, wandb 0.30.0.
  A different version is a reason to stop.
- The first GPU attempt compiles IsoExec's sm90 extensions into `CACHE_ROOT/isoexec/torch-extensions`
  (about 7.5 minutes with 8 parallel builds on the reference machine).
- The two environments differ on purpose (Native = slime's released stack, IsoExec = SGLang v0.5.23). Any time
  difference between the arms includes these version differences; say so in the report.

### 2.3 Starting a script inside an environment

The reference runs used Apptainer, which shares the host's network, IPC namespace and `/dev/shm` with the
container and starts from an empty environment. The Docker lines below are a translation of those invocations
and have not been executed; any runtime that gives the same conditions is fine. Mount `WORK` at the same path
inside and outside.

```bash
EX="$WORK/src/IsoExec/examples/slime_gsm8k"
# Native arm:
docker run --rm --gpus all --network host --ipc host -v "$WORK:$WORK" -v "$WORK/src/slime-native:/root/slime" \
  -e RUN_TAG=h100-a001 slimerl/slime@sha256:18a84672ca67ddcf611528399c2cda2c2520b52c31c82256597c056af4ee6411 \
  bash "$EX/run_native.sh"
# IsoExec arm (STAGE=gate or run):
docker run --rm --gpus all --network host --ipc host -v "$WORK:$WORK" -e RUN_TAG=h100-a002 -e STAGE=gate \
  novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron@sha256:41c779f16c141e9eb42259a848f0a1dea4a2e0da78173b5f5bb1d4547ce2e38a \
  bash "$EX/run_isoexec.sh"
```

Both scripts accept `LAUNCH_MODE=dry-run`: they run the input checks, print every command and start nothing.

## 3. Inputs

### 3.1 Model

`Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (`model_type` `qwen3_5`), loaded
by both arms from one directory without MTP:

```bash
"$VENV/bin/python" prepare_model.py Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0 "$WORK/models/Qwen3.8-27B" "$MODEL_VIEW"
```

It sets `text_config.mtp_num_hidden_layers = 0`, drops the `mtp.*` tensors and their index keys, and links
everything else. The index `total_size` is 55,562,855,904 bytes. The run scripts compare the SHA256 of the
view's `config.json`, `model.safetensors.index.json` and `chat_template.jinja` with `config.env`.

### 3.2 Data

```bash
"$VENV/bin/python" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("zhuzilin/gsm8k", repo_type="dataset", revision=sys.argv[1], local_dir=sys.argv[2])' \
  0cbd9f31d91ac21a7613dcbc7fef992adac459ae "$WORK/data/gsm8k"       # train.parquet, test.parquet
"$VENV/bin/python" make_gsm8k_data.py "$WORK/data/gsm8k" "$WORK/data/gsm8k-verl-format"
```

- Run it in the IsoExec environment (pyarrow 25.0.1): the output then has exactly the SHA256 in `config.env`
  (checked). The Native image's pyarrow 25.0.0 writes the same rows as different bytes, and the run scripts
  would refuse those files. Both arms read the same two files.
- Format (verl `examples/data_preprocess/gsm8k.py` at `6e7db963`): one user message, `question + " " +
  'Let's think step by step and output the final answer after "####".'`; label = the text after `#### ` in
  the answer, commas removed. 7,473 train rows, 1,319 test rows.
- There is no `--rollout-shuffle`: 50 rollouts x 64 prompts consume the first 3,200 train rows in file order.

### 3.3 Reward

`gsm8k_verl_reward.py`, a port of verl's stock GSM8K scorer (`method="strict"`): only the last 300 characters
of the response are searched, the answer is the last match of `#### <number>`, commas and `$` are removed, and
the reward is 1.0 when it equals the label string, else 0.0.

## 4. Configuration

The argv of each arm is `native_args.sh` / `isoexec_args.sh`; every line names where its value comes from.

Same in both arms:

| Item | Value |
|---|---|
| Run | 50 rollouts x 64 prompts x 5 samples = 320 samples a rollout; 2 optimizer steps a rollout (100 in all) |
| Sampling | temperature 1.0, response limit 1024 tokens, `enable_thinking=false`, seed 42 |
| Evaluation | before training and every 10 rollouts (6 in all): 1,319 test prompts, 1 sample, greedy (`--eval-top-k 1`) |
| Trainer | 8 GPUs: TP4 + SP, PP2, CP1; `--use-dynamic-batch-size --max-tokens-per-gpu 8192 --balance-data`; recompute full/uniform/1 |
| Engines | 4 SGLang engines x TP2 (`--rollout-num-gpus-per-engine 2`), colocated with the trainer |
| Loss | GRPO, `--calculate-per-token-loss`, KL loss `low_var_kl` coef 0.01 against the initial weights, eps-clip 0.2 / 3, no entropy term |
| Optimizer | Adam, lr 1e-6 constant, betas 0.9 / 0.999, weight decay 0.01, clip-grad 1.0, CPU offload |

The verl run used 4 GPUs (trainer TP4/PP1); the 8-GPU layout is the one deliberate difference from it.

Different between the arms (all of these belong in the report):

| Item | Native arm | IsoExec arm | Why |
|---|---|---|---|
| Entry | `ray job submit ... python3 train.py` | `python -m isoexec.integrations.slime.train`, Ray through `RAY_ADDRESS` | how the IsoExec gate has always been started |
| Offload | colocate default: trainer and engines offload in turn | `--no-offload-train --no-offload-rollout` | the IsoExec actor has only run without offload |
| `--sglang-mem-fraction-static` | 0.75 | 0.55 (run), 0.40 (gate) | trainer and engines both stay on every GPU |
| Mamba radix cache | `extra_buffer` | off | turning it on needs a registration hook the slime fork lacks |
| `--sglang-max-running-requests` | unset | 336 | must be pinned: it sizes the engine's GDN state pools |
| `--sglang-context-length` | unset | 8192 | 2 x 8192 = 16384 = the `max_prefill_tokens` Native resolved |
| Overlap scheduler | SGLang default (on) | `--isoexec-overlap` (on) | same as Native |
| Pipeline split of 64 layers | 34 / 30 | 32 / 32 | IsoExec's model does not read `--decoder-last-pipeline-num-layers` |
| Set by `prepare_args` (`isoexec/integrations/slime/config.py`) | page size 1, flashinfer sampling, chunked prefill 8192 | page size 16, `pytorch` sampling backend, chunked prefill off, `force_recompute_log_probs`, `flush_cache_interval = 1` | not changeable from the argv |
| Software | section 2.1 | section 2.2 | |

Not different: the trainer input. Both arms train on slime's `get_batch` output (a micro-batch's samples in
one `[1, T]` stream, `PackedSeqParams(qkv_format="thd")`, tail padded to a multiple of 512).

`prepare_args` also refuses settings the IsoExec arm cannot honor (for example `--use-rollout-logprobs`, top-p
or top-k sampling, `--load` or `--ref-load` different from `--hf-checkpoint`); the list is its `_refuse` calls.

## 5. Procedure

Run the steps in order. `EX` is this directory.

1. **Checkouts and config.** Clone the three branches of section 2 (the Native slime checkout where it can be
   mounted over `/root/slime`), then edit the "This machine" section of `config.env`.
2. **Environments** (section 2) and **inputs** (section 3). Put the W&B netrc file at `NETRC_FILE`, mode 600;
   a human does this.
3. **Dry-run** both scripts (`LAUNCH_MODE=dry-run`). They must print `inputs ok` and the commands.
4. **Native arm, 50 steps**: `RUN_TAG=<tag> bash run_native.sh` in the Native environment. Needed on this
   machine before any speed statement (section 9: the reference timings are H200 numbers). Exit code 0 and
   the values of section 7. The reference run took 1 h 25 min.
5. **IsoExec gate**: `RUN_TAG=<tag> STAGE=gate bash run_isoexec.sh`. It passes only when the script exits 0
   and prints `GATE_VERDICT=PASS`; the verdict with every count is `gate-verdict.json`. `gate_verify.py`
   requires, with the entry's exit code 0:
   - three `weights_sync<N>.json`: every rank of every engine compared all applied bytes, the 4 engines report
     one weight version, and the syncs follow 0, 2 and 2 optimizer steps;
   - `full_logprob_rollout0.json` and `...1.json` with status `PASS` (the engines' full-vocabulary rows equal
     the trainer's bit for bit), each from the weight version of its sync;
   - `optimizer_step<S>.rank<R>.json` for 2 steps x 8 ranks: no nonfinite gradient, parameters changed;
   - `reference_rollout0.json`: before the first update the reference pass equals the actor pass
     (`different == 0`);
   - `sampled_logprob_rollout0.json` and `...1.json` with `different == 0` (the log probability every engine
     reported for a sampled token equals the trainer's bit for bit), and every
     `train/rollout_train_logprobs_abs_diff_max` slime logged equal to 0.
   The gate is slow by design (about 135 generated tokens/s on 0.8B) and is stopped after
   `GATE_TIMEOUT_SECONDS`. Record the peak memory of every GPU during it (section 6).
6. **IsoExec arm, 50 steps**: `RUN_TAG=<tag> STAGE=run bash run_isoexec.sh`, only after step 5 passed. Watch
   the first rollouts against section 7.
7. **Negative checks**: `STAGE=gate GATE_FAULT=flip_full_logprob_bit` and `STAGE=gate
   GATE_FAULT=corrupt_applied_weight`. Each passes (exit 0) only when the entry fails with that fault's
   refusal. Other faults: `drop_weight`, `nonfinite_grad`, `stop_mid_round`.
8. **Report** (section 11).

Each attempt directory holds `provenance/` (argv, environment, commits, hashes, first contact), `records/`
(every metric row as JSONL), `train.log`, `ray-logs/`, and for the gate `gate/` and `gate-verdict.json`.

## 6. GPU memory on this machine

- The reference machine's GPUs report 150,123,511,808 bytes each. The Native value 0.75 ran there. The IsoExec
  values in `config.env` (0.55, 0.40, 336 requests, no offload) were planned for that size and have not run
  on 27B anywhere, so the gate is their first measurement.
- In the IsoExec arm every GPU holds, at the same time, half of one engine's weights with its pools
  (`--sglang-mem-fraction-static` of the GPU) and the trainer's share.
- `ENGINE_MEM_FRACTION` and `GATE_ENGINE_MEM_FRACTION` may be changed for this machine; they size the engine's
  static pool and do not change any argument of the model. Record the values used and report them.
- `ENGINE_MAX_RUNNING_REQUESTS` below 330 cannot serve one evaluation (1319 / 4 requests reach an engine at
  once); ask before lowering it.
- Measured on H200 with 27B (job 541456, 2026-11-29; an engine rank is one GPU of a TP2 engine, as in the
  8-GPU layout). SGLang's numbers are GiB: 138.16 free before the engine loads, 112.85 after (25.31 of
  weights). The GDN state takes 160,432,902 bytes per request row on a rank (28,396,623,552 bytes for 177 rows,
  25,829,697,216 for 161). With `--sglang-mem-fraction-static 0.40`:
  - 336 requests: the engine refuses to start (`Loaded weights leave no GPU memory for the KV cache`);
  - 176 requests: it starts with 114,848 KV tokens; 160 requests: 193,184 KV tokens.
  Computed from these numbers, not run: 337 rows need 50.4 GiB, so with 336 requests the KV cache is empty at
  a fraction of 0.548 and gets about 0.3 GiB (about 10,000 tokens) at 0.55. Choose the two values together.
- Not to be changed without asking: the parallelism layout, the number of engines, the offload flags,
  `--max-tokens-per-gpu`, the batch sizes, and the Native arm's 0.75. If the Native arm or the IsoExec arm
  does not fit on this machine with these, stop and report the out-of-memory message and the per-GPU memory.

## 7. What to check during the 50 steps

Read the values from W&B or from `records/records-*.jsonl`. Outside a range: stop the run and report.

| When | Key | Expected | Origin |
|---|---|---|---|
| before training | `eval/gsm8k` | in [0.64, 0.72] | verl and Native both 0.6808 |
| rollout 1 | `rollout/raw_reward` | in [0.48, 0.78] | verl 0.634, Native 0.625 |
| rollouts 3 to 5 | mean `rollout/raw_reward` | >= 0.85 | verl 0.917, Native 0.916 |
| from rollout 6 | `rollout/raw_reward` | each >= 0.8, mean of the last 5 >= 0.88 | verl minimum 0.894 |
| evaluations 2 to 6 | `eval/gsm8k` | second >= 0.92; later >= 0.93 and no drop above 0.03 | verl 0.9575 to 0.9674 |
| every rollout | `rollout/response_len/mean` | in [250, 550] | verl 313 to 412 |
| every step | loss, `train/grad_norm`, `train/kl_loss` | finite; from rollout 2 grad norm <= 5.0, KL loss <= 0.1 | verl grad norm <= 0.91, KL loss <= 0.0134 |
| every rollout | `perf/successful_updates` | 2 x the rollout number | 2 steps a rollout |
| IsoExec arm only | `train/rollout_train_logprobs_abs_diff_max` | 0 | from IsoExec `aee17946` both values come from one logprob recipe (section 10, pitfall 2); 0 in the checks of section 9. Before `aee17946`: 9.5e-07 in the 0.8B gate. Native logs 0.25 to 4.09 |

Speed, IsoExec arm: compare rollouts 2 to 5 (median `perf/engine_generation_tokens_per_sec` and
`perf/e2e_step_time`) with the Native run on the same machine. Wil's rule: when the throughput is far worse at
the start, stop the run, free the GPUs and profile; he gave no number. The number planned for the reference
machine was Claude's: generation below 0.70 x Native's, or a step above 1.5 x Native's.

## 8. W&B

1. Entity `zander-jiang`, project `qwen3_8_slime`; the verl run to compare with is
   `zander-jiang/qwen3_8_verl/js7yb5ba`. The Native reference run is `runs/2tawytww`.
2. Never `--wandb-key`: slime uploads all of its arguments as the run config, and the key would be in it. The
   scripts give W&B only `NETRC=<path>`.
3. Never `--wandb-run-id`, and a new name for every attempt: the name is `<prefix>-<RUN_TAG>`, also passed as
   `--wandb-group` with `--disable-wandb-random-suffix`. `wandb_name_check.py` refuses a name the project
   already has (a read-only query).
4. The gate does not log to W&B.
5. The keys of the comparison exist only on the two slime branches of section 2: `perf/e2e_step_time`,
   `perf/successful_updates`, `perf/actor_train_time`, `perf/trainer_tokens`,
   `perf/trainer_tokens_per_gpu_per_sec`, `perf/trainer_gpu_count`, `perf/engine_generation_tokens_per_sec`,
   `eval/e2e_eval_time`, `eval/successful_updates`,
   `train/rollout_train_logprobs_abs_diff_{max,mean,min,std,count}`.
6. x axes: `rollout/step`, `train/step`, `eval/step`. The evaluation before training and the one after rollout
   0 can share an `eval/step`; `eval/successful_updates` tells them apart.
7. `rollout/truncated_ratio` exists in the Native arm only (the IsoExec arm's slime does not log it).
8. slime writes one run from several processes (W&B shared mode); `--wandb-mode online` needs `api.wandb.ai`.

## 9. Reference results

Native arm, 8 x H200, job 480239 (2026-11-15), 1 h 25 min, 50 rollouts, 100 optimizer steps:

| `eval/gsm8k` after N rollouts | 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| slime Native | 0.6808 | 0.9560 | 0.9636 | 0.9621 | 0.9682 | 0.9644 |
| verl `js7yb5ba` | 0.6808 | 0.9575 | 0.9560 | 0.9629 | 0.9651 | 0.9674 |

- `rollout/raw_reward`: rollout 1 0.625; rollouts 3 to 5 mean 0.916; rollouts 6 to 50 mean 0.947, minimum 0.878.
- `perf/e2e_step_time`: first rollout 270 s; rollouts 2 to 5 median 114.3 s; rollouts 7 to 50 median 76.7 s
  (generation about 16 s, training 52 to 57 s, weight sync 6 to 10 s).
- Generation, 4 engines together: rollouts 2 to 5 median 8,192 tokens/s; rollouts 7 to 50 median 7,655.
- These timings are H200 numbers. Reward and accuracy do not depend on the GPU model; timings do, so a speed
  comparison needs the Native arm rerun on the same machine.

IsoExec arm at `6b1a6b74`: 0.8B smokes only (gate at TP1/PP1, at PP2 and at TP2+SP; 4 rollouts in run mode). In
the 0.8B gate the full-vocabulary comparison passed at the initial weights (6,814 rows) and after 2 optimizer
steps (11,481 rows), the reference pass differed in 0 of 6,814 rows, and all 3 syncs compared every applied
byte. In that gate `train/rollout_train_logprobs_abs_diff_max` was 9.5367431640625e-07 (job 484317).

IsoExec arm at `aee17946`, sampled tokens' log probabilities, engine against trainer (H200, 2026-11-29). Each
job ran the gate (`STAGE=gate`: 2 rollouts of 20 samples) and then run mode without the gate's flags
(4 rollouts of 16 prompts x 5 samples, evaluation on, W&B offline). "Elements" is `log_prob_elements` of
`sampled_logprob_rollout<N>.json`: the sampled tokens, counted once per trainer TP rank.

| Job | Model and layout | Stage | Elements per rollout | Different | `train/rollout_train_logprobs_abs_diff_max` |
|---|---|---|---|---|---|
| 541320 | Qwen3.5-0.8B, 1 GPU, trainer TP1, 1 engine | gate | 4,930 / 10,016 | 0 | 0 at both steps |
| 541320 | same | run | 44,264 / 47,569 / 38,548 / 39,787 | 0 | 0 at all 8 steps |
| 541459 | Qwen3.5-0.8B, 2 GPUs, trainer TP2 + SP, 1 engine x TP2 | gate | 15,592 / 22,148 | 0 | 0 at both steps |
| 541459 | same | run | 84,062 / 94,804 / 91,046 / 79,030 | 0 | 0 at all 8 steps |

| 541456 | Qwen3.8-27B, 4 GPUs, trainer TP4 + SP / PP1, 2 engines x TP2 | gate | 22,552 / 25,088 | 0 | 0 at both steps |
| 541456 | same | run: 3 rollouts of 64 prompts x 5 samples | 496,580 / 482,988 / 494,108 | 0 | 0 at all 6 steps |

In the three gates the full-vocabulary comparison also passed (TP1: 4,930 and 10,016 rows; TP2: 7,796 and
11,074 rows; 27B at TP4: 5,638 and 6,272 rows), and `train/rollout_train_logprobs_abs_diff_mean` was 0 at
every step as well.

The 27B job (g021, 41 min, IsoExec `aee17946`, slime `fa0d72b3`) used this directory's argv with four
differences: `--pipeline-model-parallel-size 1` without `--decoder-last-pipeline-num-layers`,
`--actor-num-gpus-per-node 4`, `--sglang-mem-fraction-static 0.40` in both stages, and
`--sglang-max-running-requests` 176 (gate) and 160 (run); see section 6. Its first attempt, with 336
requests, stopped at engine start-up. In run mode it logged `eval/gsm8k` 0.6861 before training,
`rollout/raw_reward` 0.616 / 0.972 / 0.922, `rollout/response_len/mean` 388 / 377 / 386, `train/grad_norm`
0.986 falling to 0.138, and `train/kl_loss` at most 0.0076. Peak memory of a GPU (`nvidia-smi`, sampled every
15 s): 114.5 GiB in the gate and 117.8 GiB in run mode, of 140.4 GiB.

## 10. Known pitfalls

1. Two slime runs on one machine disturb each other: Ray's fixed ports collide, and slime gives engines the
   first free port from 15000, so one run's trainer can send a weight update to the other run's engine (seen:
   `cuIpcOpenMemHandle` returned `CUDA_ERROR_INVALID_VALUE`).
2. Before IsoExec `aee17946`, `train/rollout_train_logprobs_abs_diff_max` was about 1e-6 in the IsoExec arm
   although the full-vocabulary rows were bit-identical: SGLang reported the sampled token's log probability
   as `log(softmax(logits))`, and slime's loss recomputed it with its own vocab-parallel formula. Neither was
   the recipe the gate compares. From `aee17946` both values come from IsoExec's logprob recipe (SGLang itself
   is still unpatched: the engine's sampler is bound at start-up), the key must be exactly 0, and the actor
   writes `gate/sampled_logprob_rollout<N>.json` for every rollout in both stages. A value other than 0 is a
   divergence between engine and trainer: stop and report.
3. Rewards are written by the trainer's process about 85 s after the rollout's own record; a rollout without a
   reward for that long is not an error.
4. Behind a proxy the scripts' `no_proxy` matters: without it Ray's and the engines' local connections go to
   the proxy.
5. `RUN_TAG` is limited to 24 characters because Ray's socket paths under `/tmp/ray-<RUN_TAG>` have a length
   limit.

## 11. Report

One row per attempt: arm, stage, `RUN_TAG`, exit code, W&B run, machine and GPU model. For the 50-step runs:
the six `eval/gsm8k` values, the reward and timing statistics of section 9 for both arms on this machine, and
every difference between the arms (the table of section 4, section 2's versions, the memory values used,
pitfall 2). State that the thresholds marked "chosen by Claude" in section 7 were not set by Wil.

## 12. What was checked, and what was not

Checked on 2026-11-19:

- The three source trees the reference runs used are, file for file, the three commits of section 2 (git blob
  hash of every file; the Native run's and the 0.8B smoke's first-contact records show the imports came from
  those trees).
- With stub `python`, `ray` and `git` executables, `run_native.sh` and `run_isoexec.sh` (gate, run, fault)
  issue the same commands as the scripts of the reference runs: identical argv (167 / 157 / 176 arguments),
  Ray start command, `gate_verify.py` arguments and environment at the training entry. The differences are
  the arguments of `first_contact.py`, the order of the `no_proxy` entries, and the absent Slurm variables.
- `make_gsm8k_data.py` reproduces the SHA256 of the reference data files under pyarrow 25.0.1.
- `first_contact.py` passes for both arms on CPU in the two images.
- The commit checks accept and refuse as intended with the images' git (2.34.1 and 2.43.0).

Not checked:

- The IsoExec arm on 27B in this directory's layout (8 GPUs, PP2, 4 engines): gate, 50 steps, memory,
  throughput. The 27B job of section 9 ran on 4 GPUs at PP1, 3 rollouts, started by Slurm launchers that hold
  the same argv, not by `run_isoexec.sh`.
- Anything of this comparison on H100. With these commits the gate has only passed on H200 and on 0.8B; it
  has to pass on this machine.
- The Docker lines of section 2.3, and the scripts' real (not dry-run) path in this form on a GPU machine.
- `prepare_model.py` as a file of its own (its body is the code that built the view in use).
- An environment built at `6b1a6b74`: the reference one was built at `8226b6f9`; between the two commits
  `pyproject.toml` differs by one package-data line and the environment definition is unchanged.
- The commit check on a checkout owned by another user (the case its `safe.directory` file exists for).

## 13. Prompt for a coding agent

```text
Run the slime GSM8K comparison of IsoExec's examples/slime_gsm8k (PR zanderjiang/IsoExec#164, branch
feat/vibe-slime) on this 8-GPU machine.

1. Read examples/slime_gsm8k/README.md first and follow its section 5 in order. Its section 0 rules are binding.
2. I create the W&B netrc file and do every login myself. Never read, print or copy a credential.
3. Edit only the "This machine" section of config.env. Never edit the argument files, the reward, the data
   script or the "Fixed" section.
4. Before the first GPU attempt run both scripts with LAUNCH_MODE=dry-run and show me the output.
5. Order: Native 50 steps, IsoExec gate, IsoExec 50 steps (only after the gate printed GATE_VERDICT=PASS and
   exited 0), then the two negative checks. One slime run at a time.
6. During each 50-step run check the keys of section 7 after the first evaluation and after rollouts 1, 5 and
   10. Outside a range, or out of memory: stop, keep the attempt directory, report. No retries without me.
7. Record per-GPU peak memory during the IsoExec gate and the first rollouts of each 50-step run.
8. Finish with the report of section 11.
```
