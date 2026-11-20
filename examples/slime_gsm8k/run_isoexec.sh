#!/usr/bin/env bash
# File: run_isoexec.sh. One attempt of the IsoExec arm: slime feat/gsm8k-e2e-metrics-vibe-slime with IsoExec's
# trainer model and SGLang engine model. Start it INSIDE the IsoExec environment (README 2.2), from a clean shell.
#   RUN_TAG=<new tag> STAGE=gate bash run_isoexec.sh                      the check that must pass before the 50 steps
#   RUN_TAG=<new tag> STAGE=run  bash run_isoexec.sh                      the 50 steps
#   RUN_TAG=<new tag> STAGE=gate GATE_FAULT=<fault> bash run_isoexec.sh   negative check: passes when the gate refuses
# LAUNCH_MODE=dry-run prints every command and starts nothing.
# Order:
#   1. inputs: source commits, data and model-view hashes against config.env; written to ATTEMPT_DIR/provenance/
#   2. first contact: GPUs visible, the stack imports from the pinned source trees
#   3. STAGE=run: refuse to start when the W&B project already has a run with this attempt's name (read-only query)
#   4. the full argv, from isoexec_args.sh alone, written to ATTEMPT_DIR/provenance/
#   5. a Ray head for this attempt, then the IsoExec entry (python -m isoexec.integrations.slime.train) from the
#      slime tree, in the foreground, connected through RAY_ADDRESS
#   6. STAGE=gate: gate_verify.py reads the receipts and its verdict is this script's exit code. With GATE_FAULT
#      set the attempt passes only when the entry failed with that fault's refusal.
#   7. on any exit: stop this attempt's Ray processes (and only those) and copy their logs
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${RUN_TAG:?a tag no earlier attempt used, e.g. h100-a001}" "${STAGE:?gate or run}"
GATE_FAULT="${GATE_FAULT:-}"
# shellcheck disable=SC1091
source "$HERE/config.env"
ARM=isoexec
MODE="${LAUNCH_MODE:-run}"
PY="$VENV/bin/python"
say() { printf '[run_isoexec %s %s] %s\n' "$MODE" "$(date -u +%FT%TZ)" "$*"; }
die() { say "ERROR: $*" >&2; exit 4; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() { if [[ "$MODE" == dry-run ]]; then show "$@"; else "$@"; fi; }
case "$MODE" in run | dry-run) ;; *) die "unknown LAUNCH_MODE=$MODE" ;; esac
case "$STAGE" in gate | run) ;; *) die "unknown STAGE=$STAGE" ;; esac
[[ -z "$GATE_FAULT" || "$STAGE" == gate ]] || die "GATE_FAULT needs STAGE=gate"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9._-]{1,24}$ ]] || die "RUN_TAG must be 1 to 24 characters of A-Z a-z 0-9 . _ -"
ATTEMPT_DIR="$ATTEMPTS/isoexec-$STAGE${GATE_FAULT:+-$GATE_FAULT}-$RUN_TAG"
WANDB_NAME="$ISOEXEC_WANDB_NAME_PREFIX-$RUN_TAG"
CACHE="$CACHE_ROOT/isoexec"
[[ ! -e "$ATTEMPT_DIR" ]] || die "$ATTEMPT_DIR exists: every attempt gets a new RUN_TAG"
say "stage=$STAGE fault=${GATE_FAULT:-none} attempt=$ATTEMPT_DIR wandb_name=$WANDB_NAME"

# 1. Inputs. Every check reads files; none of them needs a GPU.
# git refuses a checkout owned by another user (a container's root over a host checkout); name the trees as safe.
GIT_SAFE="$(mktemp)"
trap 'rm -f "$GIT_SAFE"' EXIT
for tree in "$SLIME_ISOEXEC_SRC" "$ISOEXEC_SRC"; do
  printf '[safe]\n\tdirectory = %s\n\tdirectory = %s\n' "$tree" "$(readlink -f "$tree")" >> "$GIT_SAFE"
done
git_at() { GIT_CONFIG_GLOBAL="$GIT_SAFE" git -C "$1" "${@:2}"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
slime_commit="$(git_at "$SLIME_ISOEXEC_SRC" rev-parse HEAD)" || die "cannot read the commit of $SLIME_ISOEXEC_SRC"
[[ "$slime_commit" == "$SLIME_ISOEXEC_COMMIT" ]] || die "slime is at $slime_commit, expected $SLIME_ISOEXEC_COMMIT"
[[ -z "$(git_at "$SLIME_ISOEXEC_SRC" status --porcelain --untracked-files=no)" ]] || die "$SLIME_ISOEXEC_SRC has uncommitted changes"
isoexec_commit="$(git_at "$ISOEXEC_SRC" rev-parse HEAD)" || die "cannot read the commit of $ISOEXEC_SRC"
git_at "$ISOEXEC_SRC" diff --quiet "$ISOEXEC_COMMIT" HEAD -- . ':(exclude)examples/slime_gsm8k' ||
  die "IsoExec at $isoexec_commit differs from $ISOEXEC_COMMIT outside examples/slime_gsm8k"
[[ -z "$(git_at "$ISOEXEC_SRC" status --porcelain --untracked-files=no -- . ':(exclude)examples/slime_gsm8k')" ]] ||
  die "$ISOEXEC_SRC has uncommitted changes outside examples/slime_gsm8k"
rm -f "$GIT_SAFE"
trap - EXIT
train_sha="$(sha "$TRAIN_FILE")"
test_sha="$(sha "$TEST_FILE")"
[[ "$train_sha" == "$TRAIN_FILE_SHA256" ]] || die "train file sha256 is $train_sha (README 3.2)"
[[ "$test_sha" == "$TEST_FILE_SHA256" ]] || die "test file sha256 is $test_sha (README 3.2)"
[[ "$(sha "$MODEL_VIEW/config.json")" == "$MODEL_CONFIG_SHA256" ]] || die "model view config.json differs (README 3.1)"
[[ "$(sha "$MODEL_VIEW/model.safetensors.index.json")" == "$MODEL_INDEX_SHA256" ]] || die "model view index differs (README 3.1)"
[[ "$(sha "$MODEL_VIEW/chat_template.jinja")" == "$MODEL_CHAT_TEMPLATE_SHA256" ]] || die "chat_template.jinja differs (README 3.1)"
[[ -x "$PY" && -e "$VENV/bin/ray" ]] || die "the environment at $VENV has no python or no ray"
[[ -z "$EXTRA_SITE" || -d "$EXTRA_SITE" ]] || die "EXTRA_SITE $EXTRA_SITE is not a directory"
if [[ "$STAGE" == run ]]; then
  [[ -f "$NETRC_FILE" && "$(stat -c %a "$NETRC_FILE")" == 600 ]] || die "NETRC file missing or not mode 600 (its content is never read here)"
fi
run mkdir -p "$ATTEMPT_DIR"/records "$ATTEMPT_DIR"/wandb "$ATTEMPT_DIR"/provenance "$ATTEMPT_DIR"/home \
  "$ATTEMPT_DIR"/ray-logs "$ATTEMPT_DIR"/gate \
  "$CACHE"/hf "$CACHE"/triton "$CACHE"/torch-extensions "$CACHE"/inductor "$CACHE"/cuda "$CACHE"/cute "$CACHE"/xdg
if [[ "$MODE" != dry-run ]]; then
  {
    echo "utc=$(date -u +%FT%TZ)"
    echo "run_tag=$RUN_TAG"
    echo "arm=$ARM"
    echo "stage=$STAGE"
    echo "gate_fault=$GATE_FAULT"
    echo "wandb_entity=$WANDB_ENTITY"
    echo "wandb_project=$WANDB_PROJECT"
    echo "wandb_name=$WANDB_NAME"
    echo "venv=$VENV"
    echo "extra_site=$EXTRA_SITE"
    echo "isoexec_src=$ISOEXEC_SRC"
    echo "isoexec_commit=$isoexec_commit"
    echo "slime_src=$SLIME_ISOEXEC_SRC"
    echo "slime_src_commit=$slime_commit"
    echo "model_view=$MODEL_VIEW"
    echo "train_file=$TRAIN_FILE"
    echo "train_file_sha256=$train_sha"
    echo "test_file=$TEST_FILE"
    echo "test_file_sha256=$test_sha"
    echo "netrc_path=$NETRC_FILE"
    echo "cache=$CACHE"
  } > "$ATTEMPT_DIR/provenance/provenance.env"
  (cd "$HERE" && find . -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum) > "$ATTEMPT_DIR/provenance/example-files.sha256"
  cp "$HERE/config.env" "$HERE/isoexec_args.sh" "$ATTEMPT_DIR/provenance/"
fi
say "inputs ok: IsoExec $isoexec_commit, slime $slime_commit, train $train_sha, test $test_sha"

export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HOME="$ATTEMPT_DIR/home"                  # nothing is read from or written to the user's home
export HF_HOME="$CACHE/hf" TRITON_CACHE_DIR="$CACHE/triton" TORCH_EXTENSIONS_DIR="$CACHE/torch-extensions"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" CUDA_CACHE_PATH="$CACHE/cuda" CUTE_DSL_CACHE_DIR="$CACHE/cute"
export XDG_CACHE_HOME="$CACHE/xdg"
export SLIME_RECORD_DIR="$ATTEMPT_DIR/records" SLIME_RECORD_ARM="$ARM" SLIME_RECORD_ATTEMPT="$RUN_TAG"
# IsoExec first, then the slime tree (Ray actors import slime and its top-level train.py), then the reward module.
export PYTHONPATH="$ISOEXEC_SRC:$SLIME_ISOEXEC_SRC:$HERE${EXTRA_SITE:+:$EXTRA_SITE}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 RAY_USE_UVLOOP=0 SLIME_ACCELERATOR=auto SGLANG_LOAD_SNAPSHOT_USE_ZMQ=1
export GATE_DIR="$ATTEMPT_DIR/gate" STAGE GATE_FAULT ENGINE_MAX_RUNNING_REQUESTS
if [[ "$STAGE" == gate ]]; then export ENGINE_MEM_FRACTION="$GATE_ENGINE_MEM_FRACTION"; else export ENGINE_MEM_FRACTION; fi
if [[ "$STAGE" == run ]]; then
  export NETRC="$NETRC_FILE"                     # a path; W&B reads the credential itself
  export WANDB_DIR="$ATTEMPT_DIR/wandb"
fi

cd "$SLIME_ISOEXEC_SRC"

# 2. First contact.
run "$PY" "$HERE/first_contact.py" --arm isoexec --expect-gpus "$EXPECT_GPUS" --slime-root "$SLIME_ISOEXEC_SRC" \
  --isoexec-root "$ISOEXEC_SRC" --out "$ATTEMPT_DIR/provenance/first-contact.txt"

# 3. W&B: the run id is always new (slime's primary wandb.init passes no id); the name must be unused.
if [[ "$STAGE" == run ]]; then
  run env NETRC="$NETRC_FILE" "$PY" "$HERE/wandb_name_check.py" "$WANDB_ENTITY" "$WANDB_PROJECT" "$WANDB_NAME"
fi

# 4. The argv, from isoexec_args.sh alone.
export SLIME_ROOT="$SLIME_ISOEXEC_SRC" MODEL_VIEW TRAIN_FILE TEST_FILE ATTEMPT_DIR WANDB_ENTITY WANDB_PROJECT
export WANDB_GROUP="$WANDB_NAME" WANDB_NAME
# shellcheck disable=SC1091
source "$HERE/isoexec_args.sh"
ENTRY=("$PY" -m isoexec.integrations.slime.train)
if [[ "$MODE" != dry-run ]]; then
  { printf '%q ' "${ENTRY[@]}" "${ARGS[@]}"; printf '\n'; } > "$ATTEMPT_DIR/provenance/argv.txt"
  "$PY" -c 'import json, sys; json.dump(sys.argv[2:], open(sys.argv[1] + "/provenance/argv.json", "w"), indent=1)' \
    "$ATTEMPT_DIR" "${ENTRY[@]}" "${ARGS[@]}"
fi

# 5. Ray, for this attempt only.
RAY_TMPDIR="/tmp/ray-$RUN_TAG"                    # short: Ray's socket paths have a length limit
NODE_IP="$(hostname -I | awk '{print $1}')"
SOCKET_IFNAME="$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)"   # interface of the default route
SOCKET_IFNAME="${SOCKET_IFNAME:-lo}"
NVLINK_COUNT=$({ nvidia-smi topo -m 2>/dev/null || true; } | { grep -o 'NV[0-9][0-9]*' || true; } | wc -l)
export NCCL_NVLS_ENABLE=$(( NVLINK_COUNT > 0 ? 1 : 0 ))
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME" TP_SOCKET_IFNAME="$SOCKET_IFNAME" MASTER_ADDR="$NODE_IP"
export no_proxy="127.0.0.1,::1,localhost,0.0.0.0,${NODE_IP}${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
RAY_START=("$VENV/bin/ray" start --head --node-ip-address "$NODE_IP" --port "$ISOEXEC_RAY_PORT" --num-gpus "$EXPECT_GPUS"
  --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port="$ISOEXEC_RAY_DASHBOARD_PORT" --temp-dir "$RAY_TMPDIR")
if [[ "$MODE" != dry-run ]]; then
  env | grep -E '^(PYTHONPATH|CUDA_DEVICE_MAX_CONNECTIONS|RAY_USE_UVLOOP|SLIME_|SGLANG_|NCCL_NVLS_ENABLE|GLOO_SOCKET_IFNAME|TP_SOCKET_IFNAME|MASTER_ADDR|no_proxy|HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE|STAGE|GATE_|ENGINE_|WANDB_DIR|TORCH_EXTENSIONS_DIR|TRITON_CACHE_DIR|XDG_CACHE_HOME|CUDA_CACHE_PATH|CUTE_DSL_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR|HF_HOME|HOME)=' \
    | sort > "$ATTEMPT_DIR/provenance/job-environment.txt"   # NETRC is a path and WANDB_API_KEY is never set; neither is listed
fi

cleanup() {
  # 7. Only this attempt's Ray processes: the ones whose command line names RAY_TMPDIR.
  "$PY" "$HERE/ray_session_stop.py" "$RAY_TMPDIR" || true
  mkdir -p "$ATTEMPT_DIR/ray-logs"
  cp -r "$RAY_TMPDIR"/session_*/logs/. "$ATTEMPT_DIR/ray-logs/" 2>/dev/null || true
  case "$RAY_TMPDIR" in /tmp/ray-*) rm -rf -- "$RAY_TMPDIR" ;; esac   # this attempt's own
}

say "node_ip=$NODE_IP ifname=$SOCKET_IFNAME nvls=$NCCL_NVLS_ENABLE ray_tmp=$RAY_TMPDIR"
if [[ "$MODE" != dry-run ]]; then trap cleanup EXIT; fi
run "${RAY_START[@]}"
export RAY_ADDRESS="$NODE_IP:$ISOEXEC_RAY_PORT"
limit=()
if [[ "$STAGE" == gate ]]; then limit=(timeout --signal=TERM --kill-after=120 "$GATE_TIMEOUT_SECONDS"); fi
if [[ "$MODE" == dry-run ]]; then
  show "${limit[@]}" "${ENTRY[@]}" "${ARGS[@]}"
  [[ "$STAGE" == gate ]] && show "$PY" "$HERE/gate_verify.py" --gate-dir "$GATE_DIR" --fault "$GATE_FAULT"
  exit 0
fi
rc=0
"${limit[@]}" "${ENTRY[@]}" "${ARGS[@]}" 2>&1 | tee "$ATTEMPT_DIR/train.log" || rc=${PIPESTATUS[0]}
say "training entry exit code $rc"

# 6. The gate's verdict.
if [[ "$STAGE" == gate ]]; then
  verdict=0
  "$PY" "$HERE/gate_verify.py" --gate-dir "$GATE_DIR" --fault "$GATE_FAULT" --entry-exit-code "$rc" \
    --train-log "$ATTEMPT_DIR/train.log" --records "$ATTEMPT_DIR/records" --gpus "$EXPECT_GPUS" --engine-size 2 \
    --num-rollout 2 --optimizer-steps 2 --out "$ATTEMPT_DIR/gate-verdict.json" || verdict=$?
  say "gate verdict exit code $verdict (0 pass, 5 fail): $ATTEMPT_DIR/gate-verdict.json"
  exit "$verdict"
fi
exit "$rc"
