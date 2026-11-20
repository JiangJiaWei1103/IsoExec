#!/usr/bin/env bash
# File: run_native.sh. One attempt of the Native arm: slime v0.4.0 as released (Megatron trainer + SGLang engines)
# plus the metric commits, 50 steps. Start it INSIDE the slime v0.4.0 image (README 2.1), from a clean shell, with
# the checkout of slime feat/gsm8k-e2e-metrics-v0.4.0 mounted over /root/slime.
#   RUN_TAG=<new tag> bash run_native.sh
# LAUNCH_MODE=dry-run prints every command and starts nothing.
# Order:
#   1. inputs: source commit, data and model-view hashes against config.env; written to ATTEMPT_DIR/provenance/
#   2. first contact: GPUs visible, the stack imports, slime is imported from the mounted tree
#   3. refuse to start when the W&B project already has a run with this attempt's name (read-only query)
#   4. the full argv, from native_args.sh alone, written to ATTEMPT_DIR/provenance/
#   5. a Ray head for this attempt, then `ray job submit ... python3 train.py <argv>` in the foreground
#   6. on any exit: stop this attempt's Ray processes (and only those) and copy their logs
# Engines' resolved ServerArgs are written by slime itself (kind `engine` in ATTEMPT_DIR/records/) before the
# first evaluation, i.e. before any training step.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${RUN_TAG:?a tag no earlier attempt used, e.g. h100-a001}"
# shellcheck disable=SC1091
source "$HERE/config.env"
ARM=native
MODE="${LAUNCH_MODE:-run}"
SLIME_ROOT="$SLIME_NATIVE_SRC"
MEGATRON_ROOT=/root/Megatron-LM
say() { printf '[run_native %s %s] %s\n' "$MODE" "$(date -u +%FT%TZ)" "$*"; }
die() { say "ERROR: $*" >&2; exit 4; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() { if [[ "$MODE" == dry-run ]]; then show "$@"; else "$@"; fi; }
case "$MODE" in run | dry-run) ;; *) die "unknown LAUNCH_MODE=$MODE" ;; esac
[[ "$RUN_TAG" =~ ^[A-Za-z0-9._-]{1,24}$ ]] || die "RUN_TAG must be 1 to 24 characters of A-Z a-z 0-9 . _ -"
ATTEMPT_DIR="$ATTEMPTS/native-run-$RUN_TAG"
WANDB_NAME="$NATIVE_WANDB_NAME_PREFIX-$RUN_TAG"
CACHE="$CACHE_ROOT/native"
[[ ! -e "$ATTEMPT_DIR" ]] || die "$ATTEMPT_DIR exists: every attempt gets a new RUN_TAG"
say "attempt=$ATTEMPT_DIR wandb_name=$WANDB_NAME"

# 1. Inputs. Every check reads files; none of them needs a GPU.
# git refuses a checkout owned by another user (a container's root over a host checkout); name the trees as safe.
GIT_SAFE="$(mktemp)"
trap 'rm -f "$GIT_SAFE"' EXIT
for tree in "$SLIME_ROOT"; do
  printf '[safe]\n\tdirectory = %s\n\tdirectory = %s\n' "$tree" "$(readlink -f "$tree")" >> "$GIT_SAFE"
done
git_at() { GIT_CONFIG_GLOBAL="$GIT_SAFE" git -C "$1" "${@:2}"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
slime_commit="$(git_at "$SLIME_ROOT" rev-parse HEAD)" || die "cannot read the commit of $SLIME_ROOT"
[[ "$slime_commit" == "$SLIME_NATIVE_COMMIT" ]] || die "slime is at $slime_commit, expected $SLIME_NATIVE_COMMIT"
[[ -z "$(git_at "$SLIME_ROOT" status --porcelain --untracked-files=no)" ]] || die "$SLIME_ROOT has uncommitted changes"
rm -f "$GIT_SAFE"
trap - EXIT
train_sha="$(sha "$TRAIN_FILE")"
test_sha="$(sha "$TEST_FILE")"
[[ "$train_sha" == "$TRAIN_FILE_SHA256" ]] || die "train file sha256 is $train_sha (README 3.2)"
[[ "$test_sha" == "$TEST_FILE_SHA256" ]] || die "test file sha256 is $test_sha (README 3.2)"
[[ "$(sha "$MODEL_VIEW/config.json")" == "$MODEL_CONFIG_SHA256" ]] || die "model view config.json differs (README 3.1)"
[[ "$(sha "$MODEL_VIEW/model.safetensors.index.json")" == "$MODEL_INDEX_SHA256" ]] || die "model view index differs (README 3.1)"
[[ "$(sha "$MODEL_VIEW/chat_template.jinja")" == "$MODEL_CHAT_TEMPLATE_SHA256" ]] || die "chat_template.jinja differs (README 3.1)"
[[ -f "$NETRC_FILE" && "$(stat -c %a "$NETRC_FILE")" == 600 ]] || die "NETRC file missing or not mode 600 (its content is never read here)"
run mkdir -p "$ATTEMPT_DIR"/records "$ATTEMPT_DIR"/wandb "$ATTEMPT_DIR"/provenance "$ATTEMPT_DIR"/home \
  "$ATTEMPT_DIR"/ray-logs "$CACHE"/xdg "$CACHE"/triton "$CACHE"/inductor "$CACHE"/cuda
if [[ "$MODE" != dry-run ]]; then
  {
    echo "utc=$(date -u +%FT%TZ)"
    echo "run_tag=$RUN_TAG"
    echo "arm=$ARM"
    echo "wandb_entity=$WANDB_ENTITY"
    echo "wandb_project=$WANDB_PROJECT"
    echo "wandb_name=$WANDB_NAME"
    echo "slime_src=$SLIME_ROOT"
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
  cp "$HERE/config.env" "$HERE/native_args.sh" "$ATTEMPT_DIR/provenance/"
fi
say "inputs ok: slime $slime_commit, train $train_sha, test $test_sha"

export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HOME="$ATTEMPT_DIR/home"                  # nothing is read from or written to the user's home
export XDG_CACHE_HOME="$CACHE/xdg" TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"
export CUDA_CACHE_PATH="$CACHE/cuda"
export NETRC="$NETRC_FILE"                       # a path; W&B reads the credential itself
export WANDB_DIR="$ATTEMPT_DIR/wandb"
export SLIME_RECORD_DIR="$ATTEMPT_DIR/records" SLIME_RECORD_ARM="$ARM" SLIME_RECORD_ATTEMPT="$RUN_TAG"
export CUDA_DEVICE_MAX_CONNECTIONS=1             # Megatron requires it with TP on pre-Blackwell GPUs
export PYTHONPATH="$MEGATRON_ROOT:$HERE"         # Megatron as in the recipe; HERE for gsm8k_verl_reward

cd "$SLIME_ROOT"

# 2. First contact.
run python3 "$HERE/first_contact.py" --arm native --expect-gpus "$EXPECT_GPUS" --slime-root "$SLIME_ROOT" \
  --out "$ATTEMPT_DIR/provenance/first-contact.txt"

# 3. W&B: the run id is always new (slime's primary wandb.init passes no id); the name must be unused.
run python3 "$HERE/wandb_name_check.py" "$WANDB_ENTITY" "$WANDB_PROJECT" "$WANDB_NAME"

# 4. The argv, from native_args.sh alone.
export SLIME_ROOT MODEL_VIEW TRAIN_FILE TEST_FILE ATTEMPT_DIR WANDB_ENTITY WANDB_PROJECT
export WANDB_GROUP="$WANDB_NAME" WANDB_NAME
# shellcheck disable=SC1091
source "$HERE/native_args.sh"
ENTRY=(python3 train.py)
if [[ "$MODE" != dry-run ]]; then
  { printf '%q ' python3 train.py "${ARGS[@]}"; printf '\n'; } > "$ATTEMPT_DIR/provenance/argv.txt"
  python3 -c 'import json, sys; json.dump(sys.argv[1:], open(sys.argv[1] + "/provenance/argv.json", "w"), indent=1)' \
    "$ATTEMPT_DIR" python3 train.py "${ARGS[@]}"
fi

# 5. Ray, for this attempt only.
RAY_TMPDIR="/tmp/ray-$RUN_TAG"                    # short: Ray's socket paths have a length limit
NODE_IP="$(hostname -I | awk '{print $1}')"
SOCKET_IFNAME="$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)"   # interface of the default route
SOCKET_IFNAME="${SOCKET_IFNAME:-lo}"
NVLINK_COUNT=$({ nvidia-smi topo -m 2>/dev/null || true; } | { grep -o 'NV[0-9][0-9]*' || true; } | wc -l)
HAS_NVLINK=$(( NVLINK_COUNT > 0 ? 1 : 0 ))
RAY_START=(ray start --head --node-ip-address "$NODE_IP" --num-gpus "$EXPECT_GPUS" --disable-usage-stats
  --dashboard-host=127.0.0.1 --dashboard-port="$NATIVE_RAY_DASHBOARD_PORT" --temp-dir "$RAY_TMPDIR")
export no_proxy="127.0.0.1,::1,localhost,0.0.0.0,${NODE_IP}${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
RUNTIME_ENV_JSON="$(python3 -c 'import json, sys
keys = sys.argv[1::2]; values = sys.argv[2::2]
print(json.dumps({"env_vars": dict(zip(keys, values))}))' \
  no_proxy "$no_proxy" NO_PROXY "$no_proxy" \
  GLOO_SOCKET_IFNAME "$SOCKET_IFNAME" TP_SOCKET_IFNAME "$SOCKET_IFNAME" MASTER_ADDR "$NODE_IP" \
  PYTHONPATH "$PYTHONPATH" CUDA_DEVICE_MAX_CONNECTIONS 1 NCCL_NVLS_ENABLE "$HAS_NVLINK" \
  NETRC "$NETRC" WANDB_DIR "$WANDB_DIR" HF_HUB_OFFLINE 1 TRANSFORMERS_OFFLINE 1 PYTHONDONTWRITEBYTECODE 1 \
  SLIME_RECORD_DIR "$SLIME_RECORD_DIR" SLIME_RECORD_ARM "$SLIME_RECORD_ARM" SLIME_RECORD_ATTEMPT "$SLIME_RECORD_ATTEMPT")"
if [[ "$MODE" != dry-run ]]; then printf '%s\n' "$RUNTIME_ENV_JSON" > "$ATTEMPT_DIR/provenance/ray-runtime-env.json"; fi

cleanup() {
  # 6. Only this attempt's Ray processes: the ones whose command line names RAY_TMPDIR.
  python3 "$HERE/ray_session_stop.py" "$RAY_TMPDIR" || true
  mkdir -p "$ATTEMPT_DIR/ray-logs"
  cp -r "$RAY_TMPDIR"/session_*/logs/. "$ATTEMPT_DIR/ray-logs/" 2>/dev/null || true
  case "$RAY_TMPDIR" in /tmp/ray-*) rm -rf -- "$RAY_TMPDIR" ;; esac   # this attempt's own
}

say "node_ip=$NODE_IP ifname=$SOCKET_IFNAME nvlink=$HAS_NVLINK ray_tmp=$RAY_TMPDIR dashboard_port=$NATIVE_RAY_DASHBOARD_PORT"
if [[ "$MODE" != dry-run ]]; then trap cleanup EXIT; fi
run "${RAY_START[@]}"
# `ray job submit` talks to the dashboard; wait until it listens (at most 120 s).
run python3 -c 'import socket, sys, time
deadline = time.time() + 120
while True:
    try:
        socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=2).close()
        break
    except OSError:
        if time.time() > deadline:
            sys.exit("the Ray dashboard did not start listening")
        time.sleep(1)' "$NATIVE_RAY_DASHBOARD_PORT"
# `ray job submit` waits for the job and exits 1 when it failed (ray/dashboard/modules/job/cli.py:357-358, Ray 2.59.0).
SUBMIT=(ray job submit --address="http://127.0.0.1:${NATIVE_RAY_DASHBOARD_PORT}" --submission-id "slime-$RUN_TAG"
  --runtime-env-json="$RUNTIME_ENV_JSON" -- "${ENTRY[@]}" "${ARGS[@]}")
if [[ "$MODE" == dry-run ]]; then
  show "${SUBMIT[@]}"
  exit 0
fi
rc=0
"${SUBMIT[@]}" 2>&1 | tee "$ATTEMPT_DIR/train.log" || rc=${PIPESTATUS[0]}
say "training entry exit code $rc"
exit "$rc"
