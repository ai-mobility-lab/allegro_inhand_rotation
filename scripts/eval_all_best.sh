#!/usr/bin/env bash
# Evaluate every non-backup best.pth with a configurable pool of workers.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/eval_all_best.sh [--dry-run] [--obs-only] [--retry-from BATCH] [--num-envs N] [--num-processes N] [GPU_ID ...]

With no GPU IDs, use GPU 0: the observed USDRT build rejects cuda:1.
Explicit GPU IDs enable parallel workers; runtime failures get one retry on
GPU 0 after all workers finish. An unsupported GPU stops receiving new jobs.
--retry-from selects only incomplete jobs in an earlier batch.
--obs-only selects run names with an obs token (obs, obs0, obs2, obs4, etc.).
--num-envs defaults to 25; use a smaller value if memory is insufficient.
--num-processes sets the total concurrent evaluation limit (default: one per
selected GPU). Workers are assigned to GPUs round-robin; with GPU 0 alone,
--num-processes 2 runs two evaluations on GPU 0. Recovery retries stay serial.
GPU IDs are device indices passed to IsaacLab's --device cuda:N.
Run with CUDA_VISIBLE_DEVICES unset so CUDA and rendering indices agree.

Examples:
  bash scripts/eval_all_best.sh --dry-run
  bash scripts/eval_all_best.sh --num-processes 2
  bash scripts/eval_all_best.sh 0 1

Searches outputs/LeftAllegroHandDigitContactHora for best.pth, excluding
directories whose names contain "backup" (case-insensitive). Both stage1_nn
and stage2_nn checkpoints are evaluated with their saved object settings.
Every evaluation receives task.env.reset_height_threshold=0.590.

Results: outputs/evaluation/results/batch_<timestamp>_<pid>/stage<N>/<run>/
Logs:    outputs/evaluation/results/batch_<timestamp>_<pid>/logs/stage<N>/<run>.log
Existing results are preserved. Failed evaluations are logged; other jobs
continue. Fallback attempts are saved in retry_gpu0/ inside the new batch.
The script exits nonzero if any checkpoint still lacks a complete report.
EOF
}

DRY_RUN=0
OBS_ONLY=0
RETRY_FROM=
NUM_ENVS=25
NUM_PROCESSES=
GPUS=()
while (( $# )); do
  arg=$1
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --obs-only) OBS_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    --retry-from|--num-envs|--num-processes)
      if (( $# < 2 )); then
        printf 'Missing value for %s\n' "$arg" >&2
        exit 2
      fi
      case "$arg" in
        --retry-from) RETRY_FROM=$2 ;;
        --num-envs) NUM_ENVS=$2 ;;
        --num-processes)
          if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then
            printf 'Invalid process count: %s\n' "$2" >&2
            exit 2
          fi
          NUM_PROCESSES=$2
          ;;
      esac
      shift
      ;;
    *)
      if [[ ! $arg =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf 'Invalid GPU ID or option: %s\n' "$arg" >&2
        exit 2
      fi
      for gpu in "${GPUS[@]}"; do
        if [[ $gpu == "$arg" ]]; then
          printf 'Duplicate GPU ID: %s\n' "$arg" >&2
          exit 2
        fi
      done
      GPUS+=("$arg")
      ;;
  esac
  shift
done
if [[ ! $NUM_ENVS =~ ^[1-9][0-9]*$ ]]; then
  printf 'Invalid environment count: %s\n' "$NUM_ENVS" >&2
  exit 2
fi

if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
  printf 'Run with CUDA_VISIBLE_DEVICES unset; select GPU IDs as script arguments.\n' >&2
  exit 2
fi
if (( ${#GPUS[@]} == 0 )); then
  GPUS=(0)
fi
NUM_PROCESSES=${NUM_PROCESSES:-${#GPUS[@]}}
# Resolve a user-supplied relative batch path before changing directories.
if [[ -n $RETRY_FROM ]]; then
  RETRY_FROM=$(cd -- "$RETRY_FROM" && pwd)
fi

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$REPO_ROOT"
CHECKPOINT_ROOT=outputs/LeftAllegroHandDigitContactHora
RESULTS_ROOT="outputs/evaluation/results/batch_$(date +%Y%m%d_%H%M%S)_$$"
if [[ ! -d $CHECKPOINT_ROOT ]]; then
  printf 'Checkpoint directory does not exist: %s\n' "$CHECKPOINT_ROOT" >&2
  exit 1
fi
if [[ -n $RETRY_FROM ]]; then
  # Capture the exit status; process substitution would hide helper errors.
  CHECKPOINT_LIST=$(python3 scripts/evaluation_batch.py failed-checkpoints "$RETRY_FROM")
  CHECKPOINTS=()
  if [[ -n $CHECKPOINT_LIST ]]; then
    mapfile -t CHECKPOINTS <<< "$CHECKPOINT_LIST"
  fi
else
  mapfile -d '' -t CHECKPOINTS < <(
    find "$CHECKPOINT_ROOT" -type d -iname '*backup*' -prune -o \
      -type f -name best.pth -print0 | sort -z
  )
fi
if (( OBS_ONLY )); then
  OBS_CHECKPOINTS=()
  for checkpoint in "${CHECKPOINTS[@]}"; do
    stage_dir=${checkpoint%/best.pth}
    run_dir=${stage_dir%/*}
    # Match the run basename, not an ancestor folder or an unrelated substring.
    if [[ ${run_dir##*/} =~ (^|_)obs[0-9]*(_|$) ]]; then
      OBS_CHECKPOINTS+=("$checkpoint")
    fi
  done
  CHECKPOINTS=("${OBS_CHECKPOINTS[@]}")
fi
if (( ${#CHECKPOINTS[@]} == 0 )); then
  printf 'No checkpoints need evaluation.\n'
  exit 0
fi

STAGES=()
RUNS=()
for checkpoint in "${CHECKPOINTS[@]}"; do
  stage_dir=${checkpoint%/best.pth}
  case "${stage_dir##*/}" in
    stage1_nn) STAGES+=(1) ;;
    stage2_nn) STAGES+=(2) ;;
    *) printf 'Cannot infer stage for checkpoint: %s\n' "$checkpoint" >&2; exit 1 ;;
  esac
  run_dir=${stage_dir%/*}
  RUNS+=("${run_dir#"$CHECKPOINT_ROOT"/}")
done

WORKER_COUNT=$NUM_PROCESSES
if (( WORKER_COUNT > ${#CHECKPOINTS[@]} )); then
  WORKER_COUNT=${#CHECKPOINTS[@]}
fi
WORKER_GPUS=()
for ((slot=0; slot<WORKER_COUNT; slot++)); do
  WORKER_GPUS+=("${GPUS[$((slot % ${#GPUS[@]}))]}")
done
printf 'Found %d checkpoints. GPUs: %s. Parallel processes: %d\n' \
  "${#CHECKPOINTS[@]}" "${GPUS[*]}" "$WORKER_COUNT"
printf 'Results: %s\n' "$RESULTS_ROOT"

run_evaluation() {
  local index=$1 gpu=$2 attempt_root=${3:-$RESULTS_ROOT}
  local stage=${STAGES[$index]} run=${RUNS[$index]}
  local output="$attempt_root/stage$stage/$run"
  local log="$attempt_root/logs/stage$stage/$run.log"
  local command=(env "EVAL_STAGE=$stage" "EVAL_CHECKPOINT=${CHECKPOINTS[$index]}"
    "EVAL_OUTPUT_DIR=$output" EVAL_USE_TRAINING_OBJECT=1 PYTHONUNBUFFERED=1
    bash scripts/eval.sh --device "cuda:$gpu" --num_envs "$NUM_ENVS"
    -- task.env.reset_height_threshold=0.590)

  if (( DRY_RUN )); then
    if [[ ! -f ${CHECKPOINTS[$index]} ]]; then
      printf 'Missing locally (run on the checkpoint host): %s\n' "${CHECKPOINTS[$index]}" >&2
    fi
    printf '%q ' "${command[@]}"
    printf '> %q 2>&1\n' "$log"
    return 0
  fi
  mkdir -p -- "$(dirname -- "$log")" || return 1
  if [[ ! -f ${CHECKPOINTS[$index]} ]]; then
    printf 'Checkpoint does not exist: %s\n' "${CHECKPOINTS[$index]}" > "$log"
    printf '[GPU %s] Missing checkpoint; see %s\n' "$gpu" "$log" >&2
    return 1
  fi
  printf '[GPU %s] Starting stage%s/%s\n' "$gpu" "$stage" "$run"
  local status=0 kind
  "${command[@]}" > "$log" 2>&1 || status=$?
  # Isaac Sim can exit without a useful shell status. Require all episodes.
  if python3 scripts/evaluation_batch.py complete "$output"; then
    printf '[GPU %s] Finished stage%s/%s (process exit %d)\n' "$gpu" "$stage" "$run" "$status"
    return 0
  fi
  kind=$(python3 scripts/evaluation_batch.py failure-kind "$log" "$status") || return 1
  printf '[GPU %s] FAILED stage%s/%s (%s, exit %d); log: %s\n' \
    "$gpu" "$stage" "$run" "$kind" "$status" "$log" >&2
  if [[ $attempt_root == "$RESULTS_ROOT" ]]; then
    case "$kind" in
      unsupported_gpu|killed|oom|incomplete)
        touch "$RESULTS_ROOT/retry_queue/$index" || return 1
        ;;
    esac
  fi
  if [[ $kind == unsupported_gpu ]]; then return 75; fi
  return 1
}

if (( DRY_RUN )); then
  for index in "${!CHECKPOINTS[@]}"; do
    run_evaluation "$index" "${WORKER_GPUS[$((index % WORKER_COUNT))]}"
  done
  exit 0
fi

mkdir -p -- "$RESULTS_ROOT/retry_queue" "$RESULTS_ROOT/disabled_gpus"
# Record even jobs deferred before launch, so interrupted batches are retryable.
printf '%s\n' "${CHECKPOINTS[@]}" > "$RESULTS_ROOT/checkpoints.txt"

run_worker() {
  local slot=$1 index status
  local gpu=${WORKER_GPUS[$slot]}
  for ((index=slot; index<${#CHECKPOINTS[@]}; index+=WORKER_COUNT)); do
    if [[ -f $RESULTS_ROOT/disabled_gpus/$gpu ]]; then
      touch "$RESULTS_ROOT/retry_queue/$index" || return 1
      continue
    fi
    status=0
    run_evaluation "$index" "$gpu" || status=$?
    if (( status == 75 )); then
      printf '[GPU %s] USDRT rejected this device; deferring remaining jobs to GPU 0.\n' "$gpu" >&2
      touch "$RESULTS_ROOT/disabled_gpus/$gpu" || return 1
    fi
  done
}

PIDS=()
# Workers and their children share a separate process group, so interruption
# stops IsaacLab as well as the shell workers.
set -m
stop_workers() {
  trap '' INT TERM
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  wait || true
}
trap 'stop_workers; exit 130' INT
trap 'stop_workers; exit 143' TERM
for slot in "${!WORKER_GPUS[@]}"; do
  run_worker "$slot" &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  wait "$pid" || true
done

# Retry serially after all workers exit, including those sharing GPU 0.
run_fallback() {
  local index
  for index in "${!CHECKPOINTS[@]}"; do
    if [[ -f $RESULTS_ROOT/retry_queue/$index ]]; then
      run_evaluation "$index" 0 "$RESULTS_ROOT/retry_gpu0" || true
    fi
  done
}
run_fallback &
PIDS=("$!")
wait "${PIDS[0]}" || true

FAILED=0
for index in "${!CHECKPOINTS[@]}"; do
  job="stage${STAGES[$index]}/${RUNS[$index]}"
  if ! python3 scripts/evaluation_batch.py complete "$RESULTS_ROOT/$job" &&
     ! python3 scripts/evaluation_batch.py complete "$RESULTS_ROOT/retry_gpu0/$job"; then
    printf 'Incomplete: %s\n' "$job" >&2
    FAILED=$((FAILED + 1))
  fi
done
printf 'Batch finished: %d/%d incomplete. Results and logs: %s\n' \
  "$FAILED" "${#CHECKPOINTS[@]}" "$RESULTS_ROOT"
(( FAILED == 0 ))
