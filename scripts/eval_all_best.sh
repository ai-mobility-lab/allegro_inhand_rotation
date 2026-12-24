#!/usr/bin/env bash
# Evaluate every non-backup best.pth, with one sequential worker per GPU.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/eval_all_best.sh [--dry-run] [GPU_ID ...]

With no GPU IDs, use every GPU reported by nvidia-smi.
GPU IDs are device indices passed to IsaacLab's --device cuda:N.
Run with CUDA_VISIBLE_DEVICES unset so CUDA and rendering indices agree.

Examples:
  bash scripts/eval_all_best.sh --dry-run
  bash scripts/eval_all_best.sh 0 1

Searches outputs/LeftAllegroHandDigitContactHora for best.pth, excluding
directories whose names contain "backup" (case-insensitive). Both stage1_nn
and stage2_nn checkpoints are evaluated with their saved object settings.
Every evaluation receives task.env.reset_height_threshold=0.590.

Results: outputs/evaluation/results/batch_<timestamp>_<pid>/stage<N>/<run>/
Logs:    outputs/evaluation/results/batch_<timestamp>_<pid>/logs/stage<N>/<run>.log
Existing results are preserved. Failed evaluations are logged; other jobs
continue, and the script exits nonzero if any evaluation fails.
EOF
}

DRY_RUN=0
GPUS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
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
done

if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
  printf 'Run with CUDA_VISIBLE_DEVICES unset; select GPU IDs as script arguments.\n' >&2
  exit 2
fi
if (( ${#GPUS[@]} == 0 )); then
  GPU_LIST=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
  while IFS= read -r gpu; do
    [[ -z $gpu ]] || GPUS+=("$gpu")
  done <<< "$GPU_LIST"
fi
if (( ${#GPUS[@]} == 0 )); then
  printf 'No GPUs found.\n' >&2
  exit 1
fi

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$REPO_ROOT"
CHECKPOINT_ROOT=outputs/LeftAllegroHandDigitContactHora
RESULTS_ROOT="outputs/evaluation/results/batch_$(date +%Y%m%d_%H%M%S)_$$"
if [[ ! -d $CHECKPOINT_ROOT ]]; then
  printf 'Checkpoint directory does not exist: %s\n' "$CHECKPOINT_ROOT" >&2
  exit 1
fi
mapfile -d '' -t CHECKPOINTS < <(
  find "$CHECKPOINT_ROOT" -type d -iname '*backup*' -prune -o \
    -type f -name best.pth -print0 | sort -z
)
if (( ${#CHECKPOINTS[@]} == 0 )); then
  printf 'No best.pth checkpoints found under %s.\n' "$CHECKPOINT_ROOT" >&2
  exit 1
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

printf 'Found %d checkpoints. GPUs: %s\n' "${#CHECKPOINTS[@]}" "${GPUS[*]}"
printf 'Results: %s\n' "$RESULTS_ROOT"

run_evaluation() {
  local index=$1 gpu=$2
  local stage=${STAGES[$index]} run=${RUNS[$index]}
  local output="$RESULTS_ROOT/stage$stage/$run"
  local log="$RESULTS_ROOT/logs/stage$stage/$run.log"
  local command=(env "EVAL_STAGE=$stage" "EVAL_CHECKPOINT=${CHECKPOINTS[$index]}"
    "EVAL_OUTPUT_DIR=$output" EVAL_USE_TRAINING_OBJECT=1
    bash scripts/eval.sh --device "cuda:$gpu"
    -- task.env.reset_height_threshold=0.590)

  if (( DRY_RUN )); then
    printf '%q ' "${command[@]}"
    printf '> %q 2>&1\n' "$log"
    return 0
  fi
  # The evaluator requires an empty result directory; keep logs separately.
  mkdir -p -- "$(dirname -- "$log")"
  printf '[GPU %s] Starting stage%s/%s\n' "$gpu" "$stage" "$run"
  if "${command[@]}" > "$log" 2>&1; then
    printf '[GPU %s] Finished stage%s/%s\n' "$gpu" "$stage" "$run"
  else
    local status=$?
    printf '[GPU %s] FAILED stage%s/%s (exit %d); log: %s\n' \
      "$gpu" "$stage" "$run" "$status" "$log" >&2
    return "$status"
  fi
}

if (( DRY_RUN )); then
  for index in "${!CHECKPOINTS[@]}"; do
    run_evaluation "$index" "${GPUS[$((index % ${#GPUS[@]}))]}"
  done
  exit 0
fi

run_worker() {
  local slot=$1 index failed=0
  for ((index=slot; index<${#CHECKPOINTS[@]}; index+=${#GPUS[@]})); do
    run_evaluation "$index" "${GPUS[$slot]}" || failed=1
  done
  return "$failed"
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
for slot in "${!GPUS[@]}"; do
  (( slot < ${#CHECKPOINTS[@]} )) || break
  run_worker "$slot" &
  PIDS+=("$!")
done

FAILED=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAILED=1
done
printf 'Batch finished (failure flag: %d). Results and logs: %s\n' "$FAILED" "$RESULTS_ROOT"
exit "$FAILED"
