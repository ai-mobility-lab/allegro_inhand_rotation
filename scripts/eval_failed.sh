#!/usr/bin/env bash
# Retry incomplete jobs from the imported batch, using the repaired configs.
# Usage: bash scripts/eval_failed.sh [--dry-run] [--num-envs N] [--num-processes N] [GPU_ID ...]
# To select a different batch, append --retry-from /path/to/batch.
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$REPO_ROOT/scripts/eval_all_best.sh" \
  --retry-from "$REPO_ROOT/outputs/evaluation/results/batch_20261225_013302_3808681" "$@"
