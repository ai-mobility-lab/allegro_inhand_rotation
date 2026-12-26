#!/usr/bin/env bash
# Evaluate non-backup observation variants in both stages, using best.pth.
# Usage: bash scripts/eval_obs_variants.sh [--dry-run] [--num-envs N] [--num-processes N] [GPU_ID ...]
# Run names match an underscore-delimited obs token, optionally with digits:
# ycb_014_lemon_ag_10_obs4_17_1, ycb_014_lemon_ag30_10_obs2_17_2, ...
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$REPO_ROOT/scripts/eval_all_best.sh" --obs-only "$@"
