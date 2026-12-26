#!/usr/bin/env bash
set -euo pipefail

OBJECT_NAME=ycb_large_dice
SCALE=0.8

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_LAB_LAUNCHER="${ISAAC_LAB_LAUNCHER:-$HOME/lib/IsaacLab/isaaclab.sh}"
cd "$REPO_ROOT"
exec bash "$ISAAC_LAB_LAUNCHER" -p scripts/tools/tune_canonical_pose.py --object_name "$OBJECT_NAME" --scale "$SCALE" "$@"
