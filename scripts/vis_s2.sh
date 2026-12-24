#!/bin/bash
exec python "$(dirname "$0")/visualize_policy.py" --stage 2 --num_envs 2 "$@"
