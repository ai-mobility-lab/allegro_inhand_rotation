#!/bin/bash
STAGE=1

bash ~/lib/IsaacLab/isaaclab.sh -p scripts/evaluate_policy.py \
  --enable_cameras --headless --stage $STAGE \
  --task LeftAllegroHandDigitContactHora \
  --checkpoint "${EVAL_CHECKPOINT:-outputs/LeftAllegroHandDigitContactHora/ycb_014_lemon_ag_10_obs4_17_2/stage${STAGE}_nn/best.pth}" \
  --num_envs 25 --num_episodes 100 --episode_steps 600 \
  --output_dir "${EVAL_OUTPUT_DIR:-outputs/evaluation/results/stage${STAGE}/ycb_014_lemon_ag_10_obs4_17_2}" \
  "$@" \
  -- task.env.object.type="${EVAL_OBJECT_TYPE:-ycb_014_lemon}" \
     ++task.env.grasp_cache_object_type="${EVAL_GRASP_CACHE_OBJECT_TYPE:-${EVAL_OBJECT_TYPE:-ycb_014_lemon}}"

  # --training_config "${EVAL_TRAINING_CONFIG:-outputs/LeftAllegroHandDigitContactHora/ycb_014_lemon_ag_10_obs_17_3/config_12191417_ba152b7.yaml}" \
