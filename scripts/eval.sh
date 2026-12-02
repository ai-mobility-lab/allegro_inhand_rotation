#!/bin/bash

bash ~/lib/IsaacLab/isaaclab.sh -p scripts/evaluate_policy.py \
  --enable_cameras --headless --stage 1 \
  --task LeftAllegroHandDigitContactHora \
  --checkpoint outputs/LeftAllegroHandDigitContactHora/ycb_016_pear_gq_10_thumb_tip_ccw/stage1_nn/best.pth \
  --num_envs 25 --num_episodes 100 --episode_steps 600 \
  --output_dir outputs/evaluation/ycb_016_pear_gq_10_thumb_tip_ccw
