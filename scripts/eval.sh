#!/bin/bash

bash ~/lib/IsaacLab/isaaclab.sh -p scripts/evaluate_policy.py \
  --enable_cameras --headless --stage 1 \
  --task LeftAllegroHandDigitHora \
  --checkpoint outputs/LeftAllegroHandDigitHora/ycb_016_pear/stage1_nn/best.pth \
  --num_envs 25 --num_episodes 100 --episode_steps 600 \
  --output_dir outputs/evaluation/ycb_016_pear
