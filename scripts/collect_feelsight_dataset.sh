#!/bin/bash

Isaac_Lab=~/lib/IsaacLab/isaaclab.sh
OBJECT_TYPE=ycb_014_lemon

# bash $Isaac_Lab -p scripts/collect_stage2_feelsight_dataset.py --enable_cameras --headless \
#     --checkpoint outputs/LeftAllegroHandDigitHora/baseline_sphere/stage2_nn/best.pth \
#     --num_episodes 2 --episode_steps 300 --output_dir data/feelsight_sim \
#     --object_name ${OBJECT_TYPE}_default

bash $Isaac_Lab -p scripts/collect_stage1_feelsight_dataset.py --enable_cameras --headless \
    --task LeftAllegroHandDigitContactHora \
    --checkpoint outputs/LeftAllegroHandDigitContactHora/ycb_014_lemon_ag_10_2/stage1_nn/best.pth \
    --num_episodes 1 --episode_steps 600 --output_dir data/feelsight_sim_test/new_init \
    # --training_config outputs/LeftAllegroHandDigitContactHora/ycb_014_lemon_baseline_2/config_12071614_2580093.yaml \
    --object_name ${OBJECT_TYPE}