#!/bin/bash
CACHE=$1
python train.py task=LeftAllegroHandDigitContactHora headless=False \
task.env.numEnvs=64 test=True \
task.env.randomization.randomizeMass=False \
task.env.randomization.randomizeCOM=False \
task.env.randomization.randomizeFriction=False \
task.env.randomization.randomizePDGains=False \
task.env.randomization.randomizeScale=True \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True \
train.ppo.output_name=LeftAllegroHandDigitContactHora/"${CACHE}" \
checkpoint=outputs/LeftAllegroHandDigitContactHora/"${CACHE}"/stage2_nn/best.pth \
wandb.enabled=False \
