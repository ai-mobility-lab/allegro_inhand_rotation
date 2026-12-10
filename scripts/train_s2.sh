#!/bin/bash
GPUS=$1
SEED=$2
CACHE=$3

# Additional Hydra overrides, e.g. task.env.asset.handVariant=neuralfeels
shift 3

CUDA_VISIBLE_DEVICES=${GPUS} \
python train.py task=LeftAllegroHandDigitContactHora headless=True seed=${SEED} \
task.env.numEnvs=16384 \
task.env.forceScale=2 task.env.randomForceProbScalar=0.25 \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True \
train.ppo.output_name=LeftAllegroHandDigitContactHora/"${CACHE}" \
checkpoint=outputs/LeftAllegroHandDigitContactHora/"${CACHE}"/stage1_nn/best.pth \
"$@"

