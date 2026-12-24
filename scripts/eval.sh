#!/bin/bash
STAGE=${EVAL_STAGE:-1}
CACHE=ycb_014_lemon_ag_10_obs4_17_2

# Keep evaluator flags before -- and Hydra overrides after it.
EVAL_ARGS=()
HYDRA_ARGS=()
while (( $# )); do
  if [[ $1 == -- ]]; then
    shift
    HYDRA_ARGS=("$@")
    break
  fi
  EVAL_ARGS+=("$1")
  shift
done

OBJECT_ARGS=()
# Batch evaluation uses the object and grasp cache saved during training.
if [[ ${EVAL_USE_TRAINING_OBJECT:-0} != 1 ]]; then
  OBJECT_ARGS=(
    "task.env.object.type=${EVAL_OBJECT_TYPE:-ycb_014_lemon}"
    "++task.env.grasp_cache_object_type=${EVAL_GRASP_CACHE_OBJECT_TYPE:-${EVAL_OBJECT_TYPE:-ycb_014_lemon}}"
  )
fi

bash ~/lib/IsaacLab/isaaclab.sh -p scripts/evaluate_policy.py \
  --enable_cameras --headless --stage $STAGE \
  --task LeftAllegroHandDigitContactHora \
  --checkpoint "${EVAL_CHECKPOINT:-outputs/LeftAllegroHandDigitContactHora/${CACHE}/stage${STAGE}_nn/best.pth}" \
  --num_envs 25 --num_episodes 100 --episode_steps 600 \
  --output_dir "${EVAL_OUTPUT_DIR:-outputs/evaluation/results/stage${STAGE}/${CACHE}}" \
  "${EVAL_ARGS[@]}" \
  -- "${OBJECT_ARGS[@]}" "${HYDRA_ARGS[@]}"

  # --training_config "${EVAL_TRAINING_CONFIG:-outputs/LeftAllegroHandDigitContactHora/ycb_014_lemon_ag_10_obs_17_3/config_12191417_ba152b7.yaml}" \
