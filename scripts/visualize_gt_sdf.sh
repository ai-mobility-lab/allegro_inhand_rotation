#!/bin/bash

DATA_DIR=data/feelsight_real/ycb_014_lemon/00

python scripts/tools/visualize_gt_sdf.py \
  ${DATA_DIR}/gt_sdf_voxel=0.0005.npz
