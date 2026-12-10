#!/bin/bash

python scripts/collect_deployment_feelsight_gui.py \
  --checkpoint outputs/LeftAllegroHandDigitContactHora/backup_base_init/ycb_014_lemon_gq_10_1/stage2_nn/best.pth --device cuda:1
