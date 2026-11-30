#!/bin/bash

Isaac_Lab=~/lib/IsaacLab/isaaclab.sh
OBJECT_TYPE=ycb_016_pear

python3 scripts/compute_contact_area.py data/feelsight_sim/ycb_016_pear_shared \
    --summary_csv data/feelsight_sim/ycb_016_pear_shared/contact_area_summary.csv
