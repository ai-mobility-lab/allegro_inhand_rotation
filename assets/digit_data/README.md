# DIGIT Taxim calibration data

`isaaclab_contrib`'s `VisuoTactileSensor` renders camera-based tactile RGB images with the Taxim
example-based model (Si & Yuan, 2022, https://arxiv.org/abs/2109.04027). This requires real
photometric calibration data captured from a physical sensor — it cannot be derived from the
DIGIT paper's published spec (size/resolution/sensing field) alone.

This repository includes the following calibration files. Dataset collectors and
sensor tools use this directory by default; pass `--digit_calib_dir` to use another
sensor's calibration.

- `bg.jpg` — a reference background image (no contact) from the sensor's camera.
- `polycalib.npz` — polynomial photometric-stereo calibration data, containing three arrays
  (`grad_r`, `grad_g`, `grad_b`) of shape `(num_bins, num_bins, 6)`, mapping a surface-gradient
  bin `(magnitude, direction)` to a quadratic-polynomial RGB response. See the Taxim paper/repo
  (https://github.com/Robo-Touch/Taxim) for the calibration procedure that produces this file
  from a set of calibration images (e.g. ball-indentation images at known depths/positions).

- `real_bg.npy` — the real background height data used by this render configuration.

`build_digit_render_cfg()` in `scripts/dataset_collection/sensors.py` checks that
all three files exist before enabling camera-based tactile rendering. No sibling
`inhand_rotation` or Taxim checkout is needed to load these files.
