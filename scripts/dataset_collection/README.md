# Export in NeuralFeels format using the simulation hand geometry

Both collectors write the original NeuralFeels dataset format. No extra loader
fields are required, but NeuralFeels' hand kinematics must match the simulation
URDF used for collection (accounting for the finger/joint naming below).
Select the simulation hand with `task.env.asset.handVariant=custom` (default,
thumb-tip yaw `0`) or `task.env.asset.handVariant=neuralfeels` (thumb-tip yaw
`1.047` radians). These select `allegro_digit_left_custom.urdf` and
`allegro_digit_left_neuralfeels.urdf` respectively. When reading custom-hand recordings
in NeuralFeels, update its corresponding fixed thumb-tip joint to yaw `0`;
collection does not compensate for geometry differences.

## Select a hand for grasp generation and training

Set `env.asset.handVariant` in `configs/task/LeftAllegroHandDigitHora.yaml`, or
pass the override consistently to grasp generation and both training stages:

```bash
bash scripts/gen_grasp.sh 0 task.env.asset.handVariant=neuralfeels
bash scripts/train_s1.sh 0 42 pear_neuralfeels task.env.asset.handVariant=neuralfeels
bash scripts/train_s2.sh 0 42 pear_neuralfeels task.env.asset.handVariant=neuralfeels
```

The object settings must also match across these commands. `gen_train.sh` forwards
additional Hydra overrides to both generation and stage-1 training. The selector
is inherited by `LeftAllegroHandDigitGrasp`, `LeftAllegroHandDigitHora`, and
`LeftAllegroHandDigitContactHora`. Use a separate training run name per hand.

Grasp caches remain under `cache/<object>/`, with distinct names:

| Hand variant | Cache filename at scale 0.8 |
| --- | --- |
| `custom` | `allegro_digit_left_custom_grasp_50k_s08.npy` |
| `neuralfeels` | `allegro_digit_left_grasp_50k_s08.npy` (existing caches) |

Generate custom-hand caches before training or evaluating that hand. Cache files
are not copied or substituted between variants. Both hands use the same link
names, so grasp contacts, compliant pads, tactile cameras, and exported forward
kinematics follow the selected URDF without separate sensor settings.

## Collection

Use a new directory: existing recordings are not converted, and the writer refuses
nonempty episode directories to avoid mixing old and new frames.

```bash
python scripts/collect_stage1_feelsight_dataset.py --enable_cameras --headless \
  --checkpoint outputs/LeftAllegroHandDigitHora/dextouch_pear/stage1_nn/best.pth \
  --output_dir data/feelsight_sim --num_episodes 2 --episode_steps 300 \
  --camera_views front-left -- task.env.object.type=dextouch_pear
```

Both stage collectors also support `--task LeftAllegroHandDigitContactHora`.
Use a checkpoint trained for that task and the corresponding stage; the contact
task adds 12 fingertip force values to the 9 object privileged observations.
The collectors retain its contact sensors and reward alongside the dataset cameras.
Both collectors now load the checkpoint's saved training configuration, including
the hand asset, cache name, rotation direction, and network dimensions. They find
`config.yaml` or `config_*.yaml` beside the checkpoint or in its parent run directory,
just like `evaluate_policy.py`. Use `--training_config /path/to/config.yaml` if
discovery is ambiguous or the snapshot lives elsewhere; missing snapshots are an
error. `--task` is optional and checks the saved task when supplied.
For example, in the IsaacLab Python environment:

```bash
python scripts/collect_stage1_feelsight_dataset.py --enable_cameras --headless \
  --task LeftAllegroHandDigitContactHora \
  --checkpoint outputs/LeftAllegroHandDigitContactHora/baseline/stage1_nn/best.pth \
  --output_dir data/feelsight_contact --num_episodes 2 --episode_steps 300
```

For stage 2, use `collect_stage2_feelsight_dataset.py` and a `stage2_nn` checkpoint.
Without `--checkpoint`, the default is `outputs/<task>/baseline/stageN_nn/best.pth`.
Without `--task`, that default checkpoint path uses `LeftAllegroHandDigitHora`.
Without `--object_name`, the object type comes from the task configuration (or a
`task.env.object.type=...` override after `--`).

Both collectors disable scale randomization and use `task.env.baseObjScale=0.8`,
matching evaluation. This is a multiplier on the object's URDF mesh scale, not an
absolute replacement. Every episode initializes from the matching `s08` grasp cache
under `cache/<object>/`; a missing cache must be generated at that scale. These
defaults can be changed explicitly with Hydra overrides after `--`.

Each episode includes `training_config.yaml` (the original snapshot) and
`collection_config.yaml` (the resolved effective configuration). Old snapshots
without `handVariant` retain their explicit hand asset and cache name, except that
the former `allegro_digit_left_elastomer.urdf` path is mapped to
`allegro_digit_left_custom.urdf`. The former `elastomer` selector is also accepted
and normalized to `custom`. For a custom URDF, the previously incorrect
`allegro_digit_left` cache prefix is corrected to `allegro_digit_left_custom` in
memory; missing custom caches must be generated. The hand geometry is not changed
to match a cache. Saved source files and existing cache files are unchanged. New
snapshots with a selector are checked for asset/cache mismatches. No hand override
is needed for evaluation or collection of a policy trained with the selector.

The collector does not need a NeuralFeels checkout. `neuralfeels_compat.py` reads
the active hand's `spawn.asset_path`, resolved from `task.env.asset.handAsset`,
and uses that URDF to check the simulator camera poses. It does not load the
reference copy `allegro_digit_left_neuralfeels.urdf` unless explicitly selected
as the simulation asset.

## Code layout and asset dependencies

- `sensors.py` constructs the camera rig and tactile sensors.
- `neuralfeels_export.py` captures images, intrinsics and poses from the simulator.
- `neuralfeels_compat.py` provides the stock loader's joint/finger mapping and
  tactile depth encoding, plus forward kinematics from the active simulation URDF.
- `feelsight_writer.py` saves direct RGB/depth images with supplied intrinsics.
  The old projected point-cloud input and adaptive camera intrinsics are no longer
  supported; the saved dataset format is unchanged.
- `gt_sdf.py`, `contact_area.py` and `video.py` handle SDF export, contact-area
  measurement and video rendering respectively.

Training and collection resolve hand/object assets under this repository's
`assets/` directory; they do not load meshes or URDFs from a sibling repository.
The following dependencies still apply:

| Resource | Location and requirement |
| --- | --- |
| Allegro hand URDFs and meshes | Tracked in `assets/allegro/`; mesh paths are relative to the local URDF. |
| DIGIT calibration | `bg.jpg`, `polycalib.npz` and `real_bg.npy` are tracked in `assets/digit_data/`. `--digit_calib_dir` can select another calibration. |
| YCB/DexTouch object URDFs, meshes and textures | Separately downloaded into `assets/ycb/` and `assets/dextouch/`, both ignored by Git. See the root README's asset download instructions. Required when selecting these object sets. |
| Converted USD files | Generated under `usd_cache/`. Converter metadata contains absolute source paths; SDF export reads the original object mesh through this metadata, so copying USD files alone is insufficient. Regenerate conversions after moving the checkout. |
| Nut-pushing demo | `scripts/tools/tacsl_nut_push_demo.py` loads `Factory/factory_nut_m16.usd` from `ISAACLAB_NUCLEUS_DIR`. This hosted asset is not used by either collector. |
| NeuralFeels reader regression tests | Read Python consumer source from `NEURALFEELS_ROOT` (defaults to `../neuralfeels`). Tests using that source skip when it is unavailable; ordinary collection does not need that checkout. |

Isaac Lab, Isaac Sim and `isaaclab_contrib` remain software dependencies for
simulation and tactile rendering.

## Video from an existing episode

Run from the repository root with Python, NumPy, and OpenCV installed; Isaac Sim
is not required:

```bash
python3 scripts/make_feelsight_video.py /path/to/allegro_inhand_data/feelsight_sim/dextouch_pear/02
```

This saves `episode.mp4` inside that episode directory at 20 FPS, matching the
collector's montage: one scene camera plus four fingertips, with RGB, colored
depth, and segmentation/contact-mask rows. It reads the saved `depth.npz` and
numbered `0.jpg`, `1.jpg`, ... streams without loading `data.pkl`.

Use `--camera front-left` to select a scene camera, `--fps 30` to change playback
speed, or `--output /path/to/video.mp4` for a different destination. The default
camera is `front` if present, otherwise the first camera alphabetically. Existing
videos require `--overwrite`. Missing or mismatched frame sequences fail with an
error instead of silently producing an unsynchronized video.

For a large front RealSense RGB panel above a horizontal row of tactile RGB
images (index, middle, ring, thumb), use:

```bash
python3 scripts/make_feelsight_rgb_video.py data/feelsight_sim/ycb_016_pear_aug/00
```

This saves `episode_rgb_tactile.mp4` in the episode directory at 20 FPS and
960 pixels wide, preserving image aspect ratios and labeling each finger.
Use `--fps`, `--width` (a multiple of 8), `--output`, or `--overwrite` to
customize the output. Only the front RGB and four tactile RGB streams are
required; their numbered frames must match.

For **real hardware captures**, including `data/feelsight_real/ycb_014_lemon`, use:

```bash
python3 scripts/make_feelsight_real_video.py data/feelsight_real/ycb_014_lemon/00
```

This saves `episode_real.mp4`: RealSense RGB with colored joint points and link
segments beside metric depth, with all four tactile RGB images underneath.
Finger colors match the tactile labels. The overlay uses measured joint states,
the capture URDF, saved hand/camera poses, and color intrinsics/distortion.
It shows a skeleton through occlusions, rather than rendering link meshes.
No segmentation or tactile depth is required. NumPy, SciPy, Pillow and OpenCV
are needed; ROS, the simulator and camera SDKs are not.

Playback follows `data.pkl` timestamps, holding each synchronized sample until
the next sample at `--fps` (default 20); changing FPS does not speed up playback.
A lower output FPS can skip samples. The final sample lasts approximately one
median capture interval. Only load trusted episodes because metadata is pickled.
The capture's physical index/middle/ring/thumb joint ordering is required.

Useful options are `--camera front`, `--width 1280`, `--max-frames 60` for a short
preview, `--output /path/to/video.mp4`, and `--overwrite`. Depth colors use a fixed
`--depth-near 0.1 --depth-far 1.0` meter range; zeros, nonfinite measurements and
out-of-range depths are black. Depth is streamed from the archive one frame at
a time. A missing camera calibration fails explicitly. If the dataset moved,
the renderer also looks for the recorded URDF filename in `assets/allegro`;
`--urdf PATH` can locate it elsewhere. The URDF must match the calibration hash
when one is recorded.

To render all lemon episodes:

```bash
for episode in data/feelsight_real/ycb_014_lemon/[0-9][0-9]; do
    python3 scripts/make_feelsight_real_video.py "$episode"
done
```

## Camera alignment and image encoding

The simulator cameras now use the exact inverse matrix from NeuralFeels'
`Allegro._hora_to_neural`, relative to each DIGIT housing tip:

```text
position (meters):      (-0.002132, 0.000021, 0.017545)
quaternion (w,x,y,z):    (0.5, 0.5, -0.5, -0.5)
IsaacLab convention:    opengl
```

The far clip is 50 mm so the gel is visible from this camera position. The nominal
22 mm distance sets the camera aperture/FOV; actual depth comes from the sensor.
When loading the recordings, NeuralFeels must use matching kinematic geometry
after finger renaming, including the thumb joint-13 origin and thumb-tip rotation.

The collector checks every camera's world pose against the active hand URDF FK on every
saved frame. A disagreement raises an error, identifying a possible URDF, USD
cache, joint mapping, or camera-offset mismatch. It does not change joint values,
rotate images, or reproject them to reconcile different hand configurations.

- Joint values are gathered by name: simulator joints `8..11, 4..7, 0..3, 12..15`
  become the saved NeuralFeels joint blocks.
- Simulator ring is saved as NeuralFeels index, and simulator index as NeuralFeels
  ring; middle and thumb names are unchanged.
- RGB is saved directly from the full sensor image, with resizing only. There is
  no extra rotation, adaptive FOV, point splatting, or artificial black padding.
- The Taxim renderer retains its calibrated 640x480 input size. The default saved
  image is 240x320 (W x H); both focal lengths and principal-point coordinates are
  independently scaled using the actual camera K and pixel-center convention.
  This handles the aspect-ratio change consistently with backprojection.
- One shared tactile K is saved unchanged across frames and episodes.
- Depth uses the original loader formula:

  ```text
  negative_camera_z_meters = depth_uint8 / digit_info.depth_scale + digit_info.cam_dist
  ```

  Zero is reserved for no contact. The offset and scale are fitted per episode to
  avoid saturation; `--digit_depth_scale` is the maximum scale in units per meter.
  Quantization error is at most half a depth unit before float rounding.

Tactile RGB remains JPEG. Depth/mask filenames remain `<frame>.jpg` because the
original loader hard-codes that extension, but their payload is lossless PNG;
OpenCV reads by file header. There are no tactile `depth.npz`,
`allegro.camera_poses`, or `digit_info.gel_depth` extensions.

Scene RGB/depth remains **640x480** by default. Scene camera poses use OpenGL axes
(+X right, +Y up, -Z forward), with negative camera-z meters in `depth.npz` and
scale 1. Calibration is taken from the actual camera sensor.

Terminal steps are excluded because IsaacLab has already reset the state when
`step()` returns done. Nonempty shorter episodes are saved. Rendering runs every
physics step to keep images synchronized with poses.

## NeuralFeels settings

Use the original **GT tactile depth mode** to consume the exported measurements.
Learned depth predictions are not ground-truth simulator depth. For the standard
`main=vitac` configuration:

```text
main.sensor0.masks=read
main.sensor0.sim_noise_iters=0
main.sensor1.tactile_depth.mode=gt
main.sensor2.tactile_depth.mode=gt
main.sensor3.tactile_depth.mode=gt
main.sensor4.tactile_depth.mode=gt
```

These are existing configuration options, not changes to NeuralFeels. Record
`front-left` for its default vision sensor `realsense_front_left`.

The original loader's filtering still applies: tactile contact masks below 1% of
image area are ignored, and scene GT masks are ignored unless all three labels
(background, hand, object) occur. The exporter does not fabricate labels or contacts
to bypass these filters. Existing recordings are unchanged; regenerate to use the
matched cameras and direct full-frame image export.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q scripts/dataset_collection/tests/test_neuralfeels_export.py
```

CPU tests exercise direct image export and the original consumer source without
optional SLAM model imports. Set `NEURALFEELS_ROOT` if the checkout is not a sibling;
consumer-dependent tests skip when it is unavailable. In a ROS-sourced shell,
set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` to avoid loading unrelated ROS pytest plugins.
An end-to-end simulator smoke test additionally needs the Isaac Lab environment,
a policy checkpoint, its grasp cache and the selected object assets.
