# Deployment Feelsight collection GUI

`scripts/collect_deployment_feelsight_gui.py` combines the existing single-hand
`HardwarePlayer`/`InteractiveDeployment` controller with camera previews and a
separate recording worker. It does not start Isaac Sim. The existing CLI deployment
and simulator collection scripts are unchanged.

## Install and launch

Use the same Python environment and sourced ROS2 installation as `run.py`. The
Allegro position controller must already be running, publishing `/joint_states`
with `ah_joint00` through `ah_joint33`. The GUI publishes to
`/allegro_hand_position_controller/commands`.

```bash
python -m pip install -r feelsight_gui_requirements.txt
python -m pip install -e ~/projects/inhand_manipulation/digit-interface

python scripts/collect_deployment_feelsight_gui.py \
  --checkpoint outputs/LeftAllegroHandDigitContactHora/<cache>/stage2_nn/best.pth
```

Tk must be available in that Python installation (`python -m tkinter` checks it).
For system Python this is usually the `python3-tk` OS package; for Conda use its
`tk` package. A graphical display is required. The GUI also needs the deployment
dependencies already used by `run.py`, including PyTorch and `rclpy`.

The default task is `LeftAllegroHandDigitContactHora`. `--task`, `--device`,
`--policy-hz`, and positional Hydra overrides are supported:

```bash
python scripts/collect_deployment_feelsight_gui.py \
  --checkpoint /path/to/best.pth --device cuda:0 \
  task.env.grasp_cache_object_type=ycb_016_pear \
  deployment.grasp_cache_name=allegro_left
```

Reset uses the same task/object/scale grasp cache as CLI deployment. An explicit
`deployment.initial_pose=[...]` override bypasses the cache; its 16 values are
physical index, middle, ring, thumb, in radians. The URDF selected by the task is
used for visualization and saved fingertip kinematics.

Every checkpoint load uses its saved `config.yaml` or `config_*.yaml`, searching
beside the checkpoint first, then in the parent run folder. When both training
stages have snapshots, the stage-2 snapshot (`proprio_adapt: true`) is preferred.
If several candidates remain, select one with `--training-config /path/to/config.yaml`.
Missing snapshots are reported as errors. Network widths, `priv_info_dim` (including
21), task assets, and grasp-cache settings come from that snapshot. Older snapshots
receive missing `deployment` defaults; positional Hydra overrides and `--device`
take precedence. `--task`, if supplied, checks the saved task name. Switching
checkpoints refreshes the configuration saved with episodes and the displayed hand
geometry. Changing hand side after ROS connects requires restarting the GUI.

Deployment uses the stage-2 student with 96 observations, 16 actions, and a
30-step proprioceptive history. A lone stage-1 config can supply architecture
settings, but the checkpoint must contain trained stage-2 adaptation weights.
Privileged inputs and the critic's value output are unnecessary for action
selection: the student estimates the latent from proprioceptive history. The
current loader restores the complete `ActorCritic` state, so the unused teacher
encoder (`env_mlp`) still needs the correct `priv_info_dim` to load its weights.

Settings are saved to `configs/feelsight_deployment.local.json` (Git-ignored).
`--settings /path/to/settings.json` selects another settings file.
`configs/feelsight_deployment.example.json` documents the fields. The checkpoint
in settings is loaded on startup; `--checkpoint` overrides and saves that choice.
Before a settings file exists, the default checkpoint is
`outputs/LeftAllegroHandDigitContactHora/cylinder_gq_10_1/stage2_nn/best.pth`.
If that file or its grasp cache is missing, the GUI reports the error and remains
available for selecting a checkpoint. No policy motion starts automatically.

`--preview-only` opens sensor previews, settings and camera calibration without
importing ROS or loading a policy. Recording is disabled in that mode because
joint feedback and command targets are required.

## Controls

1. In **Settings**, enter each physical finger's DIGIT serial. Blank fingers are
   disabled and excluded from collection. Configured but missing sensors display
   **not connected** and prevent synchronized samples until they reconnect.
   Choose **DIGIT resolution**: QVGA (320×240, default) or VGA (640×480), shared
   by all fingers at 30 fps. Saved/displayed frames use portrait dimensions
   240×320 or 480×640 respectively, from `Digit.get_frame()`;
   OpenCV BGR is converted to RGB for display and saving.
2. Enable RealSense and optionally set its serial. With a blank serial, exactly
   one camera must be detected; multiple cameras produce a message listing the
   available serials. **RealSense RGB resolution** and **RealSense native depth
   resolution** each have manual **Width** and **Height** fields in pixels, with
   no preset candidate list. Both default to 640×480 at 30 fps. Enter dimensions
   supported by your camera at that frame rate. Unsupported modes show a connection
   error with the requested sizes. Settings files retain the `WIDTHxHEIGHT` format.
   Depth is aligned to color: previews and saved RGB/depth frames both use the
   selected RGB dimensions, even when native depth has a different resolution.
   Intrinsics are read from the active color profile. Preview labels show actual
   frame dimensions. Changes persist in settings and take effect on **Apply and
   reconnect**; save or cancel an active episode before changing resolution.
   The depth preview uses a fixed 0–1.5 m color range; saved depth is not clipped.
   RealSense runs in a separate spawned process. If startup produces no frame
   within 15 seconds, or a running stream produces no complete RGB-D frame for
   **RealSense frame stall timeout** seconds (10 by default), its worker is
   stopped. Ordinary short frame gaps show **waiting for frames** and keep the
   same pipeline open, allowing frames to resume without reconnecting. The SDK is
   polled with non-throwing 100 ms waits; a single one-second gap is not fatal.
   Other SDK errors stop the worker. The camera box shows the
   failure; use **Settings → Apply and reconnect** to explicitly try again.
   Automatic repeated RealSense startup attempts are disabled.
   Shutdown allows five seconds for the SDK to release the camera before process
   termination is attempted. A forced termination is reported explicitly; if a
   subsequent reconnect still fails, unplug/replug the RealSense camera. Settings
   reconnection waits for the previous worker to finish before starting another.
3. **Reset grasp** commands the configured initial grasp and holds it for
   `deployment.reset_seconds`. **Start rotation** runs/resumes the policy;
   **Pause rotation** holds its last target. The plot shows URDF joint chains and
   all 16 measured/target joint angles. Stale feedback pauses policy execution.
   The status line counts late policy ticks (gaps exceeding three periods or
   150 ms, whichever is larger) and feedback-loss pauses separately. Scheduling
   gap warnings also appear in the terminal, at most once every five seconds.
   The GUI can load another checkpoint while no episode is active; the replacement
   starts paused and requires Reset. A failed load preserves the previous policy,
   paused. Only run one deployment process against the hand at a time.
4. Use **Calibrate camera…** before RGB-D collection. Follow the
   [ArUco setup guide](feelsight_camera_calibration.md) for the
   [V4 left palm alignment sheet](calibration/allegro_v4_left_palm_aruco_4x4_50_id0_30mm.pdf).
   Cut the full outline and match the central top edge, wrist edge and thumb cutout
   to the fixed palm cover; the GUI's placement preset supplies the marker pose
   automatically. The guide covers print scale, attachment, live preview and
   multi-frame capture. Saving selects the resulting calibration
   JSON automatically. Calibration requests a policy pause and never moves the
   hand; remove the paper/tape before resuming manipulation. Keep camera and base fixed.
5. Choose the output root and object folder name. **Start / resume collection**
   creates the next unused episode number, or resumes the active episode.
   **Pause collection** preserves it. Policy and recording controls are independent.
   **Save episode** finalizes it; **Cancel episode** confirms deletion of only the
   active unsaved episode. Existing episodes are never overwritten.

Sensor settings, destination, and checkpoint changes are disabled during an
episode. Closing with an active episode pauses recording and asks you to save or
cancel first. Closing the GUI stops its publishers and leaves the last controller
target held; it does not command the hand to open.

## Synchronization

Every sensor read and ROS joint callback receives a timestamp from the same host
monotonic clock. Bounded buffers retain up to 90 samples per source. At up to
`record_hz`, the synchronizer takes the slowest source's latest sample as its
reference and picks the nearest unused sample from each required source. A frame
is accepted only when the total timestamp range is at most `sync_tolerance_ms`
and every sample is younger than `max_age_ms`. Otherwise recording waits and
shows the missing source or excessive skew. Each accepted source sample is used
only once. Resume discards samples from before the resume command. Disk I/O cannot
block the policy worker; a slow disk reduces capture rate rather than accumulating
an unbounded image queue.

The RealSense SDK is imported and called only in its child process. This matters
because the SDK 2.59.2 Python binding for `pipeline.start()` does not release the
interpreter lock: placing it on another Python thread alone does not isolate the
policy from a slow startup. See the [SDK pipeline bindings](https://github.com/realsenseai/librealsense/blob/v2.59.2/wrappers/python/pyrs_pipeline.cpp).
Frames cross a fixed-size shared-memory mailbox whose reader never waits for the
camera process's lock. A slow reader may skip intermediate camera frames; the
original host capture timestamps are preserved, so delayed frames cannot appear
fresh. The supervisor can terminate a process stuck in SDK startup, acquisition,
alignment or shutdown without calling that SDK from the policy process.

Missing RealSense frames prevent synchronized dataset samples; they do not gate
policy ticks. Joint-feedback freshness checks remain unchanged. Process isolation
does not fix electrical faults, shared USB controller stalls or system-wide CPU
starvation; the timing counters help distinguish these from lost joint feedback.

This is **software synchronization by host receipt time**, not hardware exposure
synchronization. USB/driver buffering can offset receipt from exposure. Native
RealSense color/depth timestamps, timestamp domains, frame numbers, and ROS header
timestamps are also stored for diagnosis. DIGIT's API does not provide an exposure
timestamp. Target joints are the last command published by this GUI when the joint
sample arrived, with that command's host timestamp; external commands are not tracked.

## Dataset layout and calibration

```text
<output>/<object>/<episode:02d>/
  data.pkl
  samples/<i>.json                  # per-source times, joints and command targets
  allegro/<configured finger>/image/<i>.jpg
  realsense/front/image/<i>.jpg
  realsense/front/depth.npz          # depth: float32 [N,H,W], depth_scale: 1
```

This follows the simulator export's Feelsight folder and primary metadata layout,
with a `capture` extension describing the hardware sources and unavailable fields.
RealSense depth is **negative camera-z in meters**, with zero for invalid pixels,
matching `scripts/dataset_collection/feelsight_writer.py`. `time` contains monotonic
seconds since episode creation, retaining pause gaps. Joint arrays use physical
index/middle/ring/thumb order; ROS thumb/index/middle/ring and policy orders are
converted explicitly. `allegro.target_joint_state` records commands alongside
`joint_state`. The coordinate frame is the stationary hand base, so `base_pose` is
identity and `finger_poses` are URDF forward kinematics in that frame. They are
model estimates, not independently tracked fingertip poses.

![Allegro hand joint-and-link diagram with hand-base axes, OpenGL camera axes, and a camera viewing pyramid](images/hand_camera_coordinate_frames.png)

The diagram uses joint positions from the default
[`allegro_digit_left_custom.urdf`](../assets/allegro/allegro_digit_left_custom.urdf).
The posture and camera placement are illustrative, not a measured calibration.
Frame **B** is the URDF's `base_link`, near the middle finger's base joint at the
top of the palm. That joint (`joint_4_0`) is at `(0, 0, 0.0007)` meters in B, so
the base origin is 0.7 mm below it along Z. In this hand model, +X points out of
the palm toward the grasping side, +Y across the palm toward the side opposite
the thumb, and +Z toward the extended fingers.

Frame **C** is the RealSense color-camera optical frame, using **OpenGL axes**:
+X points image-right, +Y image-up, and **−Z is the viewing direction**. Depth
is aligned to color, so calibrate this optical frame relative to `base_link`.
The stored transform `T_BC` maps camera coordinates into hand-base coordinates:

```text
p_B = R_BC @ p_C + t_BC
```

Here `t_BC` is the camera origin's position in B (meters), and the columns of
`R_BC` are the camera axes expressed in B. If calibration supplies the reverse
transform (hand base to camera), invert it before supplying `realsense_pose`.
The recorder repeats the supplied pose for every frame, so the camera must
remain fixed relative to the hand base during recording.

Raw cameras do **not** supply object pose, object mesh, hand/object segmentation,
tactile depth, or contact masks. Those image directories are absent, object poses
are NaN, and the unavailable fields are listed in `capture.unavailable`. Unknown
RealSense poses are also NaN; unknown DIGIT calibration is null. Consequently this
raw capture requires calibration and label/depth preprocessing before use by a
NeuralFeels loader that requires all simulator-export fields. Missing labels are
never replaced by fabricated zero masks or identity camera/object poses.

A calibration JSON file, produced by **Calibrate camera…** or selected in Settings,
may contain:

- `realsense_pose`: a rigid 4×4 **OpenGL camera-to-hand-base** transform. An OpenCV
  camera-to-base transform converts by right-multiplying `diag(1,-1,-1,1)`.
- `digit_info`: the existing Feelsight dictionary with `intrinsics`
  (`w,h,fx,fy,cx,cy` for the saved portrait images), `depth_scale`, and `cam_dist`.
  Supplying it records calibration; it does not reconstruct tactile depth.
  Its width and height must match the selected DIGIT portrait resolution; switching
  QVGA/VGA requires matching calibration or clearing the optional calibration path.

By default, **Require camera calibration for RGB-D collection** prevents collection
without `realsense_pose`. Uncheck it explicitly in Settings for uncalibrated raw
diagnostic capture. ArUco-generated JSON also contains `camera_calibration` with
camera/profile identity, hand side/URDF hash, marker reference/placement, observations
and quality statistics. The GUI checks it against the live setup before collection;
the recorder checks camera/profile identity on every saved frame. The full
calibration is copied into each episode's `capture.calibration`. Manual legacy
matrices remain supported without the additional identity checks.

RealSense color intrinsics and distortion coefficients come from the active SDK
profile and are saved automatically. The RGB images are not undistorted. Camera
handling follows the SDK's [align-depth-to-color example](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/examples/align-depth2color.py)
and [device configuration API](https://realsenseai.github.io/librealsense/python_docs/_generated/pyrealsense2.config.html).

Images and temporary individual depth arrays are written as frames arrive. Saving
packs depth using a disk-backed array so image memory does not grow with episode
length. Small per-frame metadata remains in memory. During finalization disk space
must accommodate the temporary depth stack and final archive as well as the raw
depth frames (approximately three times the depth data). `data.pkl` is published
only after the archive is complete. An interrupted episode keeps `.inprogress`,
images, `depth_frames/*.npy`, and sample JSON journals for manual recovery; it is
not automatically resumed or considered complete. Cancel removes that episode.

## Testing ArUco markers on the lemon

The [A4 marker sheet](../output/pdf/feelsight_lemon_aruco.pdf) uses OpenCV
`DICT_4X4_50`. ID 0 stays on the palm. The GUI still records raw images and
leaves `object.pose` as NaN. Test visibility before calibrating a full set.

1. Print at **100% / Actual size** on thin matte white adhesive paper. Verify the
   50 mm ruler. Start with set A (IDs 1–12). Each black square measures 12 mm
   across, with a 2 mm white margin on all sides. At the recorded focal length
   of 615 px and a surface depth of 315 mm, it spans about 23 px head-on
   (`fx * side / depth`), or only 16 px across the compressed direction at 45°.
   The palm calibration tool requires 40 px per edge and a stationary reference.
   Leave that calibration separate.
2. For a lemon close to the unscaled YCB mesh (about 69 × 54 × 54 mm), center
   two bands about 12 mm either side of the midpoint along the long axis.
   Stagger them by half a spacing as shown on the sheet. Skip the tips and
   frequent DIGIT contact areas. Try a single sticker first. On this mesh the
   surface typically drops about 1.2 mm from the center tangent plane to a
   12 mm black square's corners. Keep the codes flat and fixed. If they wrinkle,
   try set B (9 mm) with a higher supported RGB resolution and recalibrate the
   camera. Set C (15 mm) needs more flat space. Watch for slipping, changes in
   grip and sticker edges in the tactile images.
3. Remove unused tags from view. Record a short rotation at deployment speed,
   save the episode, then run the following from the repository root with the
   actual episode path. Use `--size-mm 9` or `--size-mm 15` for the other sets.

```bash
python3 scripts/feelsight_lemon_markers.py check data/feelsight_real/ycb_014_lemon/04
```

The check counts frames with zero, one or multiple distinct IDs from the chosen
set. It reads the front JPEGs without modifying the recording. Frequent gaps
call for a better view, more light to reduce motion blur, or a second synchronized
camera. The optional `sheet` command regenerates the PDF using ReportLab.

### From detections to pseudo-ground-truth poses

The printed diagram is a placement suggestion. Each mounted corner needs a
measured 3D position in a shared object frame. One way is to fix the marked
lemon beside a metric calibration board and photograph both from overlapping
calibrated viewpoints. Use the board to recover camera poses, triangulate the
four outer black corners per ID in decoded order, and check reprojection on
held-out views. Register this map to the mesh frame at the physical scale for
YCB comparisons. Repeat if a tag moves.

For each saved RGB image, use its intrinsics and distortion to fit a single pose
from all mapped corners with robust PnP, then refine the inliers. See
[OpenCV's guide to 3D marker layouts](https://docs.opencv.org/4.13.0/db/da9/tutorial_aruco_board_detection.html).
Convert the OpenCV object-to-camera result to hand-base coordinates in meters.

```python
T_base_object = data["realsense"]["front"]["pose"][i] @ np.diag([1, -1, -1, 1]) @ T_camera_cv_object
```

For a conservative first pass, require at least two well-separated, consistent
tags. Check positive depth, per-tag reprojection errors, RGB-D alignment and
temporal jumps. A single small planar tag can give ambiguous rotations. Keep
timestamps, inlier IDs, residuals and a validity mask alongside the poses in a
separate file. Leave rejected frames unlabeled. The visibility check does not
implement this calibration or pose fit.

If stickers alter contacts or the RGB model could learn to read the labels,
consider synchronized multi-view RGB-D tracking with a measured mesh.
[FeelSight used three views for its reference trajectory](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/Archive/EECS-2025-158.pdf#page=89).
For a nearly symmetric lemon, verify rotation about the long axis independently.

## Validation

```bash
python -m unittest discover -s tests -p 'test_deployment_capture.py' -v
python -m unittest discover -s tests -p 'test_aruco_calibration.py' -v
python -m unittest discover -s tests -p 'test_deployment.py' -v
python -m unittest discover -s tests -p 'test_realsense_process.py' -v
```

These cover timestamp matching, stale/missing streams, pause/resume, saved joint
and depth conventions, episode isolation, failure cleanup, mocked RealSense
alignment/selection, the existing deployment controller, and real spawned camera
processes with simulated native hangs that hold Python's interpreter lock. Physical camera
throughput and hand motion need validation on the connected deployment rig.
