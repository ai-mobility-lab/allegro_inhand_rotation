Follow-up: at the user's request, copied `digit_info` from the original `neuralfeels/data/feelsight_real/pear/00/data.pkl` into all four lemon episodes and `outputs/feelsight_camera_calibration.json`. Episode `capture.calibration` now includes the same values, and `digit_info.calibration` was removed from `capture.unavailable`. Original metadata backups and source provenance are retained under `outputs/digit_calibration_backup_*`. Reload verification confirmed that the remaining episode metadata and arrays are unchanged. This resolves the missing-calibration fields using the original dataset's values; it is not a new sensor calibration measurement. Collection/synchronization code was not changed.

The audit below describes the recordings **before that calibration update**. Audit performed 2026-12-16. The lemon captures were structurally intact raw recordings, but were not directly compatible with the stock NeuralFeels pipeline. The main missing non-ground-truth data was DIGIT calibration. There are also loader kinematics mismatches and a few sensor/timing issues described below.

**Scope and evidence**

Compared all four episodes in `data/feelsight_real/ycb_014_lemon`, all 19 episodes in `data/feelsight_sim`, and all 30 episodes in `../neuralfeels/data/feelsight_real`.

For the lemon recordings, checked every JPEG by decoding it, every depth pixel, all joint/pose/time arrays, every sample journal, receipt timestamps, and saved RealSense device timestamps. Recomputed all saved fingertip poses from the recorded URDF and checked its calibration hash. For the reference datasets, checked every episode's metadata, image index sets, depth archive shapes/scales, first/middle/last images in each stream, and the first depth frame of each camera. Reference depth streams and JPEGs were sampled, not exhaustively decoded.

Detailed measurements and audit scripts are in [outputs/feelsight_dataset_audit_20261216](../outputs/feelsight_dataset_audit_20261216). The scripts are analysis snapshots, use local paths, and write temporary results under `/tmp/feelsight_audit`.

| Episode | Frames per stream | First-to-last duration | Actual rate | Maximum receipt-time skew | Maximum frame interval |
|---|---:|---:|---:|---:|---:|
| 00 | 889 | 55.481 s | 16.005 Hz | 32.85 ms | 189.98 ms |
| 01 | 892 | 55.820 s | 15.962 Hz | 33.67 ms | 159.88 ms |
| 02 | 834 | 52.150 s | 15.973 Hz | 32.06 ms | 100.00 ms |
| 03 | 733 | 45.740 s | 16.003 Hz | 33.27 ms | 100.05 ms |

**Missing calibration: confirmed loader blocker**

All four lemon episodes have:

```python
digit_info = {"intrinsics": None, "depth_scale": None, "cam_dist": None}
```

Every original real episode contains the same reference values:

```python
digit_info = {
    "intrinsics": {
        "w": 240, "h": 320,
        "fx": 277.1281292110204, "fy": 277.1281292110204,
        "cx": 120.0, "cy": 160.0,
    },
    "depth_scale": 33333.33334,
    "cam_dist": -0.022,
}
```

The lemon DIGIT JPEGs are also 240×320 pixels, so the reference resolution matches. However, matching resolution does not establish that the optical calibration, gel distance, or depth-prediction scale is correct for these sensors. Use the original values as an explicit reference configuration only after validating the physical setup and predictor convention; do not copy the simulation calibration, whose focal lengths are `330` and `586.6667` and whose depth offset is approximately `-0.01793037` m.

This calibration is needed even with predicted tactile depth: [NeuralFeels sensor.py](../../neuralfeels/neuralfeels/modules/sensor.py) calls `set_intrinsics()` at line 447 and divides by `depth_scale` at line 459 outside the ground-truth-depth branch. The current null intrinsics therefore prevent DIGIT sensor initialization. The capture explicitly records this omission in `capture.unavailable`; [deployment_capture.py](../scripts/dataset_collection/deployment_capture.py), line 231, supplies the null defaults.

**Stock NeuralFeels kinematics: confirmed compatibility mismatch**

The saved lemon joint vectors use physical index/middle/ring/thumb order. The saved `finger_poses` are consistent with those vectors and `allegro_digit_left_custom.urdf`: recomputation differs by at most `2.23e-16`, and the URDF SHA-256 matches the calibration metadata in every episode. This is not evidence of corrupted joint values.

However, the stock [NeuralFeels Allegro loader](../../neuralfeels/neuralfeels/modules/allegro.py) ignores `finger_poses`, hard-codes `allegro_digit_left_ball.urdf` at line 35, and swaps the first and third joint blocks at lines 84–89. In that stock URDF, joint 0 is already on the physical index side. Applying the stock loader's named-joint assignment to these physical-order vectors gives different camera poses from the saved model:

- Index/ring camera-center differences: episode medians approximately **17–24 mm**, maximum **44.84 mm** across the recordings.
- Thumb camera orientation differs by **59.99°**, and its camera center by **2.13 mm**. The stock thumb fixed joint uses `rpy="0 0 1.047"`; the capture URDF uses `rpy="0 0 0"`.
- Repeating the stock-URDF calculation without the index/ring swap makes the three non-thumb poses match the capture model. The thumb mounting difference remains.

These figures come from explicit URDF-chain calculations reproducing the stock named-joint assignment and tip-to-camera transform, not an end-to-end Torchkin run. A compatible consumer should use the capture URDF and declared physical joint ordering, or consume the saved tip poses with the documented tip-to-camera transform. Do not blindly swap the stored arrays: their present ordering agrees with the capture metadata and local export convention. Independently verifying the physical DIGIT mounting still requires a calibration measurement.

**Depth and synchronization issues**

RealSense depth contains sparse implausibly distant measurements. Across all four recordings, **1,928 pixels in 36 frames** encode distances above 10 m; the maximum is **65.535 m**, corresponding to the maximum raw 16-bit reading at the saved 0.001 m sensor scale. These are raw sensor outliers, not a global sign or unit error.

| Episode | Pixels above 10 m | Affected frames | Maximum distance |
|---|---:|---:|---:|
| 00 | 420 | 8 | 65.535 m |
| 01 | 688 | 6 | 61.695 m |
| 02 | 252 | 14 | 65.535 m |
| 03 | 568 | 8 | 65.535 m |

For example, episode 03, frame 366 contains a 65.535 m measurement. Filter implausible ranges before reconstruction while preserving the raw recording. The stock vision sensor already uses a 0.7 m cutoff, which should reject these values on that path. Whole-image invalid-zero fractions average 22.76%, 22.78%, 23.51%, and 22.92%; zero holes are normal for this sensor and also occur in the original data.

Episode **01 frames 834 and 869** have color timestamps **33.3748 ms later** than the paired depth timestamps. All other saved RGB/depth pairs differ by approximately 0.017 ms. Spatial alignment does not correct this one-frame temporal offset. These two pairs merit exclusion or explicit handling for motion-sensitive reconstruction. [realsense_process.py](../scripts/dataset_collection/realsense_process.py), lines 53–70, records the two device timestamps but does not reject mismatched pairs.

The requested rate is 20 Hz, but all episodes record approximately 16 Hz, with median intervals near 60.5 ms. The simulation data is uniformly 20 Hz; original real episodes average 27.2–28.2 Hz. The saved times themselves are correct and strictly increasing: `time[i]` exactly equals joint receipt time minus episode start time. Consumers must use those times rather than assume 50 ms steps. One contributor is [deployment_capture.py](../scripts/dataset_collection/deployment_capture.py), lines 326–328: the next deadline is set one period after writing the current frame, so write time is added to the requested period.

All source receipt times increase without reuse, and their total skew stays below the configured 50 ms tolerance. This validates receipt-time matching, not simultaneous exposure. DIGIT metadata contains serials but no device exposure timestamps/frame IDs. The recorded ROS and RealSense global timestamps indicate joint stamps approximately 30 ms later than color stamps at the median, reaching 53.5 ms. Different timestamp semantics limit interpretation of that comparison; it is not proof of equivalent exposure-time offsets for every sensor.

**Minor joint-limit excursions**

All joint states and command targets are finite. Relative to the capture URDF limits, the measured states have these small excursions; joint indices below refer to the saved 16-element physical-order vector:

- Episode 01: joint 7 falls to `-0.229091` vs lower limit `-0.227` once; joint 15 falls to `-0.166751` vs `-0.162` in 29 samples.
- Episode 02: joint 12 reaches `1.400585` vs upper limit `1.396` in 3 samples; joint 15 falls to `-0.168921` in 13 samples.
- Episode 03: joint 15 falls to `-0.168912` in 17 samples.
- Episode 00: no violations.

The largest excursion is 0.00692 rad (0.397°), consistent with a small real-hardware/model discrepancy rather than an obvious unit/order error. Preserve measured feedback and account for this if a downstream validator enforces exact simulated joint limits. Median absolute feedback-to-command differences are approximately 0.025–0.027 rad; the largest is 0.1774 rad. Feedback and targets should not be expected to match exactly.

**Format comparison and expected differences**

| Item | Lemon real | Local simulation | Original real | Assessment |
|---|---|---|---|---|
| Top-level required fields | `object`, `allegro`, `digit_info`, `realsense`, `time`; extra `capture` | Same five core fields | Same five core fields | Core keys present |
| Joint state | `(N,16)` | `(N,16)` | `(N,16)` | Matching shape; finite lemon values |
| Saved fingertip poses | `(N,4,4,4)` | Same effective shape | Absent | Optional extension; valid transforms, not camera poses |
| Hand base pose | Identity `(4,4)` | World-frame transform | World-frame transform | Valid hand-base coordinate choice |
| DIGIT RGB | Four fingers, 240×320 | Four fingers, 240×320 | Four fingers, 240×320 | Matching layout and resolution |
| DIGIT depth/contact masks | Absent | Present | Absent | Expected for raw real data; predict them from RGB |
| RGB-D cameras | `front` only | Nine views | `front-left`, `back-right`, `top-down` | Hardware coverage difference; configure the consumer for `front` |
| RGB-D resolution | 640×480 | 640×480 | 640×480 | Matching |
| Depth archive | `depth`, `depth_scale`; float32 negative meters × 1 | Same convention | uint16 × approximately -0.000607 | Equivalent decoded sign/units; no conversion needed |
| Camera pose | `(N,4,4)`, constant | `(N,4,4)` | `(4,4)` | Loader explicitly accepts both shapes |
| Camera intrinsics | Valid SDK `w,h,fx,fy,cx,cy` | Simulation calibration | Real calibration plus distortion terms | Values must differ between cameras |
| Distortion | Separate metadata, all five coefficients zero | No distortion terms | `k1,k2,p1,p2` inside intrinsics | Stock loader ignores separate metadata, but zero coefficients make no numerical difference here |
| RGB segmentation | Absent | Present | Absent | Expected; use predicted segmentation |
| Object pose | All NaN | Finite trajectory | Finite trajectory | Unavailable label, explicitly declared; see below |
| Object mesh | `None` | `None` | Historical absolute URDF path | No new mismatch against simulation; reference path is not portable |
| Ground-truth SDF | Absent | Present | Present | Needed for ground-truth evaluation, not raw sensor recording |

Object pose and SDF are not exclusively simulation data: the original real benchmark supplies them too. Their absence is reasonable for this raw capture and was not counted as a sensor-recording defect. Nevertheless, stock evaluation cannot treat NaN object poses as usable labels. In [trainer.py](../../neuralfeels/neuralfeels/modules/trainer.py), line 307 initializes pose/SLAM tracking from the ground-truth pose; mapping also uses the ground-truth trajectory. Supply an independently estimated initialization and a mode that handles unavailable labels, or provide valid reference trajectories for evaluation. Filling poses with identity would invent labels.

**Checks that passed and limits of verification**

All **3,348 synchronized samples**, **16,740 JPEGs**, and **3,348 depth frames** are present. Image indices are exactly `0..N-1`; no JPEG decode failures or byte-identical duplicate images occurred within a stream. All sample journals agree with the final pickle for joints, command targets, time, source timestamps, and device metadata. Depth arrays have exactly `(N,480,640)` elements with no NaN, infinity, or positive values. The only deliberately nonfinite pose field is `object.pose`.

Base, fingertip, and RealSense transforms have valid homogeneous last rows, orthonormal rotations, and determinant +1 to numerical precision. All episodes share the same saved camera calibration. Its recorded fit uses 30/30 inliers, 0.0227 px reprojection RMS, 0.460 mm translation spread, and 0.070° rotation spread. These validate the recorded calibration's internal consistency, not absolute physical accuracy or whether the camera moved later. Physical serial-to-finger assignment, marker placement, and actual DIGIT mounting cannot be proven from these files alone.

The practical priorities are to supply validated DIGIT calibration, adapt the consumer to the captured hand model/order and available camera, explicitly handle unavailable object labels, and apply depth/timing quality filters. The raw files themselves do not need wholesale format conversion.
