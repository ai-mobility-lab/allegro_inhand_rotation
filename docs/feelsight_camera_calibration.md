# ArUco camera-to-Allegro calibration

Use the **V4 left palm — align full-size paper outline** preset. Print the supplied
palm-shaped sheet, cut its outline, and align it directly to the fixed palm cover.
The GUI supplies the marker position and orientation automatically. **The standard
procedure requires no marker-to-robot transform measurements or XYZ/RPY entry.**

The marker sits on the **flat palm cover below the index and middle fingers**, on
the grasping side of the hand. This gives it a fixed reference independent of finger
posture. The printed thumb cutout and widely separated top/wrist edges locate the
sheet and make a rotated or shifted placement easier to spot.

This preset is for the **stock V4 left palm-cover geometry shipped in this repo**,
including the default DIGIT left-hand task. The GUI checks the base-link mesh and
its visual transform before offering it. The physical cover must match the printed
outline and let the sheet lie flat; covers with added padding or a different shape
need a corresponding placement template. The preset is not mirrored for right hands.
See [Wonik's V4 technical information](https://www.allegrohand.com/sub/tech/t.php?idx=2)
for hardware context. The exact outline/pose below are derived from this repository's
[base-link mesh](../assets/allegro/meshes/allegro/base_link_left.obj) and
[default URDF](../assets/allegro/allegro_digit_left_custom.urdf).

## 1. Print the palm alignment sheet

- **Print:** [A4 palm-template PDF — 30 mm marker](calibration/allegro_v4_left_palm_aruco_4x4_50_id0_30mm.pdf).
- Alternative vector print sheet: [A4 SVG](calibration/allegro_v4_left_palm_aruco_4x4_50_id0_30mm.svg).
- [Placement-sheet preview](calibration/allegro_v4_left_palm_aruco_4x4_50_id0_30mm.png).

![Full-size left palm-cover outline with A top, B wrist and C thumb-cutout alignment references](calibration/allegro_v4_left_palm_aruco_4x4_50_id0_30mm.png)

1. Print the PDF on **one sheet of plain, matte office paper, approximately 80 gsm**.
   Use A4, **Actual size / 100%**, and disable **Fit to page**, scaling and mirroring.
   Print directly on paper; the preset assumes approximately 0.10 mm paper thickness.
2. Check the printed **50 mm ruler** and **30 × 30 mm outside black square** with a
   ruler. This checks the printer scale only; no robot coordinates are measured.
   If either is wrong or horizontal and vertical scales differ, correct the print
   settings and reprint. Keep the preset's 30 mm size fixed.
3. Cut carefully along the **center of the thin outer palm-contour line**, including
   the entire inward thumb cutout. Aim to follow the line within about 0.25 mm.
   Retain the whole palm-shaped piece, including the narrow wrist extension. Do not
   cut out just the marker square, trim off the wrist extension, or leave a paper
   bridge across the thumb opening.
4. Keep the black square clean, with its **5 mm white quiet zone** on all sides.
   No tape, pencil marks or finger should cover that zone. Labels and contour lines
   on the supplied sheet are placed outside it.

The preset uses **`DICT_4X4_50`, ID `0`, 30 mm black side**. The complete outline is
part of the placement tool: the earlier standalone 40 mm marker is for custom
fixtures and cannot be substituted here. Regenerate the palm sheet with:

```bash
python scripts/generate_feelsight_aruco.py --placement palm --output-dir docs/calibration
```

**Export print files…** in the calibration window exports the same sheet when the
palm preset is selected.

## 2. Prepare the hand and identify its edges

Pause rotation and save/cancel the current episode. Remove the manipulation object.
Arrange the fingers with your existing controls so the palm is visible and the paper
can be fitted without touching moving links. Do this **before** attaching the sheet.
The calibration window requests a policy pause and disables this GUI's motion
commands; a paused controller continues to hold its last target.

Look at the **grasping/palm face**, with the fingers above and the wrist below:

- **A — central top edge:** the short, straight, horizontal section of the fixed
  palm cover immediately below the middle finger. It lies between the two sloping
  upper shoulders. The printed A edge is this 36 mm segment. Use the cover edge,
  not the movable finger knuckle or a gap between finger links.
- **B — wrist edge:** the straight, lowest edge of the same fixed palm cover,
  closest to the wrist/mount. Use the cover itself, not the robot-arm adapter,
  mounting flange, or a nearby seam. This edge is 95 mm below A in the model.
- **C — thumb cutout:** the large inward opening for the thumb assembly. In the
  sheet's printed/front view it opens to the **left**. Its long inner edge slopes
  slightly; follow that shape rather than trying to make it vertical.

The thumb opening must appear on the same side as the print when viewed from the
palm. If it appears on the other side, do not flip or mirror the print to make it
fit: check hand side and which face you are looking at. The back cover is not this
preset's mounting surface.

## 3. Align and attach the sheet

1. Hold the piece with **A / FINGERS toward the fingers**, **B / WRIST toward the
   wrist**, and the **printed face outward toward the RealSense**. The paper's
   unprinted back rests directly on the stock flat palm cover.
2. Put the straight paper edge at **A flush with the corresponding central top
   cover edge**. Match both ends of the short straight segment to the points where
   the cover begins to slope. This sets the lateral position as well as height.
3. Keeping A aligned, lay the paper flat down the palm. The paper's straight
   **B bottom edge must be flush with the wrist-side bottom cover edge** at both
   ends. Do not tuck it under the cover or fold it over the edge.
4. Check **C**: the paper's thumb opening must track the cover's opening along its
   upper lip, long inner edge, and lower lip. The paper should not extend into the
   thumb opening. Also check that the outside curved shoulder follows the cover.
   **A, B and C must match at the same time**; matching just one edge is insufficient.
5. Hold the paper flat and secure it with small pieces of removable tape **across
   the perimeter**, away from the marker and its white margin. Recheck A/B/C after
   each piece. Keep tape and paper clear of joints. Use the palm cover as the flat
   backing; do not put cardboard, a plate, foam tape, spacers or folded tape under
   the sheet. Do not bend the marker around a housing edge or screw head.
6. Check from a shallow side angle that the whole marker region lies flat, with no
   curl, trapped air or raised adhesive. If the cover is not flat there, or the full
   outline does not fit, this physical hand does not meet the preset assumptions.
   Do not force the fit or change the preset's coordinates to compensate by eye.
7. Position the camera so all four black corners and white margins are visible.
   Aim for a view about **15–30 degrees away from face-on** by adjusting the camera
   before calibration. Keep the paper flush with the cover. Its shortest black
   edge must span at least 40 image pixels; use sufficient RGB resolution/distance.
   Leave the camera and hand base fixed once ready to capture.

The marker ends up on the upper solid palm area toward the index/middle fingers,
clear of the thumb opening. There is no marker-placement step involving a pinch
or a freely positioned bracket.

## 4. Capture in the GUI

Install the additional OpenCV dependency in the deployment environment:

```bash
python -m pip install -r feelsight_gui_requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2.aruco, 'ArucoDetector'))"
```

OpenCV must be at least 4.7 with `cv2.aruco.ArucoDetector`. OpenCV's pip distributions
all provide the same `cv2` module; keep one of them in an environment. If an
existing compatible OpenCV install supplies ArUco, it can be used directly.
Calibration uses the existing camera stream and opens no second RealSense pipeline.

1. Launch `scripts/collect_deployment_feelsight_gui.py` normally. In **Settings**,
   enable RealSense and choose the serial and resolutions you will record with.
   Wait for a fresh RGB preview. Calibrate using the full-resolution color frames;
   the smaller on-screen preview does not change intrinsics or corner measurements.
2. Click **Calibrate camera…**. Wait for the policy to pause. The window remains
   usable with `--preview-only`; that mode needs neither a checkpoint nor ROS, but
   cannot show the measured-joint overlay or collect episodes.
3. Select **V4 left palm — align full-size paper outline** (the default for the
   matching left-hand model). Dictionary, ID and size are locked to the sheet;
   position/orientation inputs are hidden. Check **Printed at 100%; A/B/C match the
   stock cover and the paper lies flat (no backing/spacer)** after fitting the sheet.
4. Inspect the live marker outline. Axes are X red, Y green, Z blue. The normal
   should point out of the printed face. Only one marker with the selected ID
   should be visible. Improve focus, lighting and view angle until detection is
   steady.
5. Click **Capture 30 frames**. This accepts distinct fresh frames over several
   seconds, with a 20-second timeout. It rejects tiny markers, excessive
   reprojection error, invalid poses and substantially different planar solutions
   with almost equal image error. Keep everything fixed while sampling.
6. Review the quality line and cyan projected hand joint chains. With fresh ROS
   feedback, they should follow the real finger structure; joint centers lie
   inside the surfaces, so the lines are not a silhouette or contact prediction.
   If all fingers shift together, recheck A/B/C alignment, paper flatness, print
   scale and camera placement. If individual fingers disagree, check joint order,
   encoder offsets, hand side and URDF geometry.
7. **Save & use calibration…** writes JSON and selects it in the GUI settings.
   It preserves existing DIGIT calibration fields. Normal file-dialog overwrite
   confirmation applies to an existing file. The final JSON is replaced atomically.
8. Remove the paper and tape without disturbing the camera or hand mounting.
   Install the manipulation object, reset the grasp as appropriate, and start
   collection. Calibration does not automatically resume motion or recording.

The default **Require camera calibration for RGB-D collection** setting prevents
starting RGB-D collection without `realsense_pose`. Generated calibrations also
check live serial, color intrinsics/distortion, hand side and URDF content. You may
explicitly uncheck this setting for raw diagnostic collection; without a pose, the
recorder continues to mark the camera transform unavailable. Manual legacy JSON
containing only `realsense_pose` remains supported, but lacks identity/profile checks.

## 5. Quality checks and reuse

Current acceptance limits are **40 pixels** for the shortest marker edge and
**1 pixel RMS** corner reprojection error per frame. Two IPPE candidates separated
by more than 5° but less than 0.1 px reprojection error are rejected as ambiguous.
Of 30 observations, at least 70% must agree within 10 mm/5° of the robust center;
at least 15 samples are always required. Accepted poses must have at most **3 mm
translation RMS** and **2° rotation RMS** spread. The result includes all measured
corners, per-frame poses and errors, and inlier flags for inspection.

These limits assess image fit and repeatability, **not absolute accuracy** of the
marker-to-base reference. For example, a 1% marker-size error can produce roughly
1% distance error; a 1° reference orientation error at a 30 cm camera distance
can shift the recovered camera origin by about 5 mm. A low reprojection residual
does not detect either mistake. The preset uses nominal mesh geometry and a
nominal 0.10 mm paper layer; it is not a factory-measured calibration of your
particular hand. Inspect the projected hand landmarks, then remove/refit the sheet
and repeat capture to check placement repeatability. Low numerical jitter alone
cannot establish absolute accuracy. Physical placement has not been tested on this
rig; the code and template have been checked against the repository geometry.

Recalibrate after moving/remounting the camera or hand base, changing the RGB
profile/intrinsics, switching camera serial, or changing hand side/URDF. The
software detects metadata changes; it cannot detect a camera bumped on its mount.
If the entire hand moves on a robot arm relative to a stationary camera during
recording, one fixed transform is insufficient: per-frame arm/base tracking would
be needed. That is outside this fixed-base collector's calibration workflow.

Supported color distortion is OpenCV-compatible Brown–Conrady, no distortion,
or RealSense inverse/modified Brown–Conrady **with all-zero coefficients**. Nonzero
inverse/modified models and other models are rejected explicitly because they
cannot be passed to OpenCV as ordinary Brown–Conrady coefficients. Use an
appropriate rectified/zero-distortion or Brown–Conrady color profile; do not edit
the metadata to pretend distortion is zero. Raw recorded images remain unchanged.
Downstream NeuralFeels preprocessing must also account for any nonzero distortion
before treating the saved RGB-D pair as a pure pinhole camera.

## Preset position and orientation (supplied automatically)

These values document the preset; users do **not** measure or type them. In the
active URDF's `base_link`, the modeled palm front surface is at X = 11.30 mm.
The preset includes a nominal 0.10 mm paper layer:

| Property | Preset |
| --- | --- |
| Marker center XYZ in hand base | **(11.40, 25.00, -30.00) mm** |
| Marker +X / printed right | Hand-base +Y |
| Marker +Y / printed up | Hand-base +Z |
| Marker +Z / outward normal | Hand-base +X |
| Roll, pitch, yaw | **(90, 0, 90) degrees**, `Rz @ Ry @ Rx` |
| Black-square side | **30 mm** |

The GUI uses this marker-to-base matrix (translations in meters):

```text
T_BM = [[0, 0, 1,  0.0114],
        [1, 0, 0,  0.0250],
        [0, 1, 0, -0.0300],
        [0, 0, 0,  1.0000]]
```

The geometry comes from the flat +X cover perimeter of
`assets/allegro/meshes/allegro/base_link_left.obj`, transformed using the URDF's
base visual rotation of approximately -90 degrees about X. The template marker
center is 25 mm toward +Y from the middle-finger centerline and 30 mm below A.
The code verifies the mesh content, scale, base visual offset/rotation and hand
side before enabling this preset. The nominal placement ID and paper assumption
are saved in `camera_calibration.marker.placement` for each calibration.

**Custom fixture reference (advanced)** remains available for existing calibrated
fixtures. It accepts a supplied `marker_to_hand` matrix or `corners_in_hand_m` JSON
(the latter in printed TL/TR/BR/BL order, meters). This is an alternative workflow;
the palm-sheet procedure above does not use it. For standalone custom print files,
use `--placement custom --length-mm 40` and that fixture's corresponding reference.

## Transform and saved fields

The estimator uses OpenCV's [ArUco detector](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)
and [IPPE square pose estimation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html).
The local `../neuralfeels` checkout supplies the camera-pose conventions; the
palm-outline placement is a new workflow for this repository, not a claim to
reproduce NeuralFeels' original physical mount.

The detected OpenCV pose maps marker coordinates to the camera's right/down/forward
optical frame. FeelSight stores the right/up/backward OpenGL camera frame:

```text
T_Ccv_M = OpenCV marker pose
T_B_Cgl = T_B_M @ inverse(T_Ccv_M) @ diag(1, -1, -1, 1)
p_B = T_B_Cgl @ p_Cgl
```

`realsense_pose` is `T_B_Cgl`; it is repeated for every episode frame. The existing
negative-meter depth convention is preserved. `camera_calibration` stores the
method, timestamp, camera identity/intrinsics/distortion, hand side/URDF hash,
marker reference and quality statistics. The recorder copies this JSON content
into `capture.calibration`, so episodes do not depend on an external JSON remaining
unchanged. It rejects frames from a different camera/profile during recording.

This step calibrates RealSense extrinsics. DIGIT intrinsics/depth calibration,
tactile depth reconstruction, segmentation and object labels remain separate
dataset preparation steps; see [the collector guide](deployment_feelsight_gui.md).

## Software validation

```bash
python -m unittest discover -s tests -p 'test_aruco_calibration.py' -v
python -m unittest discover -s tests -p 'test_deployment_capture.py' -v
python -m unittest discover -s tests -p 'test_realsense_process.py' -v
```

The calibration tests exercise actual generated marker detection, perspective
projection, nonzero Brown–Conrady distortion, pose direction/OpenGL conversion,
palm-outline alignment datums/marker fit, preset compatibility, printed marker
size/center, custom-corner registration, outlier/instability rejection, profile mismatches,
GUI command guards and calibration propagation into a saved episode, without
commanding hardware.
