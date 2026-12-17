"""Stationary RealSense-to-hand calibration with a known ArUco reference.

T_AB maps B coordinates into A. OpenCV gives T_camera_marker; FeelSight needs
T_base_camera(OpenGL) = T_base_marker @ inv(T_camera_marker) @ CV_FROM_GL.
No ROS, SDK, GUI or robot commands are used here.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CV_FROM_GL = np.diag([1., -1., -1., 1.])
DEFAULT_DICTIONARY = "DICT_4X4_50"
DEFAULT_MARKER_ID = 0
DEFAULT_LENGTH_M = .04
MIN_SAMPLES = 15


def opencv():
    try:
        import cv2
        if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
            raise ImportError("ArucoDetector is unavailable")
        return cv2
    except ImportError as exc:
        raise RuntimeError("ArUco calibration needs OpenCV >= 4.7. Install feelsight_gui_requirements.txt; "
                           "keep only one OpenCV wheel in the environment.") from exc


def rigid_transform(value, name="transform"):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5, rtol=0)):
        raise ValueError(f"{name} must be a rigid 4x4 transform (translation in meters)")
    return pose


def marker_corners(length):
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Marker black-square side length must be finite and positive")
    # Required IPPE_SQUARE order: decoded top-left, top-right, bottom-right, bottom-left.
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float) * length/2


def marker_dictionary(name, marker_id):
    cv2 = opencv()
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: {name}")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    if not isinstance(marker_id, int) or not 0 <= marker_id < len(dictionary.bytesList):
        raise ValueError(f"Marker ID must be an integer in [0, {len(dictionary.bytesList)-1}]")
    return dictionary


def marker_reference(document, length):
    """Read a measured pose or fit all four black-square corners measured in base_link."""
    has_pose = document.get("marker_to_hand") is not None
    has_corners = document.get("corners_in_hand_m") is not None
    if has_pose == has_corners:
        raise ValueError("Reference JSON needs exactly one of marker_to_hand or corners_in_hand_m")
    if has_pose:
        return rigid_transform(document["marker_to_hand"], "marker_to_hand")
    measured = np.asarray(document["corners_in_hand_m"], dtype=float)
    if measured.shape != (4, 3) or not np.isfinite(measured).all():
        raise ValueError("corners_in_hand_m must be four finite XYZ points: TL, TR, BR, BL")
    source = marker_corners(length)
    center = measured.mean(axis=0)
    u, singular, vt = np.linalg.svd(source.T @ (measured-center))
    if singular[1] < length**2 * .1:
        raise ValueError("Measured marker corners are degenerate")
    rotation = vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T
    residual = np.linalg.norm(source @ rotation.T + center-measured, axis=1)
    if residual.max() > .001:
        raise ValueError("Measured corners disagree with a square of the entered size by more than 1 mm")
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, center
    return result


def camera_model(info):
    """Use the actual color intrinsics; never silently interpret non-OpenCV distortion."""
    intr = info["intrinsics"]
    values = np.array([intr[k] for k in ("w", "h", "fx", "fy", "cx", "cy")], dtype=float)
    if not np.isfinite(values).all() or np.any(values[:4] <= 0):
        raise ValueError("Invalid RealSense color intrinsics")
    matrix = np.array([[intr["fx"], 0., intr["cx"]], [0., intr["fy"], intr["cy"]], [0., 0., 1.]])
    distortion = info.get("distortion")
    if not isinstance(distortion, dict):
        raise ValueError("RealSense color distortion metadata is missing; reconnect the camera")
    coeffs = np.asarray(distortion["coeffs"], dtype=float)
    model = distortion["model"].split(".")[-1].lower()
    if coeffs.shape != (5,) or not np.isfinite(coeffs).all():
        raise ValueError("Invalid RealSense distortion coefficients")
    if model == "none":
        return matrix, np.zeros(5)
    if model == "brown_conrady":
        return matrix, coeffs
    if model in ("inverse_brown_conrady", "modified_brown_conrady") and np.all(coeffs == 0):
        return matrix, coeffs
    raise ValueError(f"Unsupported nonzero color distortion: {model}. Use a rectified/zero-distortion "
                     "or Brown-Conrady color profile; do not discard the coefficients.")


def camera_signature(info):
    return {k: copy.deepcopy(info[k]) for k in ("serial", "intrinsics", "distortion")}


def hand_signature(urdf, side):
    return dict(hand_side=side, urdf_sha256=hashlib.sha256(Path(urdf).read_bytes()).hexdigest(),
                urdf=str(urdf), base_frame="base_link")


def check_calibration_context(calibration, info, hand=None):
    """Generated calibrations are bound to the camera/profile and the hand model."""
    if "realsense_pose" not in calibration:
        raise ValueError("Calibrate the camera first, or select a calibration JSON in Settings")
    rigid_transform(calibration["realsense_pose"], "realsense_pose (OpenGL camera-to-hand-base)")
    metadata = calibration.get("camera_calibration", {})
    if "camera" in metadata and metadata["camera"] != camera_signature(info):
        raise ValueError("Calibration camera serial/intrinsics/distortion differ from the live stream; recalibrate")
    if hand is not None and "hand" in metadata:
        for key in ("hand_side", "urdf_sha256"):
            if metadata["hand"].get(key) != hand.get(key):
                raise ValueError("Calibration hand side/URDF differs from the current hand; recalibrate")


@dataclass
class Observation:
    camera_from_marker: np.ndarray
    corners: np.ndarray
    reprojection_px: float


def estimate_square(corners, length, matrix, distortion, max_error_px=1., min_side_px=40.):
    cv2 = opencv()
    points = marker_corners(length)
    corners = np.asarray(corners, dtype=float).reshape(4, 2)
    if not np.isfinite(corners).all():
        raise ValueError("Nonfinite marker corners")
    if np.min(np.linalg.norm(corners-np.roll(corners, 1, axis=0), axis=1)) < min_side_px:
        raise ValueError(f"Marker too small: each side must span at least {min_side_px:g} pixels")
    count, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, corners, matrix, distortion,
                                               flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = []
    for rvec, tvec in zip(rvecs, tvecs):
        rotation = cv2.Rodrigues(rvec)[0]
        translation = tvec.reshape(3)
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            continue
        if np.any((points @ rotation.T + translation)[:, 2] <= 0):
            continue
        if np.dot(rotation[:, 2], translation) >= 0:
            continue  # Printed face must face the camera.
        projected = cv2.projectPoints(points, rvec, tvec, matrix, distortion)[0].reshape(4, 2)
        error = float(np.sqrt(np.mean(np.sum((projected-corners)**2, axis=1))))
        candidates.append((error, rvec, tvec, rotation))
    candidates.sort(key=lambda entry: entry[0])
    if not count or not candidates:
        raise ValueError("No physically valid marker pose; try a more oblique view (about 15–30 degrees)")
    best = candidates[0]
    if len(candidates) > 1:
        angle = Rotation.from_matrix(best[3].T @ candidates[1][3]).magnitude() * 180/np.pi
        if angle > 5 and candidates[1][0]-best[0] < .1:
            raise ValueError("Ambiguous planar pose: use a more oblique view (about 15–30 degrees)")
    rvec, tvec = cv2.solvePnPRefineLM(points, corners, matrix, distortion, best[1].copy(), best[2].copy())
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.reshape(3)
    if np.any((points @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0):
        raise ValueError("Refined marker pose is behind the camera")
    projected = cv2.projectPoints(points, rvec, tvec, matrix, distortion)[0].reshape(4, 2)
    error = float(np.sqrt(np.mean(np.sum((projected-corners)**2, axis=1))))
    if not np.isfinite(error) or error > max_error_px:
        raise ValueError(f"Reprojection RMS {error:.2f} px exceeds {max_error_px:g} px")
    return Observation(pose, corners, error)


class MarkerDetector:
    def __init__(self, dictionary=DEFAULT_DICTIONARY, marker_id=DEFAULT_MARKER_ID, length=DEFAULT_LENGTH_M):
        cv2 = opencv()
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(marker_dictionary(dictionary, marker_id), parameters)
        marker_corners(length)
        self.dictionary, self.marker_id, self.length = dictionary, marker_id, length

    def detect(self, rgb, info):
        cv2 = opencv()
        matrix, distortion = camera_model(info)
        if rgb.shape[:2] != (info["intrinsics"]["h"], info["intrinsics"]["w"]):
            raise ValueError("RGB dimensions do not match color intrinsics")
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        indices = [] if ids is None else np.flatnonzero(ids.reshape(-1) == self.marker_id)
        if len(indices) != 1:
            raise ValueError(f"Need exactly one visible {self.dictionary} marker ID {self.marker_id}; found {len(indices)}")
        return estimate_square(corners[indices[0]], self.length, matrix, distortion)


def solve_calibration(observations, marker_to_hand, camera_info, detector, hand):
    """Reject outliers and unstable captures; average rotations on SO(3), not elementwise."""
    if len(observations) < MIN_SAMPLES:
        raise ValueError(f"Capture at least {MIN_SAMPLES} distinct accepted frames")
    marker_to_hand = rigid_transform(marker_to_hand, "marker_to_hand")
    poses = np.array([marker_to_hand @ np.linalg.inv(o.camera_from_marker) @ CV_FROM_GL for o in observations])
    translations = poses[:, :3, 3]
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    # Select a rotation medoid, so an occasional planar flip cannot drag the mean.
    angles = np.array([(r.inv() * rotations).magnitude() for r in rotations])
    medoid = np.argmin(np.median(angles, axis=1))
    keep = ((np.linalg.norm(translations-np.median(translations, axis=0), axis=1) <= .01)
            & (angles[medoid] <= np.deg2rad(5)))
    if keep.sum() < max(MIN_SAMPLES, np.ceil(.7*len(observations))):
        raise ValueError("Inconsistent poses: keep the camera, hand base and marker fixed, then recapture")
    mean_rotation = rotations[keep].mean()
    translation = translations[keep].mean(axis=0)
    translation_rms = float(np.sqrt(np.mean(np.sum((translations[keep]-translation)**2, axis=1))))
    rotation_rms = float(np.rad2deg(np.sqrt(np.mean((mean_rotation.inv()*rotations[keep]).magnitude()**2))))
    if translation_rms > .003 or rotation_rms > 2.:
        raise ValueError(f"Unstable calibration: translation RMS {translation_rms*1000:.2f} mm, "
                         f"rotation RMS {rotation_rms:.2f} deg; improve the view and recapture")
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = mean_rotation.as_matrix(), translation
    return dict(realsense_pose=pose.tolist(), camera_calibration=dict(
        method="opencv-aruco-known-reference-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        camera=camera_signature(camera_info), hand=hand,
        marker=dict(dictionary=detector.dictionary, id=detector.marker_id, length_m=detector.length,
                    marker_to_hand=marker_to_hand.tolist()),
        convention="T_base_camera_opengl = T_base_marker @ inverse(T_camera_opencv_marker) @ diag(1,-1,-1,1)",
        quality=dict(captured=len(observations), inliers=int(keep.sum()),
                     reprojection_rms_px=float(np.sqrt(np.mean([o.reprojection_px**2 for o, k in zip(observations, keep) if k]))),
                     translation_rms_m=translation_rms, rotation_rms_deg=rotation_rms),
        observations=[dict(camera_from_marker=o.camera_from_marker.tolist(), corners_px=o.corners.tolist(),
                           reprojection_rms_px=o.reprojection_px, inlier=bool(k)) for o, k in zip(observations, keep)]))


def save_calibration(path, result, existing=None):
    """Preserve DIGIT and other caller-supplied calibration fields; replace atomically."""
    payload = copy.deepcopy(existing or {})
    payload.update(result)
    rigid_transform(payload["realsense_pose"], "realsense_pose")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


def draw_overlay(rgb, observation, info, length, camera_pose=None, lines=()):
    """Draw into a copy of the preview; never modify recorded camera images."""
    cv2 = opencv()
    image = rgb.copy()
    matrix, distortion = camera_model(info)
    if observation is not None:
        cv2.polylines(image, [np.rint(observation.corners).astype(np.int32)], True, (0, 220, 0), 2)
        # drawFrameAxes uses BGR color tuples; draw manually into this RGB image.
        pose = observation.camera_from_marker
        points = np.vstack([np.zeros(3), np.eye(3)*length*.6]) @ pose[:3, :3].T + pose[:3, 3]
        if np.all(points[:, 2] > 0):
            pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(-1, 2)
            for endpoint, color in zip(pixels[1:], [(255, 0, 0), (0, 190, 0), (40, 100, 255)]):
                cv2.line(image, tuple(np.rint(pixels[0]).astype(int)), tuple(np.rint(endpoint).astype(int)), color, 2)
    if camera_pose is not None:
        camera_from_base = np.linalg.inv(np.asarray(camera_pose) @ CV_FROM_GL)
        for line in lines:
            points = np.asarray(line) @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
            for a, b in zip(points[:-1], points[1:]):
                if min(a[2], b[2]) <= .01:
                    continue
                pixels = cv2.projectPoints(np.array([a, b]), np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(2, 2)
                if np.isfinite(pixels).all() and np.abs(pixels).max() < 100000:
                    cv2.line(image, tuple(np.rint(pixels[0]).astype(int)), tuple(np.rint(pixels[1]).astype(int)), (0, 230, 240), 2)
    return image
