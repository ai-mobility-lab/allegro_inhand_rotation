"""Synthetic camera/marker geometry, registration, quality gates and dataset export."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.collect_deployment_feelsight_gui import CollectionGUI, DEFAULTS, calibration_from
from scripts.dataset_collection.aruco_calibration import (
    CV_FROM_GL, MarkerDetector, Observation, camera_model, check_calibration_context,
    draw_overlay, estimate_square, hand_signature, marker_corners, marker_reference,
    rigid_transform, save_calibration, solve_calibration,
)
from scripts.dataset_collection.deployment_capture import HandKinematics, HardwareEpisodeWriter, Sample, SampleBus
from scripts.generate_feelsight_aruco import generate_marker_assets
from scripts.dataset_collection.palm_marker import (
    PALM_MESH, PALM_MARKER_LENGTH_M, palm_outline_mm, palm_reference,
)

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/allegro/allegro_digit_left_custom.urdf"


def camera_info():
    return dict(serial="test-camera", intrinsics=dict(w=640, h=480, fx=650., fy=648., cx=320., cy=240.),
                distortion=dict(model="distortion.brown_conrady", coeffs=[.02, -.01, .001, -.002, 0.]))


def marker_pose():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [155, 14, 9], degrees=True).as_matrix()
    pose[:3, 3] = [.01, -.025, .35]
    return pose


def project(pose, info=None):
    matrix, distortion = camera_model(info or camera_info())
    return cv2.projectPoints(marker_corners(.04), Rotation.from_matrix(pose[:3, :3]).as_rotvec(),
                             pose[:3, 3], matrix, distortion)[0].reshape(4, 2)


def base_from_marker():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [90, 0, 90], degrees=True).as_matrix()
    pose[:3, 3] = [.035, .012, .065]
    return pose


class ArucoCalibrationTests(unittest.TestCase):
    def test_palm_outline_datums_marker_fit_and_pose(self):
        from matplotlib.path import Path as PolygonPath
        outline = palm_outline_mm()
        np.testing.assert_allclose(outline.min(axis=0), [-56.739, -95.])
        np.testing.assert_allclose(outline.max(axis=0), [56.739, 0.])
        for datum in ([-18., 0.], [18., 0.], [-28.549, -95.], [28., -95.],
                      [-1.678, -46.454], [1.111, -78.332]):
            self.assertTrue(np.any(np.all(np.isclose(outline, datum), axis=1)))
        # The full 40x40 mm white quiet-zone patch fits the cover, not the thumb opening.
        y, z = np.meshgrid(np.linspace(5, 45, 41), np.linspace(-50, -10, 41))
        self.assertTrue(PolygonPath(outline).contains_points(np.column_stack([y.ravel(), z.ravel()])).all())
        reference = palm_reference(URDF, "left")
        self.assertEqual(reference["length_m"], .03)
        pose = rigid_transform(reference["marker_to_hand"])
        np.testing.assert_allclose(pose[:3, 3], [.0114, .025, -.03])
        np.testing.assert_array_equal(pose[:3, :3] @ [0, 0, 1], [1, 0, 0])
        corners_b = marker_corners(.03) @ pose[:3, :3].T + pose[:3, 3]
        np.testing.assert_allclose(corners_b[0], [.0114, .010, -.015])  # printed TL
        np.testing.assert_allclose(corners_b[2], [.0114, .040, -.045])  # printed BR

    def test_palm_preset_rejects_wrong_hand_mesh_offset_and_scale(self):
        with self.assertRaisesRegex(ValueError, "LEFT"):
            palm_reference(URDF, "right")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"hand.urdf"
            for attribute, value in (("xyz", ".001 0 0"), ("rpy", "0 0 0"), ("scale", "1.1 1 1")):
                tree = ET.parse(URDF)
                visual = tree.getroot().find("./link[@name='base_link']/visual")
                mesh = visual.find("geometry/mesh")
                mesh.set("filename", str(PALM_MESH))
                element = mesh if attribute == "scale" else visual.find("origin")
                element.set(attribute, value)
                tree.write(path)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    palm_reference(path, "left")

    def test_palm_sheet_marker_size_center_and_code_match_preset(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_marker_assets(directory, length=PALM_MARKER_LENGTH_M, placement="palm")
            printed = Image.open(paths["png"])
            rgb = np.asarray(printed.convert("RGB"))
            corners, ids, _ = MarkerDetector().detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            np.testing.assert_array_equal(ids, [[0]])
            mm = corners[0].reshape(4, 2) / np.array(printed.info["dpi"]) * 25.4
            np.testing.assert_allclose(mm.mean(axis=0), [130, 95], atol=.2)
            np.testing.assert_allclose(np.linalg.norm(mm-np.roll(mm, 1, axis=0), axis=1), 30, atol=.2)
            self.assertIn('width="210mm" height="297mm"', paths["svg"].read_text())
            with self.assertRaisesRegex(ValueError, "do not resize"):
                generate_marker_assets(directory, length=.04, placement="palm")

    def test_pnp_recovers_known_transform_with_distortion_and_gl_convention(self):
        info = camera_info()
        expected_cm = marker_pose()
        observation = estimate_square(project(expected_cm), .04, *camera_model(info))
        np.testing.assert_allclose(observation.camera_from_marker, expected_cm, atol=1e-7)
        result = solve_calibration([observation]*30, base_from_marker(), info, MarkerDetector(), hand_signature(URDF, "left"))
        expected_bc = base_from_marker() @ np.linalg.inv(expected_cm) @ CV_FROM_GL
        np.testing.assert_allclose(result["realsense_pose"], expected_bc, atol=1e-7)
        # A point on the marker transformed through the exported camera must land in B.
        p_m = np.array([.01, -.01, 0, 1])
        np.testing.assert_allclose(np.array(result["realsense_pose"]) @ CV_FROM_GL @ expected_cm @ p_m,
                                   base_from_marker() @ p_m, atol=1e-7)
        rigid_transform(result["realsense_pose"])

    def test_printed_marker_is_detectable_at_perspective_and_has_physical_print_size(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_marker_assets(directory)
            self.assertIn('width="210mm" height="297mm"', paths["svg"].read_text())
            printed = Image.open(paths["png"])
            # 800px image includes 100px quiet zone on each side; the black square is 40mm.
            self.assertAlmostEqual(600 / printed.info["dpi"][0] * 25.4, 40., places=2)
            rgb = np.array(printed.convert("RGB"))
            info = camera_info()
            info["intrinsics"].update(w=800, h=800, fx=650., fy=650., cx=399.5, cy=399.5)
            info["distortion"]["coeffs"] = [0.]*5
            detector = MarkerDetector()
            corners, ids, _ = detector.detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            np.testing.assert_array_equal(ids, [[0]])
            self.assertEqual(len(corners), 1)
            # Render the same generated bits in a tilted pinhole image.
            info = camera_info()
            info["distortion"]["coeffs"] = [0.]*5
            target = project(marker_pose(), info).astype(np.float32)
            source = np.array([[100, 100], [699, 100], [699, 699], [100, 699]], np.float32)
            transform = cv2.getPerspectiveTransform(source, target)
            rendered = cv2.warpPerspective(rgb, transform, (640, 480), borderValue=(255, 255, 255))
            found = detector.detect(rendered, info)
            np.testing.assert_allclose(found.camera_from_marker[:3, 3], marker_pose()[:3, 3], atol=.004)
            self.assertLess((Rotation.from_matrix(found.camera_from_marker[:3, :3]).inv()
                             * Rotation.from_matrix(marker_pose()[:3, :3])).magnitude(), .08)
            untouched = rendered.copy()
            draw_overlay(rendered, found, info, .04)
            np.testing.assert_array_equal(rendered, untouched)
            with self.assertRaisesRegex(ValueError, "found 0"):
                MarkerDetector(marker_id=1).detect(rendered, info)

    def test_bad_detections_and_unsupported_distortion_fail_closed(self):
        info = camera_info()
        with self.assertRaisesRegex(ValueError, "too small"):
            estimate_square(project(marker_pose())*.1, .04, *camera_model(info))
        damaged = project(marker_pose())
        damaged[0] += [25., 15.]
        with self.assertRaises(ValueError):
            estimate_square(damaged, .04, *camera_model(info), min_side_px=0.)
        info["distortion"]["model"] = "distortion.inverse_brown_conrady"
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            camera_model(info)
        info["distortion"]["coeffs"] = [0]*5
        np.testing.assert_array_equal(camera_model(info)[1], np.zeros(5))
        del info["distortion"]
        with self.assertRaisesRegex(ValueError, "missing"):
            camera_model(info)

    def test_reference_registration_and_malformed_reference(self):
        expected = base_from_marker()
        corners = marker_corners(.04) @ expected[:3, :3].T + expected[:3, 3]
        fitted = marker_reference(dict(corners_in_hand_m=corners.tolist()), .04)
        np.testing.assert_allclose(fitted, expected, atol=1e-10)
        corners[0, 2] += .015
        with self.assertRaisesRegex(ValueError, "disagree"):
            marker_reference(dict(corners_in_hand_m=corners.tolist()), .04)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            marker_reference(dict(marker_to_hand=None), .04)
        with self.assertRaisesRegex(ValueError, "rigid"):
            rigid_transform(np.diag([1, 1, -1, 1]))

    def test_ambiguous_nearly_frontal_square_is_rejected(self):
        matrix = np.array([[650., 0, 320], [0, 650, 240], [0, 0, 1]])
        rvec = Rotation.from_euler("xyz", [178, 2, 0], degrees=True).as_rotvec()
        pixels = cv2.projectPoints(marker_corners(.04), rvec, np.array([0., 0., .35]), matrix,
                                   np.zeros(5))[0].reshape(4, 2)
        pixels += np.random.default_rng(0).normal(0, .2, (4, 2))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            estimate_square(pixels, .04, matrix, np.zeros(5))

    def test_outlier_rejection_and_unstable_capture(self):
        observations = []
        for i in range(30):
            pose = marker_pose()
            pose[0, 3] += .05 if i < 3 else (i % 3-1)*.0001
            observations.append(Observation(pose, project(pose), .1))
        result = solve_calibration(observations, base_from_marker(), camera_info(), MarkerDetector(), {})
        self.assertEqual(result["camera_calibration"]["quality"]["inliers"], 27)
        with self.assertRaisesRegex(ValueError, "at least"):
            solve_calibration(observations[:2], base_from_marker(), camera_info(), MarkerDetector(), {})
        # Half the samples disagree by 5 cm: averaging would manufacture a false extrinsic.
        for observation in observations[:15]:
            observation.camera_from_marker[0, 3] = .06
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            solve_calibration(observations, base_from_marker(), camera_info(), MarkerDetector(), {})
        unstable = []
        for i in range(30):
            pose = marker_pose()
            pose[0, 3] += .004 if i % 2 else -.004
            unstable.append(Observation(pose, project(pose), .1))
        with self.assertRaisesRegex(ValueError, "Unstable"):
            solve_calibration(unstable, base_from_marker(), camera_info(), MarkerDetector(), {})

    def test_saved_calibration_context_and_episode_roundtrip(self):
        info, hand = camera_info(), hand_signature(URDF, "left")
        observation = Observation(marker_pose(), project(marker_pose()), .1)
        result = solve_calibration([observation]*30, base_from_marker(), info, MarkerDetector(), hand)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            digit = dict(intrinsics=dict(w=240, h=320, fx=100, fy=100, cx=120, cy=160), depth_scale=1000, cam_dist=-.022)
            save_calibration(path, result, dict(digit_info=digit, notes="measured fixture"))
            settings = dict(DEFAULTS, calibration_file=str(path))
            calibration = calibration_from(settings)
            self.assertEqual(calibration["digit_info"], digit)
            self.assertEqual(calibration["notes"], "measured fixture")
            check_calibration_context(calibration, info, hand)
            for bad in (dict(info, serial="other"), dict(info, intrinsics=dict(info["intrinsics"], fx=700))):
                with self.assertRaisesRegex(ValueError, "live stream"):
                    check_calibration_context(calibration, bad, hand)
            with self.assertRaisesRegex(ValueError, "URDF"):
                check_calibration_context(calibration, info, dict(hand, hand_side="right"))
            writer = HardwareEpisodeWriter(directory, "test", settings, HandKinematics(URDF, "left"), calibration)
            samples = dict(joint=Sample(writer.started+.1, dict(q=np.zeros(16), target=np.zeros(16))),
                realsense=Sample(writer.started+.1, dict(rgb=np.zeros((480, 640, 3), np.uint8),
                    depth=np.full((480, 640), -.35, np.float32), info=info)))
            writer.add(samples)
            mismatched = dict(samples, realsense=Sample(writer.started+.2,
                dict(samples["realsense"].value, info=dict(info, serial="another-camera"))))
            with self.assertRaisesRegex(ValueError, "live stream"):
                writer.add(mismatched)
            self.assertEqual(len(writer.rows), 1)
            with (writer.finalize() / "data.pkl").open("rb") as stream:
                data = pickle.load(stream)
            np.testing.assert_allclose(data["realsense"]["front"]["pose"][0], result["realsense_pose"])
            self.assertNotIn("realsense.pose", data["capture"]["unavailable"])
            self.assertEqual(data["capture"]["calibration"]["camera_calibration"]["camera"]["serial"], "test-camera")

    def test_collection_requires_calibration_and_rejects_motion_in_dialog(self):
        # Exercise the GUI command entry points without starting Tk, ROS or hardware.
        app = CollectionGUI.__new__(CollectionGUI)
        app.calibration_dialog = None
        app.busy = False
        app.policy = Mock(checkpoint="checkpoint", loading=False, ready=True, config_path="config.yaml")
        app.config = app.policy.config
        app.bus = SampleBus()
        app.bus.publish("joint", dict(target=np.zeros(16)))
        app.bus.publish("realsense", dict(info=camera_info()))
        app.persist = Mock()
        app.settings = copy.deepcopy(DEFAULTS)
        app.urdf = str(URDF)
        app.kinematics = SimpleNamespace(side="left")
        app.config_snapshot = {}
        app.args = SimpleNamespace(policy_hz=20)
        app.message, app.recorder = Mock(), Mock()
        app.output, app.object_name = Mock(), Mock()
        app.output.get.return_value, app.object_name.get.return_value = "/tmp/test", "test"
        app.record("start")
        app.recorder.submit.assert_not_called()
        self.assertIn("Calibrate the camera", app.message.set.call_args.args[0])
        app.settings["require_camera_calibration"] = False
        app.record("start")
        app.recorder.submit.assert_called_once()
        app.calibration_dialog = object()
        app.policy_command("reset")
        app.policy.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
