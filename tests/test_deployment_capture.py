"""Hardware-free tests of synchronization, episode lifecycle and camera adapters."""
import copy
import json
from pathlib import Path
import pickle
import queue
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts.collect_deployment_feelsight_gui import DEFAULTS, validate_settings, calibration_from
from scripts.dataset_collection.deployment_capture import (
    Sample, SampleBus, Synchronizer, HandKinematics, HardwareEpisodeWriter, Recorder,
)
from scripts.dataset_collection.deployment_devices import SensorWorker, PolicyWorker
from scripts.dataset_collection.realsense_process import stream_realsense
from scripts.dataset_collection.camera_settings import parse_resolution

ROOT = Path(__file__).resolve().parents[1]


def kinematics():
    return HandKinematics(ROOT / "assets/allegro/allegro_digit_left_custom.urdf", "left")


def sample_set(t=10):
    return dict(
        joint=Sample(t, dict(q=np.arange(16)/20, target=np.arange(16)/20+.01, target_timestamp=t-.01)),
        index=Sample(t+.005, dict(rgb=np.full((8, 6, 3), [250, 20, 10], np.uint8)), {"serial": "D1"}),
        realsense=Sample(t+.01, dict(rgb=np.full((6, 8, 3), 127, np.uint8),
            depth=np.full((6, 8), -.35, np.float32),
            info=dict(serial="R1", intrinsics=dict(w=8, h=6, fx=10, fy=10, cx=4, cy=3))),
            {"color_ms": 123.0, "depth_ms": 122.0}),
    )


class SynchronizerTests(unittest.TestCase):
    def setUp(self):
        self.bus = SampleBus(capacity=5)
        self.sync = Synchronizer(self.bus, ["joint", "index", "realsense"], .02, .25, start=0)

    def publish(self, stamps):
        for name, t in zip(self.sync.sources, stamps):
            self.bus.publish(name, {"t": t}, t)

    def test_nearest_match_and_no_reuse(self):
        self.publish([1.0, 1.005, 1.01])
        self.bus.publish("joint", {}, 1.04)
        result = self.sync.match(now=1.05)
        self.assertEqual(result["joint"].timestamp, 1.0)
        self.assertIsNone(self.sync.match(now=1.06))
        self.publish([1.10, 1.105, 1.11])
        self.assertIsNotNone(self.sync.match(now=1.12))

    def test_stale_missing_and_excess_skew_rejected(self):
        self.publish([1, 1.1, 1.1])
        self.assertIsNone(self.sync.match(now=1.12))
        self.assertIn("skew", self.sync.reason)
        self.publish([2, 2, 2])
        self.assertIsNone(self.sync.match(now=2.5))
        self.bus.unavailable("index", "unplugged")
        self.assertIsNone(self.sync.match(now=2.1))
        self.assertIn("index", self.sync.reason)

    def test_resume_discards_paused_samples_and_buffers_bounded(self):
        self.publish([1, 1, 1])
        self.sync.reset(1.1)
        self.assertIsNone(self.sync.match(now=1.15))
        self.publish([1.2, 1.2, 1.2])
        self.assertIsNotNone(self.sync.match(now=1.21))
        for i in range(20):
            self.publish([2+i, 2+i, 2+i])
        self.assertEqual(len(self.bus.buffers["joint"]), 5)


class EpisodeTests(unittest.TestCase):
    def test_roundtrip_depth_metadata_and_no_fake_labels(self):
        with tempfile.TemporaryDirectory() as root:
            writer = HardwareEpisodeWriter(root, "pear", DEFAULTS, kinematics())
            samples = sample_set(writer.started+.1)
            writer.add(samples)
            writer.add(sample_set(writer.started+.2))
            directory = writer.finalize()
            self.assertFalse((directory / ".inprogress").exists())
            with (directory / "data.pkl").open("rb") as f:
                data = pickle.load(f)
            np.testing.assert_allclose(data["time"], [.1, .2])
            np.testing.assert_allclose(data["allegro"]["joint_state"][0], samples["joint"].value["q"])
            self.assertEqual(data["allegro"]["finger_poses"].shape, (2, 4, 4, 4))
            self.assertEqual(data["allegro"]["target_joint_state"].shape, (2, 16))
            self.assertTrue(np.isnan(data["object"]["pose"]).all())
            self.assertTrue(np.isnan(data["realsense"]["front"]["pose"]).all())
            self.assertEqual(data["capture"]["device_timestamps"][0]["index"]["serial"], "D1")
            self.assertFalse((directory / "allegro/index/depth").exists())
            self.assertFalse((directory / "realsense/front/seg").exists())
            with np.load(directory / "realsense/front/depth.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["depth"].shape, (2, 6, 8))
                np.testing.assert_allclose(archive["depth"], -.35)
                self.assertEqual(archive["depth_scale"], 1)
            pixels = np.asarray(Image.open(directory / "allegro/index/image/0.jpg"))
            self.assertGreater(pixels[..., 0].mean(), pixels[..., 2].mean()+200)
            with self.assertRaises(RuntimeError):
                writer.cancel()
            next_writer = HardwareEpisodeWriter(root, "pear", DEFAULTS, kinematics())
            self.assertEqual(next_writer.dir.name, "01")
            next_writer.cancel()
            self.assertTrue((directory / "data.pkl").exists())

    def test_invalid_name_empty_episode_and_failed_write_recoverable(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("", "..", "../escape", "/tmp/escape"):
                with self.assertRaises(ValueError):
                    HardwareEpisodeWriter(root, name, DEFAULTS, kinematics())
            writer = HardwareEpisodeWriter(root, "pear", DEFAULTS, kinematics())
            with self.assertRaises(ValueError):
                writer.finalize()
            with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    writer.add(sample_set())
            self.assertEqual(writer.rows, [])
            self.assertTrue((writer.dir / ".inprogress").exists())
            writer.cancel()
            self.assertFalse(writer.dir.exists())

    def test_recorder_pause_resume_and_cancel(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = Recorder(SampleBus(), queue.Queue())
            args = dict(root=root, object_name="pear", settings=copy.deepcopy(DEFAULTS), kinematics=kinematics())
            recorder.handle("start", args)
            writer = recorder.writer
            writer.add(sample_set(writer.started+.1))
            recorder.handle("pause", {})
            self.assertEqual(recorder.state, "paused")
            recorder.handle("start", {})
            self.assertIs(recorder.writer, writer)
            recorder.handle("save", {})
            self.assertEqual(recorder.state, "idle")
            self.assertTrue((writer.dir / "data.pkl").exists())
            recorder.handle("start", args)
            discarded = recorder.writer.dir
            recorder.handle("cancel", {})
            self.assertIsNone(recorder.writer)
            self.assertFalse(discarded.exists())
            self.assertTrue((writer.dir / "data.pkl").exists())

    def test_kinematics_finger_order(self):
        hand = kinematics()
        q = np.zeros(16)
        before, _ = hand.evaluate(q)
        q[1] = .5  # Only the physical index finger should move.
        after, _ = hand.evaluate(q)
        self.assertFalse(np.allclose(before[0], after[0]))
        np.testing.assert_allclose(before[1:], after[1:])


class DeviceTests(unittest.TestCase):
    def test_realsense_alignment_units_serial_and_cleanup(self):
        bus = SampleBus()
        worker = SensorWorker(bus, "realsense", "R1")
        rs = Mock()
        device = Mock()
        device.get_info.return_value = "R1"
        rs.context.return_value.query_devices.return_value = [device]
        pipeline = rs.pipeline.return_value
        pipeline.start.return_value.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        color, depth = Mock(), Mock()
        color.get_data.return_value = np.full((2, 3, 3), 50, np.uint8)
        depth.get_data.return_value = np.array([[0, 100, 200], [300, 400, 500]], np.uint16)
        intr = SimpleNamespace(width=3, height=2, fx=4, fy=4, ppx=1, ppy=1, model="none", coeffs=[0]*5)
        color.profile.as_video_stream_profile.return_value.get_intrinsics.return_value = intr
        frames = Mock()
        frames.get_color_frame.return_value, frames.get_depth_frame.return_value = color, depth
        rs.align.return_value.process.return_value = frames
        # More than one second without frames must recover on the same pipeline.
        outcomes = [True] + [False]*12 + [True]
        clock = [0.0]
        def read(**kwargs):
            clock[0] += .1
            available = outcomes.pop(0)
            if not outcomes:
                worker.stop_event.set()
            return available, Mock() if available else None
        pipeline.try_wait_for_frames.side_effect = read
        notice = Mock()
        with patch.dict("sys.modules", {"pyrealsense2": rs}), patch(
                "scripts.dataset_collection.realsense_process.time", SimpleNamespace(monotonic=lambda: clock[0])):
            stream_realsense(bus, "R1", worker.stop_event, color_size=(1280, 720), depth_size=(848, 480),
                             report_wait=notice)
        self.assertEqual(len(bus.buffers["realsense"]), 2)
        notice.assert_called_once()
        pipeline.start.assert_called_once()
        pipeline.try_wait_for_frames.assert_called_with(timeout_ms=100)
        pipeline.wait_for_frames.assert_not_called()
        rs.config.return_value.enable_device.assert_called_once_with("R1")
        rs.config.return_value.enable_stream.assert_any_call(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        rs.config.return_value.enable_stream.assert_any_call(rs.stream.depth, 848, 480, rs.format.z16, 30)
        rs.align.assert_called_once_with(rs.stream.color)
        pipeline.stop.assert_called_once()
        sample = bus.latest("realsense")
        np.testing.assert_allclose(sample.value["depth"], [[0, -.1, -.2], [-.3, -.4, -.5]])
        self.assertEqual(sample.value["info"]["intrinsics"]["w"], 3)
        self.assertEqual(sample.value["info"]["requested_depth_size"], [848, 480])

        pipeline.start.side_effect = RuntimeError("unsupported profile")
        with patch.dict("sys.modules", {"pyrealsense2": rs}):
            with self.assertRaisesRegex(RuntimeError, "Cannot start RGB 1920x1080.*unsupported profile"):
                stream_realsense(bus, "R1", worker.stop_event, color_size=(1920, 1080))

    def test_digit_vga_selection_and_color_conversion(self):
        bus = SampleBus()
        worker = SensorWorker(bus, "index", "D1", resolution="VGA")
        digit_class = Mock()
        digit_class.STREAMS = {"VGA": {"resolution": {"width": 640, "height": 480}, "fps": {"30fps": 30}}}
        sensor = digit_class.return_value
        def read():
            worker.stop_event.set()
            return np.full((640, 480, 3), [10, 30, 90], np.uint8)
        sensor.get_frame.side_effect = read
        module = SimpleNamespace(Digit=digit_class)
        with patch.dict("sys.modules", {"digit_interface": Mock(), "digit_interface.digit": module}):
            worker.digit()
        sensor.set_resolution.assert_called_once_with(digit_class.STREAMS["VGA"])
        sensor.set_fps.assert_called_once_with(30)
        sensor.disconnect.assert_called_once()
        sample = bus.latest("index")
        self.assertEqual(sample.value["rgb"].shape, (640, 480, 3))
        np.testing.assert_equal(sample.value["rgb"][0, 0], [90, 30, 10])

    def test_resolution_validation_and_calibration_size(self):
        self.assertEqual(parse_resolution("1280 × 720"), (1280, 720))
        for value in ("", "0x480", "1920", "640.5x480", "99999x99999"):
            with self.assertRaises(ValueError):
                parse_resolution(value)
        settings = copy.deepcopy(DEFAULTS)
        settings["digit_resolution"] = "HD"
        with self.assertRaisesRegex(ValueError, "QVGA or VGA"):
            validate_settings(settings)
        settings["digit_resolution"] = "VGA"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "calibration.json"
            calibration = dict(digit_info=dict(intrinsics=dict(w=240, h=320, fx=100, fy=100, cx=120, cy=160),
                                              depth_scale=1000, cam_dist=-.022))
            path.write_text(json.dumps(calibration))
            settings["calibration_file"] = str(path)
            with self.assertRaisesRegex(ValueError, "480x640"):
                calibration_from(settings)
            calibration["digit_info"]["intrinsics"].update(w=480, h=640)
            path.write_text(json.dumps(calibration))
            self.assertEqual(calibration_from(settings), calibration)

    def test_ambiguous_realsense_does_not_choose_random_device(self):
        rs = Mock()
        devices = [Mock(), Mock()]
        for i, device in enumerate(devices):
            device.get_info.return_value = f"R{i}"
        rs.context.return_value.query_devices.return_value = devices
        with patch.dict("sys.modules", {"pyrealsense2": rs}):
            with self.assertRaisesRegex(RuntimeError, "select a RealSense serial"):
                stream_realsense(SampleBus(), "", threading.Event())
        rs.pipeline.assert_not_called()

    def test_policy_requires_reset_and_fresh_feedback(self):
        worker = PolicyWorker({}, "cpu", 20, SampleBus(), queue.Queue())
        worker.session = Mock()
        worker.ready = False
        worker.bus.publish("joint", {})
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            worker.handle("start", None)
        worker.ready = True
        worker.handle("start", None)
        worker.session.command.assert_called_once_with("start")
        worker.bus.unavailable("joint", "disconnected")
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            worker.handle("reset", None)
        worker.handle("pause", None)
        self.assertEqual(worker.session.command.call_args.args, ("pause",))

    def test_settings_validation(self):
        settings = copy.deepcopy(DEFAULTS)
        settings["digits"].update(index="same", thumb="same")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_settings(settings)
        settings = copy.deepcopy(DEFAULTS)
        settings["record_hz"] = float("nan")
        with self.assertRaises(ValueError):
            validate_settings(settings)
        timeout_settings = copy.deepcopy(DEFAULTS)
        for timeout in (0, float("nan"), float("inf")):
            timeout_settings["realsense_frame_timeout_s"] = timeout
            with self.assertRaisesRegex(ValueError, "stall timeout"):
                validate_settings(timeout_settings)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "calibration.json"
            path.write_text(json.dumps({"realsense_pose": np.zeros((4, 4)).tolist()}))
            settings["calibration_file"] = str(path)
            with self.assertRaisesRegex(ValueError, "rigid"):
                calibration_from(settings)


if __name__ == "__main__":
    unittest.main()
