"""Projection, recorded-time playback, depth units, and offline video integration."""
from pathlib import Path
import pickle
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dataset_collection.real_video import (
    CV_FROM_GL, FINGER_NAMES, ROOT, color_depth, playback_indices,
    project_points, render_real_video, stream_depth,
)


class RealVideoTests(unittest.TestCase):
    def test_projection_uses_world_base_and_opengl_camera_frames(self):
        camera_cv = np.eye(4)
        camera_cv[:3, :3] = Rotation.from_euler("xyz", [.3, -.5, .2]).as_matrix()
        camera_cv[:3, 3] = [.2, -.1, .8]
        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler("xyz", [-.2, .1, .4]).as_matrix()
        base[:3, 3] = [.1, .3, -.4]
        optical = np.array([[.1, .2, 1.], [-.2, .1, 2.], [0., 0., -1.]])
        world = optical @ camera_cv[:3, :3].T + camera_cv[:3, 3]
        local = (world - base[:3, 3]) @ base[:3, :3]
        matrix = np.array([[100., 0, 320], [0, 200, 240], [0, 0, 1]])
        pixels = project_points(local, camera_cv @ CV_FROM_GL, base, matrix, np.zeros(5))
        np.testing.assert_allclose(pixels[:2], [[330, 280], [310, 250]])
        self.assertTrue(np.isnan(pixels[2]).all())

    def test_timing_holds_all_streams_together_across_gap(self):
        np.testing.assert_array_equal(playback_indices([10., 10.1, 10.4], 10), [0, 1, 1, 1, 2, 2])
        np.testing.assert_array_equal(playback_indices([7.], 20), [0])
        for times in ([0, 0], [1, 0], [np.nan], []):
            with self.assertRaises(ValueError):
                playback_indices(times, 20)

    def test_depth_units_mask_and_compressed_stream(self):
        negative = np.array([[[0, -.25, -.5, -65.535, np.nan]]], dtype=np.float32)
        colors = color_depth(negative[0], 1., .1, 1.)
        self.assertTrue((colors[0, [0, 3, 4]] == 0).all())
        self.assertTrue(colors[0, 1:3].any())
        # Historical FeelSight integer archives use a negative scale.
        positive = np.array([[0, 250, 500]], dtype=np.uint16)
        np.testing.assert_array_equal(color_depth(positive, -1000., .1, 1.), colors[:, :3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.npz"
            np.savez_compressed(path, depth=negative, depth_scale=1.)
            with stream_depth(path) as (shape, scale, frames):
                self.assertEqual(shape, negative.shape)
                self.assertEqual(scale, 1.)
                np.testing.assert_equal(next(frames), negative[0])
                with self.assertRaises(StopIteration):
                    next(frames)

    def test_render_decode_and_failed_render_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory) / "object" / "00"
            streams = [episode / "realsense/front/image"]
            streams += [episode / "allegro" / finger / "image" for finger in FINGER_NAMES]
            for stream in streams:
                stream.mkdir(parents=True)
                for i in range(3):
                    cv2.imwrite(str(stream / f"{i}.jpg"), np.full((48, 64, 3), 80 + 20 * i, np.uint8))
            camera = CV_FROM_GL.copy()
            camera[2, 3] = -1
            info = dict(intrinsics=dict(w=64, h=48, fx=60., fy=60., cx=32., cy=24.),
                        distortion=dict(model="none", coeffs=[0.] * 5), pose=camera)
            data = dict(time=np.array([0., .1, .3]), realsense=dict(front=info),
                        allegro=dict(joint_state=np.zeros((3, 16)), base_pose=np.eye(4), hand_side="left",
                                     joint_order="physical index, middle, ring, thumb; four joints each"),
                        capture=dict(settings=dict(urdf=str(ROOT / "assets/allegro/allegro_digit_left_custom.urdf"))))
            (episode / "data.pkl").write_bytes(pickle.dumps(data))
            np.savez(episode / "realsense/front/depth.npz", depth=np.full((3, 48, 64), -.5), depth_scale=1.)
            output = episode / "video.mp4"
            render_real_video(episode, output, width=640)
            video = cv2.VideoCapture(str(output))
            try:
                self.assertEqual(video.get(cv2.CAP_PROP_FPS), 20)
                self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT), 9)
                decoded = 0
                while True:
                    ok, frame = video.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape[1], 640)
                    decoded += 1
                self.assertEqual(decoded, 9)
            finally:
                video.release()
            before = output.read_bytes()
            (streams[1] / "1.jpg").write_bytes(b"broken jpeg")
            with self.assertRaises(OSError):
                render_real_video(episode, output, width=640)
            self.assertEqual(output.read_bytes(), before)
            self.assertFalse(list(episode.glob(".real_video_*")))


if __name__ == "__main__":
    unittest.main()
