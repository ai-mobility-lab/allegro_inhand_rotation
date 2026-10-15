"""Geometry regression tests runnable without starting Isaac Sim."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("contact_coverage", ROOT / "hora/tasks/isaaclab/contact_coverage.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class CoverageTests(unittest.TestCase):
    def compute(self, specs, names, queries, scales=None, device="cpu", pad_poses=None, object_poses=None):
        points = np.array(queries, np.float32)[None]
        weights = np.ones(points.shape[:2], np.float32) / points.shape[1]
        n = len(names)
        estimator = module.ContactCoverage(points, weights, specs, names,
                                          torch.tensor(scales or [1.] * n, device=device), device,
                                          mesh_grid_resolution=33)
        pads = torch.zeros((n, 1, 7), device=device)
        objects = torch.zeros((n, 7), device=device)
        pads[..., 3] = objects[..., 3] = 1
        if pad_poses is not None:
            pads[:] = torch.tensor(pad_poses, device=device)
        if object_poses is not None:
            objects[:] = torch.tensor(object_poses, device=device)
        coverage, excess = estimator.compute(pads, objects, 0.0, 0.1)
        return estimator, coverage.cpu(), excess.cpu()

    def test_mixed_primitives_and_scales(self):
        specs = {"s": {"kind": "sphere", "radius": 1},
                 "b": {"kind": "cuboid", "size": (2, 2, 2)},
                 "c": {"kind": "cylinder", "radius": 1, "height": 2}}
        for device in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
            est, coverage, _ = self.compute(specs, ["s", "b", "c", "s"],
                                            [[0, 0, 0], [0.9, 0.9, 0], [1.5, 0, 0]],
                                            [1., 1., 1., 2.], device)
            torch.testing.assert_close(coverage[:, 0], torch.tensor([1/3, 2/3, 1/3, 1.]))
            torch.testing.assert_close(est.distances[:, 0, 0].cpu(), torch.tensor([-1., -1., -1., -2.]))

    def test_pose_rotation_and_translation(self):
        # A long X box rotated 90 degrees around Z covers world Y, not world X.
        q = float(np.sqrt(0.5))
        specs = {"b": {"kind": "cuboid", "size": (4, 1, 1)}}
        _, coverage, _ = self.compute(specs, ["b"], [[0, 1.5, 0], [1.5, 0, 0]],
                                     pad_poses=[[[3, 4, 5, 1, 0, 0, 0]]],
                                     object_poses=[[3, 4, 5, q, 0, 0, q]])
        self.assertAlmostEqual(coverage.item(), 0.5)
        _, rotated, _ = self.compute(specs, ["b"], [[1.5, 0, 0]],
                                    pad_poses=[[[3, 4, 5, q, 0, 0, q]]],
                                    object_poses=[[3, 4, 5, q, 0, 0, q]])
        self.assertEqual(rotated.item(), 1.)

    def test_mesh_anisotropic_and_environment_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.ply"
            trimesh.creation.box(extents=(2, 2, 2)).export(path)
            specs = {"m": {"kind": "mesh", "mesh_path": str(path), "scale": (2, 1, 1)}}
            for device in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
                est, coverage, _ = self.compute(specs, ["m", "m"], [[1.5, 0, 0], [3, 0, 0]], [1., 2.], device)
                torch.testing.assert_close(coverage[:, 0], torch.tensor([0.5, 1.]))
                torch.testing.assert_close(est.distances[:, 0].cpu(), torch.tensor([[-0.5, 1.], [-2., -1.]]))

    def test_reset_no_stale_coverage_and_penetration(self):
        specs = {"s": {"kind": "sphere", "radius": 1}}
        est, coverage, excess = self.compute(specs, ["s"], [[0, 0, 0]])
        self.assertEqual(coverage.item(), 1.)
        self.assertAlmostEqual(excess.item(), 9.)
        coverage, excess = est.compute(torch.tensor([[[3., 0, 0, 1, 0, 0, 0]]]),
                                      torch.tensor([[0., 0, 0, 1, 0, 0, 0]]), 0., 0.1)
        self.assertEqual(coverage.item(), 0.)
        self.assertEqual(excess.item(), 0.)

    def test_digit_front_surface_and_weights(self):
        names = [f"link_{i}_0_tip_elastomer" for i in (3, 7, 11, 15)]
        points, weights = module.sample_pad_surface(
            ROOT / "assets/allegro/allegro_digit_left_elastomer.urdf", names, 16, 0.001)
        self.assertEqual(points.shape, (4, 256, 3))
        np.testing.assert_allclose(weights.sum(-1), 1., atol=1e-6)
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.all(points[..., 0][weights > 0] > 0.0161))  # excludes flat back
        np.testing.assert_allclose(points[0], points[3])

    def test_default_pear(self):
        if not (ROOT / "assets/ycb/016_pear/google_16k/textured.obj").exists():
            self.skipTest("Optional YCB pear asset is not installed")
        specs = {"pear": {"kind": "mesh", "mesh_path": str(ROOT / "assets/ycb/016_pear/google_16k/textured.obj"),
                          "scale": (1, 1, 1)}}
        _, coverage, _ = self.compute(specs, ["pear"], [[0, 0, 0], [0.2, 0, 0]])
        self.assertEqual(coverage.item(), 0.5)

    def test_four_fingers_weighted_coverage_and_tolerance(self):
        points = np.tile(np.array([[[0, 0, 0], [0.2, 0, 0]]], np.float32), (4, 1, 1))
        weights = np.tile(np.array([[0.25, 0.75]], np.float32), (4, 1))
        estimator = module.ContactCoverage(points, weights, {"s": {"kind": "sphere", "radius": 1}},
                                           ["s"], torch.ones(1), "cpu")
        poses = torch.zeros(1, 4, 7)
        poses[..., 3] = 1
        poses[0, :, 0] = torch.tensor([-0.5, 2., 0.9, 1.0001])
        coverage, _ = estimator.compute(poses, torch.tensor([[0., 0, 0, 1, 0, 0, 0]]), 0.0002, 0.1)
        torch.testing.assert_close(coverage, torch.tensor([[1., 0., 0.25, 0.25]]))


if __name__ == "__main__":
    unittest.main()
