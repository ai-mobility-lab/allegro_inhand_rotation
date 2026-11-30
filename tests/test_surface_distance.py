"""Geometry and reward regression tests runnable without starting Isaac Sim."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("surface_distance", ROOT / "hora/tasks/isaaclab/surface_distance.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


class SurfaceDistanceTests(unittest.TestCase):
    def compute(self, specs, names, queries, scales=None, device="cpu", pad_poses=None, object_poses=None):
        points = np.array(queries, np.float32)
        n = len(names)
        estimator = module.SurfaceDistance(points, specs, names,
                                           torch.tensor(scales or [1.] * n, device=device), device)
        pads = torch.zeros((n, len(points), 7), device=device)
        objects = torch.zeros((n, 7), device=device)
        pads[..., 3] = objects[..., 3] = 1
        if pad_poses is not None:
            pads[:] = torch.tensor(pad_poses, device=device)
        if object_poses is not None:
            objects[:] = torch.tensor(object_poses, device=device)
        return estimator, estimator.compute(pads, objects).cpu().clone()

    def test_mixed_primitives_and_scales(self):
        specs = {"s": {"kind": "sphere", "radius": 1},
                 "b": {"kind": "cuboid", "size": (2, 2, 2)},
                 "c": {"kind": "cylinder", "radius": 1, "height": 2}}
        for device in DEVICES:
            _, distances = self.compute(specs, ["s", "b", "c", "s"],
                                        [[0, 0, 0], [0.9, 0.9, 0], [1.5, 0, 0], [1, 0, 0]],
                                        [1., 1., 1., 2.], device)
            radial = np.sqrt(1.62)
            torch.testing.assert_close(distances, torch.tensor([
                [1., radial - 1, .5, 0], [1., .1, .5, 0],
                [1., radial - 1, .5, 0], [2., 2 - radial, .5, 1.],
            ], dtype=torch.float32))

    def test_cylinder_caps_and_box_corners(self):
        specs = {"b": {"kind": "cuboid", "size": (2, 2, 2)},
                 "c": {"kind": "cylinder", "radius": 1, "height": 2}}
        for device in DEVICES:
            _, distances = self.compute(specs, ["b", "c"],
                                        [[0, 0, 2], [2, 0, 2], [0, 0, .9]], device=device)
            torch.testing.assert_close(distances, torch.tensor([[1., 2**.5, .1]]).repeat(2, 1))

    def test_pose_rotation_and_translation(self):
        q = float(np.sqrt(0.5))
        specs = {"b": {"kind": "cuboid", "size": (4, 1, 1)}}
        for device in DEVICES:
            _, distances = self.compute(specs, ["b"], [[0, 1.5, 0], [1.5, 0, 0]], device=device,
                                         pad_poses=[[[3, 4, 5, 1, 0, 0, 0]] * 2],
                                         object_poses=[[3, 4, 5, q, 0, 0, q]])
            torch.testing.assert_close(distances, torch.tensor([[.5, 1.]]))
            _, rotated = self.compute(specs, ["b"], [[1.5, 0, 0]], device=device,
                                       pad_poses=[[[3, 4, 5, q, 0, 0, q]]],
                                       object_poses=[[3, 4, 5, q, 0, 0, q]])
            torch.testing.assert_close(rotated, torch.tensor([[.5]]))

    def test_mesh_anisotropic_and_environment_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.ply"
            trimesh.creation.box(extents=(2, 2, 2)).export(path)
            specs = {"m": {"kind": "mesh", "mesh_path": str(path), "scale": (2, 1, 1)},
                     "s": {"kind": "sphere", "radius": 1}}
            for device in DEVICES:
                _, distances = self.compute(specs, ["m", "m", "s"],
                                            [[1.5, 0, 0], [3, 0, 0], [2, 0, 0]], [1., 2., 1.], device)
                torch.testing.assert_close(distances, torch.tensor([[.5, 1., 0.], [2., 1., 2.], [.5, 2., 1.]]))

    def test_reset_no_stale_distances(self):
        specs = {"s": {"kind": "sphere", "radius": 1}}
        for device in DEVICES:
            estimator, distances = self.compute(specs, ["s"], [[0, 0, 0]], device=device)
            self.assertEqual(distances.item(), 1.)
            distances = estimator.compute(torch.tensor([[[3., 0, 0, 1, 0, 0, 0]]], device=device),
                                          torch.tensor([[0., 0, 0, 1, 0, 0, 0]], device=device))
            self.assertEqual(distances.item(), 2.)

    def test_digit_front_surface_centers(self):
        names = [f"link_{i}_0_tip_elastomer" for i in (3, 7, 11, 15)]
        points = module.pad_surface_centers(ROOT / "assets/allegro/allegro_digit_left_elastomer.urdf", names)
        self.assertEqual(points.shape, (4, 3))
        self.assertTrue(np.all(points[:, 0] > 0.0161))  # excludes flat back
        np.testing.assert_allclose(points[0], points[3])

    def test_pad_collision_origin_and_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            trimesh.creation.box(extents=(2, 2, 2)).export(path / "pad.ply")
            (path / "hand.urdf").write_text('''<robot name="test"><link name="pad"><collision>
              <origin xyz="3 4 5" rpy="0 0 1.5707963267948966"/>
              <geometry><mesh filename="pad.ply" scale="2 1 1"/></geometry>
              </collision></link></robot>''')
            points = module.pad_surface_centers(path / "hand.urdf", ["pad"])
            np.testing.assert_allclose(points, [[3., 6., 5.]], atol=1e-6)

    def test_mesh_matches_triangle_reference(self):
        path = ROOT / "assets/ycb/016_pear/google_16k/textured.obj"
        if not path.exists():
            self.skipTest("Optional YCB pear asset is not installed")
        queries = np.array([[0, 0, 0], [.2, 0, 0], [0, .1, .05]], dtype=np.float32)
        mesh = trimesh.load(path, force="mesh")
        _, expected, _ = trimesh.proximity.closest_point(mesh, queries)
        specs = {"pear": {"kind": "mesh", "mesh_path": str(path), "scale": (1, 1, 1)}}
        for device in DEVICES:
            _, distances = self.compute(specs, ["pear"], queries, device=device)
            np.testing.assert_allclose(distances.numpy()[0], expected, atol=1e-6)

    def test_penalty_deadband_normalization_and_monotonicity(self):
        for device in DEVICES:
            distances = torch.tensor([[0., .0001, .0002, .0102], [.0202, .0302, .0402, .0502]], device=device)
            penalty = module.surface_distance_penalty(distances, .0002, .01)
            torch.testing.assert_close(penalty.cpu(), torch.tensor([1., 14.]))
            larger = module.surface_distance_penalty(distances + .01, .0002, .01)
            self.assertTrue(torch.all(larger > penalty))
            # Observation values remain unmodified by reward normalization.
            self.assertAlmostEqual(distances[0, 3].item(), .0102)


if __name__ == "__main__":
    unittest.main()
