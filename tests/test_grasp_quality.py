"""Analytical grasp geometry and paper reward checks, without Isaac Sim."""

import importlib.util
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "grasp_quality", ROOT / "hora/tasks/isaaclab/grasp_quality.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


class GraspQualityTests(unittest.TestCase):
    def test_symmetric_contacts_and_frame_invariance(self):
        # Four contacts on a circle: M = diag(4, 4, 4, 2r^2, 2r^2, 4r^2).
        for device in DEVICES:
            points = torch.tensor([[[.04, 0, 0], [0, .04, 0], [-.04, 0, 0], [0, -.04, 0]]], device=device)
            mask = torch.ones((1, 4), dtype=torch.bool, device=device)
            expected = torch.tensor([2 * .04**2], device=device)
            torch.testing.assert_close(module.grasp_quality(points, mask), expected, atol=1e-7, rtol=1e-5)
            rotation, _ = torch.linalg.qr(torch.tensor([[1., 2, 3], [4, 2, 6], [2, 8, 1]], device=device))
            # Translate/rotate the world, then subtract the object CoM.
            center = torch.tensor([1., -2., 3.], device=device)
            transformed = points @ rotation.T + center
            torch.testing.assert_close(module.grasp_quality(transformed - center, mask), expected, atol=1e-6, rtol=1e-4)

    def test_missing_contacts_and_degenerate_geometry(self):
        for device in DEVICES:
            points = torch.tensor([[[.04, 0, 0], [0, .04, 0], [-.04, 0, 0], [0, -.04, 0]]], device=device)
            for count in range(3):
                mask = torch.arange(4, device=device)[None] < count
                invalid = points.clone()
                invalid[~mask] = float("nan")
                self.assertEqual(module.grasp_quality(invalid, mask).item(), 0.0)
            mask = torch.ones((1, 4), dtype=torch.bool, device=device)
            collinear = points.clone()
            collinear[..., 1:] = 0
            self.assertLess(module.grasp_quality(collinear, mask).item(), 1e-7)
            self.assertLess(module.grasp_quality(points[:, :1].expand(-1, 4, -1), mask).item(), 1e-7)
            three = mask.clone()
            three[:, -1] = False
            q3 = module.grasp_quality(points, three)
            self.assertGreater(q3.item(), 0.0)
            self.assertLess(q3.item(), module.grasp_quality(points, mask).item())
            invalid = points.clone()
            invalid[:, -1] = float("nan")
            torch.testing.assert_close(module.grasp_quality(invalid, mask), q3)

    def test_random_grasps_match_singular_values(self):
        # Independent reference: squared smallest singular value of explicit G.
        torch.manual_seed(42)
        for device in DEVICES:
            points = torch.randn((16, 4, 3), device=device, dtype=torch.float64) * .04
            mask = torch.rand((16, 4), device=device) > .2
            quality = module.grasp_quality(points, mask)
            for env in range(16):
                blocks = []
                for r in points[env, mask[env]]:
                    cross = torch.linalg.cross(r.expand(3, -1), torch.eye(3, device=device, dtype=r.dtype), dim=-1).T
                    blocks.append(torch.cat((torch.eye(3, device=device, dtype=r.dtype), cross)))
                if len(blocks) < 3:
                    expected = torch.zeros((), device=device, dtype=points.dtype)
                else:
                    expected = torch.linalg.svdvals(torch.cat(blocks, dim=1))[-1].square()
                torch.testing.assert_close(quality[env], expected, atol=1e-12, rtol=1e-8)

    def test_ema_margin_and_clipping(self):
        for device in DEVICES:
            quality = torch.tensor([0., 1e-4, .001, 1.], device=device)
            reward, ema, scale = module.shape_grasp_quality(quality, torch.zeros((), device=device))
            expected_ema = .03 * torch.tensor([.0001, 0, .0009, .9999], device=device).mean()
            torch.testing.assert_close(ema, expected_ema)
            torch.testing.assert_close(scale, .1 / (1e-6 + expected_ema))
            self.assertLess(reward[0].item(), 0)
            self.assertEqual(reward[1].item(), 0)
            self.assertGreater(reward[2].item(), 0)
            self.assertEqual(reward[3].item(), .5)
            _, next_ema, _ = module.shape_grasp_quality(quality, ema)
            torch.testing.assert_close(next_ema, .97 * ema + expected_ema)
            for initial, expected_scale in [(0., 20.), (10., .1)]:
                _, _, scale = module.shape_grasp_quality(quality[:1], torch.tensor(initial, device=device))
                self.assertEqual(scale.item(), torch.tensor(expected_scale).item())


if __name__ == "__main__":
    unittest.main()
