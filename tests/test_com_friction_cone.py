"""Analytical COM/friction-cone geometry checks, without Isaac Sim."""

import importlib.util
import math
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "com_friction_cone", ROOT / "hora/tasks/isaaclab/com_friction_cone.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


def contacts(device, count=1):
    # Index/ring oppose along x; thumb/middle oppose along y. Normal forces
    # act outward ON THE FINGERS. Cone axes point inward toward the object.
    positions = torch.tensor(
        [[[-.04, 0, 0], [0, .04, 0], [.04, 0, 0], [0, -.04, 0]]],
        dtype=torch.float64, device=device,
    ).repeat(count, 1, 1)
    forces = positions / .04
    com = torch.zeros((count, 3), dtype=positions.dtype, device=device)
    mu = torch.full((count, 4), .5, dtype=positions.dtype, device=device)
    return positions, forces, com, mu


class ComFrictionConeTests(unittest.TestCase):
    def test_com_in_either_intersection_is_sufficient(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device, 4)
            # All contacts are valid: COM location alone determines membership.
            com[1, 1] = .03  # thumb-middle only
            com[2, 0] = .03  # index-ring only
            com[3, 2] = .03  # outside both
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            torch.testing.assert_close(cost[:3], torch.zeros_like(cost[:3]))
            self.assertGreater(cost[3].item(), 0.)
            self.assertEqual(pairs.tolist(), [[True, True], [True, False], [False, True], [False, False]])

    def test_boundary_and_continuous_distance_cost(self):
        for device in DEVICES:
            offsets = [0., .02 - 1e-8, .02, .02 + 1e-8, .025, .03, .10]
            positions, forces, com, mu = contacts(device, len(offsets))
            com[:, 2] = torch.tensor(offsets, device=device, dtype=com.dtype)
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            # At z=.02, all four rays make atan(.5) with their cone axes.
            expected = ((com[:, 2] - .02) / math.sqrt(1.25) / .02).clamp(0., 1.)
            torch.testing.assert_close(cost, expected, atol=1e-14, rtol=1e-10)
            self.assertEqual(cost[:3].tolist(), [0., 0., 0.])
            self.assertTrue((cost[2:-1] < cost[3:]).all().item())
            self.assertLess(cost[3].item(), 1e-6)
            self.assertEqual(cost[-1].item(), 1.)
            self.assertTrue(pairs[:3].all().item())
            self.assertFalse(pairs[3:].any().item())

    def test_both_endpoints_and_per_contact_friction(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device, 4)
            forces[:, 0] = 0  # disable index-ring
            com[:, 2] = .03
            # atan(.75) is needed. Each endpoint independently controls the
            # intersection; widening only one cone cannot make the pair pass.
            mu[:, 3] = torch.tensor([.5, 1., .5, 1.], device=device)
            mu[:, 1] = torch.tensor([.5, .5, 1., 1.], device=device)
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            torch.testing.assert_close(cost[:3], cost[0].expand(3))
            self.assertGreater(cost[0].item(), 0.)
            self.assertEqual(cost[3].item(), 0.)
            self.assertEqual(pairs[:, 0].tolist(), [False, False, False, True])

    def test_apex_behind_cone_and_zero_friction(self):
        for device in DEVICES:
            for coefficient in (0., .5, 2.):
                positions, forces, com, mu = contacts(device, 3)
                forces[:, 0] = 0
                mu.fill_(coefficient)
                com[:, 1] = torch.tensor([-.04, -.045, 0.], device=device, dtype=com.dtype)
                cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
                torch.testing.assert_close(cost, torch.tensor([0., .25, 0.], device=device, dtype=cost.dtype))
                self.assertEqual(pairs[:, 0].tolist(), [True, False, True])
            positions, forces, com, mu = contacts(device)
            mu.zero_()
            com[:, 2] = .005  # distance from a zero-width cone (ray)
            cost, _ = module.com_friction_cone_penalty(positions, forces, com, mu)
            self.assertAlmostEqual(cost.item(), .25)

    def test_force_direction_is_not_sign_invariant(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device)
            cost, pairs = module.com_friction_cone_penalty(positions, -forces, com, mu)
            self.assertEqual(cost.item(), 1.)
            self.assertFalse(pairs.any().item())

    def test_invalid_contacts_do_not_contaminate_other_pair(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device, 3)
            positions[:, 0] = float("nan")  # only thumb-middle can succeed
            forces[1, 3] = 0
            forces[2, 3] = float("inf")
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            self.assertEqual(cost.tolist(), [0., 1., 1.])
            self.assertEqual(pairs.tolist(), [[True, False], [False, False], [False, False]])

    def test_invalid_or_weak_contacts_com_and_friction_fail(self):
        for device in DEVICES:
            for failure in ("position_nan", "position_inf", "force_nan", "force_inf",
                            "zero_force", "weak_force", "threshold_force", "com_nan", "com_inf",
                            "mu_nan", "mu_inf", "mu_negative"):
                with self.subTest(device=device, failure=failure):
                    positions, forces, com, mu = contacts(device)
                    forces[:, 0] = 0
                    if failure.startswith("position_"):
                        positions[:, 3] = float(failure.split("_")[1])
                    elif failure in ("force_nan", "force_inf"):
                        forces[:, 3] = float(failure.split("_")[1])
                    elif failure.endswith("_force"):
                        forces[:, 3] *= {"zero_force": 0., "weak_force": .005, "threshold_force": .01}[failure]
                    elif failure.startswith("com_"):
                        com[:] = float(failure.split("_")[1])
                    else:
                        mu[:, 3] = -1. if failure == "mu_negative" else float(failure.split("_")[1])
                    cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
                    self.assertEqual(cost.item(), 1.)
                    self.assertFalse(pairs.any().item())

    def test_unrequested_pair_cannot_satisfy_condition(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device)
            # Only index/thumb touch, each cone individually contains COM.
            forces[:, [1, 2]] = 0
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            self.assertEqual(cost.item(), 1.)
            self.assertFalse(pairs.any().item())

    def test_frame_invariance_and_force_magnitudes(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device)
            com[:, 2] = .03
            expected, expected_pairs = module.com_friction_cone_penalty(positions, forces, com, mu)
            rotation, _ = torch.linalg.qr(torch.tensor(
                [[1., 2, 3], [4, 2, 6], [2, 8, 1]], dtype=positions.dtype, device=device,
            ))
            translation = torch.tensor([1., -2., 3.], dtype=positions.dtype, device=device)
            scales = torch.tensor([.1, 2., .5, 10.], dtype=forces.dtype, device=device)
            cost, pairs = module.com_friction_cone_penalty(
                positions @ rotation.T + translation,
                (forces * scales[None, :, None]) @ rotation.T,
                com @ rotation.T + translation, mu,
            )
            torch.testing.assert_close(cost, expected, atol=1e-12, rtol=1e-10)
            torch.testing.assert_close(pairs, expected_pairs)

    def test_random_geometry_against_angular_distance_reference(self):
        # Independent scalar reference using the angle between COM and cone
        # axis, including both the cone-side and nearest-apex cases.
        torch.manual_seed(42)
        for device in DEVICES:
            positions = torch.randn((32, 4, 3), dtype=torch.float64, device=device) * .04
            forces = torch.randn_like(positions)
            com = torch.randn((32, 3), dtype=positions.dtype, device=device) * .04
            mu = torch.rand((32, 4), dtype=positions.dtype, device=device) * 3
            cost, pairs = module.com_friction_cone_penalty(positions, forces, com, mu, distance_scale=.2)
            reference, flags = [], []
            for env in range(len(positions)):
                distances = []
                for finger in range(4):
                    relative = (com[env] - positions[env, finger]).cpu()
                    normal = (-forces[env, finger] / forces[env, finger].norm()).cpu()
                    length = relative.norm().item()
                    theta = math.acos(max(-1., min(1., (relative @ normal).item() / length)))
                    excess = max(0., theta - math.atan(mu[env, finger].item()))
                    distances.append(length * math.sin(min(excess, math.pi / 2)))
                pair_distances = [max(distances[3], distances[1]), max(distances[0], distances[2])]
                reference.append(min(1., min(pair_distances) / .2))
                flags.append([value == 0. for value in pair_distances])
            torch.testing.assert_close(cost, torch.tensor(reference, dtype=cost.dtype, device=device), atol=1e-12, rtol=1e-10)
            self.assertEqual(pairs.tolist(), flags)

    def test_distance_scaling_and_finite_gradients(self):
        for device in DEVICES:
            positions, forces, com, mu = contacts(device)
            com[:, 2] = .03
            com.requires_grad_()
            cost, _ = module.com_friction_cone_penalty(positions, forces, com, mu)
            half_cost, _ = module.com_friction_cone_penalty(positions, forces, com, mu, distance_scale=.04)
            torch.testing.assert_close(half_cost, cost / 2)
            cost.sum().backward()
            self.assertTrue(torch.isfinite(com.grad).all().item())
            self.assertAlmostEqual(com.grad[0, 2].item(), 1. / math.sqrt(1.25) / .02)

    def test_invalid_parameters(self):
        inputs = contacts("cpu")
        for scale in (0., -1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "distance_scale"):
                module.com_friction_cone_penalty(*inputs, distance_scale=scale)
        for threshold in (-1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "min_contact_force"):
                module.com_friction_cone_penalty(*inputs, min_contact_force=threshold)


if __name__ == "__main__":
    unittest.main()
