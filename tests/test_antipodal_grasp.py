"""Antipodal geometry, finger pairing, and missing-contact checks without Isaac Sim."""

import importlib.util
import math
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "antipodal_grasp", ROOT / "hora/tasks/isaaclab/antipodal_grasp.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
COS_TOLERANCE = math.cos(math.radians(10.0))


def contacts(device):
    # Index/ring oppose along x; thumb/middle oppose along y. Forces on fingers
    # point OUT from the object. All four contacts initially pass.
    positions = torch.tensor(
        [[[-.04, 0, 0], [0, .04, 0], [.04, 0, 0], [0, -.04, 0]]],
        dtype=torch.float64, device=device,
    )
    return positions, positions / .04


class AntipodalGraspTests(unittest.TestCase):
    def test_either_pair_is_sufficient(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            positions = positions.repeat(4, 1, 1)
            forces = forces.repeat(4, 1, 1)
            forces[1, 0] = 0  # thumb-middle only
            forces[2, 3] = 0  # index-ring only
            forces[3, [0, 3]] = 0  # neither
            cost, pairs = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            torch.testing.assert_close(cost, torch.tensor([0., 0., 0., 1.], dtype=cost.dtype, device=device))
            self.assertEqual(pairs.tolist(), [[True, True], [True, False], [False, True], [False, False]])

    def test_opposed_normals_must_also_be_collinear(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            # Opposed normals perpendicular to their contact lines cannot pass.
            forces = forces.roll(1, dims=-1)
            cost, pairs = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertEqual(cost.item(), 1.0)
            self.assertFalse(pairs.any().item())
            # Reversing all forces must fail too; absolute dot products are wrong.
            _, forces = contacts(device)
            cost, _ = module.antipodal_grasp_penalty(positions, -forces, COS_TOLERANCE)
            self.assertEqual(cost.item(), 1.0)

    def test_both_normals_must_meet_angle_tolerance(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            positions = positions.repeat(4, 1, 1)
            forces = forces.repeat(4, 1, 1)
            forces[:, 0] = 0  # disable index-ring
            # Check the two ends independently, including the accepted boundary.
            for i, (finger, degrees) in enumerate([(3, 9.9), (3, 10.0), (3, 10.1), (1, 10.1)]):
                angle = math.radians(degrees)
                sign = -1 if finger == 3 else 1
                forces[i, finger] = torch.tensor(
                    [math.sin(angle), sign * math.cos(angle), 0], device=device, dtype=forces.dtype,
                )
            cost, pairs = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertEqual(cost[:2].tolist(), [0., 0.])
            self.assertTrue(((cost[2:] > 0) & (cost[2:] < .001)).all().item())
            torch.testing.assert_close(cost[2], cost[3])
            self.assertEqual(pairs[:, 0].tolist(), [True, True, False, False])

    def test_cost_decreases_continuously_as_alignment_improves(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            angles = [90., 80., 60., 45., 20., 10.01, 10.001, 10.]
            positions = positions.repeat(len(angles), 1, 1)
            forces = forces.repeat(len(angles), 1, 1)
            forces[:, 0] = 0  # disable index-ring
            for i, degrees in enumerate(angles):
                angle = math.radians(degrees)
                forces[i, 3, 0] = math.sin(angle)
                forces[i, 3, 1] = -math.cos(angle)
            cost, _ = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertAlmostEqual(cost[0].item(), 1.)
            self.assertEqual(cost[-1].item(), 0.)
            self.assertTrue((cost[:-1] > cost[1:]).all().item())
            self.assertLess(cost[-2].item(), 1e-5)
            self.assertLess(cost[-3].item(), 1e-4)

    def test_better_pair_and_worse_endpoint_determine_cost(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            # Thumb-middle endpoints at 60 and 30 degrees: 60 determines cost.
            forces[:, 3, 0] = math.sin(math.radians(60))
            forces[:, 3, 1] = -math.cos(math.radians(60))
            forces[:, 1, 0] = math.sin(math.radians(30))
            forces[:, 1, 1] = math.cos(math.radians(30))
            # Index-ring has one endpoint at 45 degrees and is the better pair.
            forces[:, 0, 0] = -math.cos(math.radians(45))
            forces[:, 0, 1] = math.sin(math.radians(45))
            cost, pairs = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertFalse(pairs.any().item())
            self.assertAlmostEqual(cost.item(), 1 - math.cos(math.radians(45)) / COS_TOLERANCE)
            forces[:, 0] = 0  # now the thumb-middle pair determines cost
            cost, _ = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertAlmostEqual(cost.item(), 1 - math.cos(math.radians(60)) / COS_TOLERANCE)

    def test_invalid_weak_and_coincident_contacts_fail(self):
        for device in DEVICES:
            for failure in ("nan_position", "inf_position", "nan_force", "inf_force", "zero_force",
                            "weak_force", "threshold_force", "coincident", "near_coincident"):
                with self.subTest(device=device, failure=failure):
                    positions, forces = contacts(device)
                    forces[:, 0] = 0  # only thumb-middle could succeed
                    if failure in ("nan_position", "inf_position"):
                        positions[:, 3] = float("nan" if failure == "nan_position" else "inf")
                    elif failure in ("nan_force", "inf_force"):
                        forces[:, 3] = float("nan" if failure == "nan_force" else "inf")
                    elif failure in ("zero_force", "weak_force", "threshold_force"):
                        forces[:, 3] *= {"zero_force": 0., "weak_force": .005, "threshold_force": .01}[failure]
                    else:
                        positions[:, 3] = positions[:, 1]
                        if failure == "near_coincident":
                            positions[:, 3, 1] -= 1e-7
                    cost, pairs = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
                    self.assertEqual(cost.item(), 1.0)
                    self.assertFalse(pairs.any().item())
            positions, forces = contacts(device)
            positions[:] = float("nan")
            forces[:] = 0
            cost, _ = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertEqual(cost.item(), 1.0)

    def test_unrequested_pair_does_not_satisfy_condition(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            # Only index/thumb contact, perfectly antipodal to one another.
            positions[:, 3] = positions[:, 2]
            forces[:, 3] = forces[:, 2]
            forces[:, [1, 2]] = 0
            cost, _ = module.antipodal_grasp_penalty(positions, forces, COS_TOLERANCE)
            self.assertEqual(cost.item(), 1.0)

    def test_frame_invariance_and_unequal_force_magnitudes(self):
        for device in DEVICES:
            positions, forces = contacts(device)
            rotation, _ = torch.linalg.qr(torch.tensor(
                [[1., 2, 3], [4, 2, 6], [2, 8, 1]], dtype=positions.dtype, device=device,
            ))
            translation = torch.tensor([1., -2., 3.], dtype=positions.dtype, device=device)
            scales = torch.tensor([.1, 2., .5, 10.], dtype=forces.dtype, device=device)
            cost, pairs = module.antipodal_grasp_penalty(
                positions @ rotation.T + translation,
                (forces * scales[None, :, None]) @ rotation.T,
                COS_TOLERANCE,
            )
            self.assertEqual(cost.item(), 0.0)
            self.assertTrue(pairs.all().item())


if __name__ == "__main__":
    unittest.main()
