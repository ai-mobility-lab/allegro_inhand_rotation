"""COM-to-line costs, world-Z fallback, and invalid inputs without Isaac Sim."""

import importlib.util
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "grasp_com", ROOT / "hora/tasks/isaaclab/grasp_com.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


def fingertips(device, count=1, dtype=torch.float64):
    # Thumb-middle along y at z=.01; index-ring along x at z=-.01.
    positions = torch.tensor(
        [[[-.04, 0, -.01], [0, .04, .01], [.04, 0, -.01], [0, -.04, .01]]],
        device=device, dtype=dtype,
    ).repeat(count, 1, 1)
    com = torch.zeros((count, 3), device=device, dtype=dtype)
    radius = torch.full((count,), .04, device=device, dtype=dtype)
    return positions, com, radius


class GraspComTests(unittest.TestCase):
    def test_sign_boundary_and_bounded_cost(self):
        for device in DEVICES:
            for dtype in (torch.float32, torch.float64):
                positions, com, radius = fingertips(device, 6, dtype)
                com[:, 2] = com.new_tensor([0., .01, -.01, .03, -.03, .10])
                for projected in (True, False):
                    cost, valid = module.grasp_com_penalty(positions, com, radius, projected)
                    torch.testing.assert_close(cost, cost.new_tensor([0., 0., 0., .5, .5, 1.]))
                    self.assertTrue(valid.all().item())
                    self.assertEqual(cost.dtype, dtype)
                    self.assertEqual(cost.device, positions.device)

    def test_projection_only_constrains_common_normal(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 2)
            positions[:, :, 2] = 0  # intersecting lines in the xy plane
            com[:, :2] = 1.0  # well outside the fingertip polygon
            com[1, 2] = .02
            cost, valid = module.grasp_com_penalty(positions, com, radius)
            torch.testing.assert_close(cost, cost.new_tensor([0., .25]))
            self.assertTrue(valid.all().item())

    def test_parallel_fallback_penalizes_vertical_escape_only(self):
        for device in DEVICES:
            for dtype in (torch.float32, torch.float64):
                positions, com, radius = fingertips(device, 6, dtype)
                # Parallel horizontal pairs, with midpoint heights +/-.01.
                positions[:, 1] = positions[:, 3] + positions[:, 2] - positions[:, 0]
                com[:, 2] = com.new_tensor([0., .01, -.01, .03, -.03, .10])
                cost, valid = module.grasp_com_penalty(positions, com, radius)
                torch.testing.assert_close(cost, cost.new_tensor([0., 0., 0., .5, .5, 1.]))
                self.assertTrue(valid.all().item())
                com[:, :2] = com.new_tensor([1., -2.])
                shifted, _ = module.grasp_com_penalty(positions, com, radius)
                torch.testing.assert_close(shifted, cost)

    def test_vertical_parallel_lines_use_midpoint_heights(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 4)
            # World Z is parallel to these lines. The fallback still uses
            # midpoint heights, not shortest perpendicular COM-to-line vectors.
            positions[:] = positions.new_tensor(
                [[.02, 0, -.04], [.01, 0, .04], [.02, 0, .04], [.01, 0, -.04]]
            )
            com[:] = com.new_tensor([[0., 0., 0.], [.015, 0., .02], [.01, 0., -.02], [1., 1., 0.]])
            cost, valid = module.grasp_com_penalty(positions, com, radius)
            torch.testing.assert_close(cost, cost.new_tensor([0., .25, .25, 0.]))
            self.assertTrue(valid.all().item())
            unprojected, _ = module.grasp_com_penalty(positions, com, radius, False)
            torch.testing.assert_close(unprojected, cost.new_tensor([.125, 0., 0., 1.]))

    def test_world_z_fallback_switches_to_common_normal_above_threshold(self):
        for device in DEVICES:
            for dtype in (torch.float32, torch.float64):
                positions, com, radius = fingertips(device, 5, dtype)
                # The common normal is world Y; it differs from world Z on
                # either side of the 0.2 threshold, exercising both branches.
                sin_angle = positions.new_tensor([0., .1, .1999, .2001, .3])
                direction = torch.stack((sin_angle, torch.zeros_like(sin_angle),
                                         (1 - sin_angle.square()).sqrt()), dim=-1)
                positions[:, 3] = positions.new_tensor([.01, 0., -.03])
                positions[:, 1] = positions.new_tensor([.01, 0., .05])
                midpoint_ir = positions.new_tensor([.02, 0., -.01])
                positions[:, 0] = midpoint_ir - .04 * direction
                positions[:, 2] = midpoint_ir + .04 * direction
                com[:] = com.new_tensor([0., .02, .03])
                cost, valid = module.grasp_com_penalty(positions, com, radius)
                torch.testing.assert_close(cost, cost.new_tensor([.5, .5, .5, .25, .25]))
                self.assertTrue(valid.all().item())

    def test_invariance_respects_world_z_fallback(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 3)
            com[:] = com.new_tensor([.01, -.02, .03])
            # Exercise nonparallel, parallel, and nearly parallel branches.
            positions[1:, 1] = positions[1:, 3] + positions[1:, 2] - positions[1:, 0]
            positions[2, 1, 2] += .002
            rotation, _ = torch.linalg.qr(positions.new_tensor([[1., 2, 3], [4, 2, 6], [2, 8, 1]]))
            yaw = positions.new_tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
            translation = positions.new_tensor([1., -2., 3.])
            shifted = positions.clone()
            shifted[:, [3, 1]] += 3 * (positions[:, 1] - positions[:, 3])[:, None]
            shifted[:, [0, 2]] -= 2 * (positions[:, 2] - positions[:, 0])[:, None]
            for projected in (True, False):
                expected, _ = module.grasp_com_penalty(positions, com, radius, projected)
                # A yaw rotation and translation preserve the world-Z fallback.
                transformed, valid = module.grasp_com_penalty(
                    positions @ yaw.T + translation,
                    com @ yaw.T + translation, radius, projected,
                )
                torch.testing.assert_close(transformed, expected, atol=1e-12, rtol=1e-10)
                self.assertTrue(valid.all().item())
                for perm in ([0, 3, 2, 1], [2, 1, 0, 3], [3, 2, 1, 0]):
                    swapped, _ = module.grasp_com_penalty(positions[:, perm], com, radius, projected)
                    torch.testing.assert_close(swapped, expected)
                # Arbitrary frame rotations and sliding endpoints along a line
                # preserve only the common-normal and unprojected formulations.
                geometric = slice(0, 1) if projected else slice(None)
                transformed, _ = module.grasp_com_penalty(
                    positions[geometric] @ rotation.T + translation,
                    com[geometric] @ rotation.T + translation, radius[geometric], projected,
                )
                torch.testing.assert_close(transformed, expected[geometric], atol=1e-12, rtol=1e-10)
                actual, _ = module.grasp_com_penalty(
                    shifted[geometric], com[geometric], radius[geometric], projected,
                )
                torch.testing.assert_close(actual, expected[geometric], atol=1e-12, rtol=1e-10)

    def test_radius_and_geometry_scaling(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 4)
            com[:, 2] = .03
            # Include a small but valid grasp to catch an oversized denominator floor.
            scale = radius.new_tensor([.00025, .5, 1., 2.])
            for projected in (True, False):
                expected, _ = module.grasp_com_penalty(positions, com, radius, projected)
                resized, _ = module.grasp_com_penalty(
                    positions * scale[:, None, None], com * scale[:, None], radius * scale, projected,
                )
                torch.testing.assert_close(resized, expected)
                actual, _ = module.grasp_com_penalty(positions, com, radius * scale, projected)
                torch.testing.assert_close(actual, (expected / scale.square()).clamp(max=1.))

    def test_all_contact_combinations(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 16)
            com[:, 2] = -.02
            expected = []
            expected_valid = []
            for mask in range(16):
                for finger in range(4):
                    if not mask & (1 << finger):
                        positions[mask, finger] = float("nan")
                thumb_middle = (mask & 0b1010) == 0b1010
                index_ring = (mask & 0b0101) == 0b0101
                expected_valid.append(thumb_middle or index_ring)
                if thumb_middle and index_ring:
                    expected.append(.75 * .25)
                elif thumb_middle:
                    expected.append(.75**2)
                elif index_ring:
                    expected.append(.25**2)
                else:
                    expected.append(1.)
            for projected in (True, False):
                cost, valid = module.grasp_com_penalty(positions, com, radius, projected)
                torch.testing.assert_close(cost, cost.new_tensor(expected))
                self.assertEqual(valid.tolist(), expected_valid)

    def test_one_pair_squares_positive_height_of_closest_point(self):
        for device in DEVICES:
            positions, com, radius = fingertips(device, 4)
            positions[:, [1, 3]] = float("nan")
            # On z = x + .02, the point closest to the origin has z = .01.
            positions[:, [0, 2], 2] = positions.new_tensor([-.02, .06])
            com[:, 2] = com.new_tensor([0., .02, .04, -.10])
            for projected in (True, False):
                cost, valid = module.grasp_com_penalty(positions, com, radius, projected)
                torch.testing.assert_close(cost, cost.new_tensor([.25**2, 0., 0., 1.]))
                self.assertTrue(valid.all().item())

    def test_invalid_inputs_and_degenerate_pairs_do_not_contaminate_batch(self):
        for device in DEVICES:
            for projected in (True, False):
                positions, com, radius = fingertips(device, 13)
                com[:, 2] = .03
                positions[1, 0] = float("nan")
                positions[2, 3] = float("inf")
                com[3, 0] = float("nan")
                com[4, 1] = float("inf")
                radius[5:9] = radius.new_tensor([0., -1., float("nan"), float("inf")])
                positions[9, 3] = positions[9, 1]
                positions[10, 0] = positions[10, 2]
                positions[11, 0] = positions[11, 2] + positions.new_tensor([1e-7, 0, 0])
                positions[12] = float("nan")
                cost, valid = module.grasp_com_penalty(positions, com, radius, projected)
                self.assertEqual(valid.tolist(), [True] * 3 + [False] * 6 + [True] * 3 + [False])
                torch.testing.assert_close(cost, cost.new_tensor([.5] + [0.] * 11 + [1.]))

    def test_random_geometry_against_scalar_reference(self):
        torch.manual_seed(42)
        for device in DEVICES:
            positions, com, radius = fingertips(device, 24)
            positions = torch.randn_like(positions) * .04
            com = torch.randn_like(com) * .04
            for projected in (True, False):
                expected = []
                for p, center, rad in zip(positions, com, radius):
                    vectors, directions = [], []
                    for first, second in ((3, 1), (0, 2)):
                        direction = p[second] - p[first]
                        t = torch.dot(center - p[first], direction) / torch.dot(direction, direction)
                        vectors.append(p[first] + t * direction - center)
                        directions.append(direction / direction.norm())
                    normal = torch.cross(*directions, dim=-1)
                    score = torch.dot(*vectors)
                    if projected and normal.norm() > .2:
                        normal /= normal.norm()
                        score = torch.dot(vectors[0], normal) * torch.dot(vectors[1], normal)
                    elif projected:
                        height_tm = .5 * (p[3, 2] + p[1, 2]) - center[2]
                        height_ir = .5 * (p[0, 2] + p[2, 2]) - center[2]
                        score = height_tm * height_ir
                    expected.append(min(1., max(0., (score / rad.square()).item())))
                cost, valid = module.grasp_com_penalty(positions, com, radius, projected)
                torch.testing.assert_close(cost, cost.new_tensor(expected), atol=1e-12, rtol=1e-10)
                self.assertTrue(valid.all().item())

    def test_finite_gradients_and_com_derivative(self):
        for device in DEVICES:
            for projected in (True, False):
                positions, com, radius = fingertips(device, 4)
                # Check both the common normal and the parallel world-Z fallback.
                positions[2:, 1] = positions[2:, 3] + positions[2:, 2] - positions[2:, 0]
                com[:, 2] = com.new_tensor([.03, .10, .03, .10])
                positions.requires_grad_()
                com.requires_grad_()
                radius.requires_grad_()
                cost, _ = module.grasp_com_penalty(positions, com, radius, projected)
                cost.sum().backward()
                for tensor in (positions, com, radius):
                    self.assertTrue(torch.isfinite(tensor.grad).all().item())
                torch.testing.assert_close(com.grad[:, 2], com.new_tensor([
                    2 * .03 / .04**2, 0., 2 * .03 / .04**2, 0.,
                ]))  # saturated costs have zero derivative


if __name__ == "__main__":
    unittest.main()
