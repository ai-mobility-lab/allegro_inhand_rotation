"""Episode metric and pre-reset lifecycle checks without Isaac Sim."""

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_policy import evaluation_env_class
from evaluation_metrics import EpisodeMetrics, ParallelEpisodeMetrics, contact_mask, save_report, signed_rotation_radians


def quat_z(angle):
    return np.array([math.cos(angle / 2), 0, 0, math.sin(angle / 2)])


class EvaluationMetricsTests(unittest.TestCase):
    def test_multiple_turns_and_quaternion_sign_changes(self):
        angles = np.linspace(0, -5 * math.pi, 101)
        quats = [quat_z(a) * (-1 if i % 2 else 1) for i, a in enumerate(angles)]
        angle = sum(signed_rotation_radians(a, b) for a, b in zip(quats, quats[1:]))
        self.assertAlmostEqual(angle / (2 * math.pi), 2.5)

    def test_reverse_motion_and_tilt(self):
        angles = [0, -.3, -.8, -.3, 0]
        self.assertAlmostEqual(sum(signed_rotation_radians(quat_z(a), quat_z(b))
                                   for a, b in zip(angles, angles[1:])), 0)
        self.assertAlmostEqual(signed_rotation_radians(quat_z(0), quat_z(.5)), -.5)
        self.assertEqual(signed_rotation_radians(quat_z(0), [math.cos(.2), math.sin(.2), 0, 0]), 0)

    def test_both_target_directions_and_small_angle_limit(self):
        for direction in (-1, 1):
            angles = np.linspace(0, direction * 5 * math.pi, 101)
            quats = [quat_z(a) * (-1 if i % 2 else 1) for i, a in enumerate(angles)]
            angle = sum(signed_rotation_radians(a, b, direction) for a, b in zip(quats, quats[1:]))
            self.assertAlmostEqual(angle / (2 * math.pi), 2.5)
            self.assertAlmostEqual(signed_rotation_radians(quat_z(0), quat_z(-direction * .5), direction), -.5)
            self.assertEqual(signed_rotation_radians(quat_z(0), [math.cos(.2), math.sin(.2), 0, 0], direction), 0)
            tiny = signed_rotation_radians(quat_z(0), quat_z(direction * 1e-14), direction)
            self.assertAlmostEqual(tiny / 1e-14, 1)

    def test_counterclockwise_target_survives_parallel_episode_resets(self):
        tracker = ParallelEpisodeMetrics(2, 4, .1, rotation_direction=1)
        for _ in range(2):
            for env_id in tracker.active_env_ids:
                tracker.add_step(env_id, quat_z(0), quat_z(math.pi / 2),
                                 [np.ones((2, 2), dtype=bool)], False, True)
        self.assertEqual(len(tracker.episodes), 4)
        for row in tracker.episodes:
            self.assertAlmostEqual(row["rotations"], .25)

    def test_full_image_threshold_inclusive_and_each_finger_counts(self):
        masks = [np.zeros((10, 10), dtype=np.uint8) for _ in range(4)]
        masks[0][0, 0] = 255  # exactly 1%, qualifies
        masks[1][0, 0] = 128  # matches the existing grayscale >127 convention
        masks[2][0, 0] = 127  # not active
        stats = EpisodeMetrics(.05)
        stats.add_step(quat_z(0), quat_z(-math.pi / 2), masks)
        row = stats.finish(0, terminated=True, truncated=False)
        self.assertEqual(row["episode_length_steps"], 1)
        self.assertEqual(row["episode_length_seconds"], .05)
        self.assertAlmostEqual(row["rotations"], .25)
        self.assertEqual(row["total_mask_images"], 4)
        self.assertEqual(row["qualifying_mask_images"], 2)
        self.assertEqual(row["contact_mask_ratio"], .5)

    def test_no_contact_all_contact_and_subthreshold(self):
        stats = EpisodeMetrics(.05)
        sparse = np.zeros((20, 20), dtype=bool)
        sparse[0, 0] = True  # 0.25% does not qualify
        stats.add_step(quat_z(0), quat_z(0), [sparse, np.zeros_like(sparse)])
        self.assertEqual(stats.finish(0, False, True)["contact_mask_ratio"], 0)
        stats.add_step(quat_z(0), quat_z(0), [np.ones_like(sparse)] * 2)
        self.assertEqual(stats.finish(0, False, True)["contact_mask_ratio"], .5)

    def test_depth_threshold_and_invalid_pixels(self):
        nominal = np.ones((2, 4))
        depth = np.array([[.5, .99, np.nan, 0], [np.inf, -.1, 1., .5]])
        mask = contact_mask(depth, nominal, .1, (4, 2))
        np.testing.assert_array_equal(mask, [[True, False, False, False], [False, False, False, True]])
        resized = contact_mask(depth, nominal, .1, (8, 4))
        np.testing.assert_array_equal(resized, mask.repeat(2, 0).repeat(2, 1))

    def test_pre_reset_hook_includes_terminal_measurement(self):
        class FakeEnv:
            def __init__(self):
                self.current = quat_z(0)
                self.previous = self.current.copy()
                self.steps = 0

            def _get_dones(self):
                return self.steps == 2, False

            def step(self):
                self.previous = self.current.copy()
                self.steps += 1
                self.current = quat_z(-self.steps * math.pi / 2)
                done = self._get_dones()
                if any(done):
                    self.current = quat_z(1.23)  # a new grasp must never be counted
                    self.steps = 0

        env = evaluation_env_class(FakeEnv)()
        stats = EpisodeMetrics(.05)
        completed = []

        def observe(source, terminated, truncated):
            stats.add_step(source.previous, source.current, [np.ones((10, 10), dtype=bool)] * 4)
            if terminated or truncated:
                completed.append(stats.finish(0, terminated, truncated))

        env.evaluation_callback = observe
        env.step()
        env.step()
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["episode_length_steps"], 2)
        self.assertEqual(completed[0]["total_mask_images"], 8)
        self.assertAlmostEqual(completed[0]["rotations"], .5)

    def test_saved_summary_includes_equal_and_length_weighted_means(self):
        rows = []
        for i, length in enumerate((1, 3)):
            stats = EpisodeMetrics(.1)
            for _ in range(length):
                stats.add_step(quat_z(0), quat_z(-.2), [np.full((10, 10), bool(i))] * 4)
            rows.append(stats.finish(i, i == 0, i == 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {"requested_episodes": 2, "max_episode_steps": 4}
            save_report(path, [], metadata, "running")
            empty_metrics = json.loads((path / "summary.json").read_text())["metrics"]
            self.assertIsNone(empty_metrics["rotations"]["mean"])
            self.assertIsNone(empty_metrics["contact_mask_ratio"]["length_weighted_mean"])
            self.assertIsNone(empty_metrics["contact_mask_ratio"]["truncated_mean"])
            partial = save_report(path, rows[1:], metadata, "running")
            self.assertEqual(partial["metrics"]["contact_mask_ratio"]["length_weighted_mean"], .75)
            save_report(path, rows, metadata, "complete")
            report = json.loads((path / "summary.json").read_text())
            self.assertEqual(report["completed_episodes"], 2)
            self.assertEqual(report["terminated_episodes"], 1)
            self.assertEqual(report["truncated_episodes"], 1)
            self.assertEqual(report["metrics"]["episode_length_steps"], {"min": 1, "max": 3, "mean": 2})
            self.assertEqual(report["metrics"]["contact_mask_ratio"],
                             {"min": 0, "max": 1, "mean": .5, "length_weighted_mean": .375,
                              "truncated_mean": 1})
            with (path / "episodes.csv").open() as stream:
                saved_rows = list(csv.DictReader(stream))
            self.assertEqual(len(saved_rows), 2)
            self.assertEqual(saved_rows[1]["total_mask_images"], "12")
            with (path / "summary.csv").open() as stream:
                summary_rows = {row["metric"]: row for row in csv.DictReader(stream)}
            self.assertEqual(len(summary_rows), 4)
            self.assertEqual(summary_rows["contact_mask_ratio"]["length_weighted_mean"], "0.375")
            self.assertEqual(summary_rows["rotations"]["length_weighted_mean"], "")
            self.assertEqual(float(summary_rows["contact_mask_ratio"]["truncated_mean"]), 1)
            self.assertEqual(summary_rows["rotations"]["truncated_mean"], "")

    def test_truncated_contact_mean_filters_episodes_and_includes_simultaneous_drop(self):
        rows = []
        # Equal episode weighting: truncated ratios 1/4 and 3/4 average to 1/2,
        # despite different lengths. A drop at the timeout still counts.
        for i, (length, contacts, terminated, truncated) in enumerate((
            (1, 4, True, False), (2, 1, False, True), (4, 3, True, True),
        )):
            stats = EpisodeMetrics(.1)
            masks = [np.full((2, 2), finger < contacts) for finger in range(4)]
            for _ in range(length):
                stats.add_step(quat_z(0), quat_z(0), masks)
            rows.append(stats.finish(i, terminated, truncated))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {"max_episode_steps": 4}
            no_timeouts = save_report(path, rows[:1], metadata, "running")
            self.assertIsNone(no_timeouts["metrics"]["contact_mask_ratio"]["truncated_mean"])
            with (path / "summary.csv").open() as stream:
                contact = next(row for row in csv.DictReader(stream) if row["metric"] == "contact_mask_ratio")
            self.assertEqual(contact["truncated_mean"], "")
            report = save_report(path, rows, metadata, "complete")
            self.assertEqual(report["truncated_episodes"], 2)
            self.assertEqual(report["metrics"]["contact_mask_ratio"]["truncated_mean"], .5)

    def test_parallel_async_resets_keep_episode_metrics_separate(self):
        tracker = ParallelEpisodeMetrics(2, 3, .1)
        self.assertEqual(tracker.quotas, [2, 1])
        # Env 0 drops every step; env 1 survives three steps. Both must receive
        # their preassigned quota even though env 0 finishes much sooner.
        for step in range(3):
            tracker.add_step(0, quat_z(0), quat_z(-.2),
                             [np.ones((10, 10), dtype=bool)] * 4, True, False)
            tracker.add_step(1, quat_z(-step * .1), quat_z(-(step + 1) * .1),
                             [np.zeros((10, 10), dtype=bool)] * 4, False, step == 2)
        self.assertEqual(tracker.active_env_ids, [])
        self.assertEqual(tracker.completed, [2, 1])
        self.assertEqual([row["env_id"] for row in tracker.episodes], [0, 0, 1])
        self.assertEqual([row["env_episode"] for row in tracker.episodes], [0, 1, 0])
        self.assertEqual([row["episode_length_steps"] for row in tracker.episodes], [1, 1, 3])
        self.assertEqual([row["total_mask_images"] for row in tracker.episodes], [4, 4, 12])
        self.assertEqual([row["contact_mask_ratio"] for row in tracker.episodes], [1, 1, 0])
        np.testing.assert_allclose([row["rotations"] for row in tracker.episodes],
                                   np.array([.2, .2, .3]) / (2 * math.pi))

    def test_parallel_simultaneous_completions_do_not_exceed_target(self):
        tracker = ParallelEpisodeMetrics(3, 5, .1)
        self.assertEqual(tracker.quotas, [2, 2, 1])
        for _ in range(3):
            for env_id in range(3):
                tracker.add_step(env_id, quat_z(0), quat_z(0),
                                 [np.zeros((10, 10), dtype=bool)] * 4, False, True)
        self.assertEqual(len(tracker.episodes), 5)
        self.assertEqual(tracker.completed, [2, 2, 1])
        self.assertEqual([row["episode"] for row in tracker.episodes], list(range(5)))

    def test_more_environments_than_requested_episodes(self):
        tracker = ParallelEpisodeMetrics(4, 2, .1)
        self.assertEqual(tracker.active_env_ids, [0, 1])
        self.assertEqual(tracker.quotas, [1, 1, 0, 0])
        tracker.add_step(2, None, None, [], True, False)
        self.assertEqual(tracker.episodes, [])

    def test_invalid_inputs_fail_instead_of_saving_misleading_metrics(self):
        for direction in (0, 2, True, None, "1", float("nan")):
            with self.assertRaisesRegex(ValueError, "rotationDirection must be"):
                EpisodeMetrics(.05, rotation_direction=direction)
        for threshold in (-1, 101, float("nan")):
            with self.assertRaises(ValueError):
                EpisodeMetrics(.05, threshold)
        stats = EpisodeMetrics(.05)
        with self.assertRaises(ValueError):
            stats.finish(0, False, True)
        with self.assertRaises(ValueError):
            stats.add_step(quat_z(0), quat_z(0), [])
        with self.assertRaises(ValueError):
            signed_rotation_radians([0, 0, 0, 0], quat_z(0))
        self.assertEqual(stats.steps, 0)


if __name__ == "__main__":
    unittest.main()
