"""Deployment regression tests using CPU tensors and fake ROS I/O."""

import importlib
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from hora.algo.deploy.grasp_pose import GraspPoseSource, HORA_SIM_PERM
from hora.algo.deploy.interactive import DeploymentHand, InteractiveDeployment


# Import the actual players and conversions without requiring a ROS installation.
with patch.dict("sys.modules", {"hora.algo.deploy.robots.allegro_ros2": Mock()}):
    single = importlib.import_module("hora.algo.deploy.deploy_ros2")
    dual = importlib.import_module("hora.algo.deploy.deploy_ros2_two_hands")


def config(directory="cache", **options):
    return {
        "seed": 42,
        "task": {"env": {
            "object": {"type": "test_object"}, "baseObjScale": 0.8,
            "grasp_cache_name": "test_hand",
        }},
        "deployment": {"grasp_cache_root": str(directory), **options},
    }


class GraspPoseTests(unittest.TestCase):
    def test_exact_object_scale_and_cache_joint_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_object"
            path.mkdir()
            rows = np.arange(69).reshape(3, 23)
            np.save(path / "test_hand_grasp_50k_s08.npy", rows)
            source = GraspPoseSource(config(directory))
            expected_index = np.random.default_rng(42).integers(3)
            pose = source.sample(Mock(side_effect=AssertionError("cache already uses sim order")))
            np.testing.assert_equal(pose, rows[expected_index, :16][HORA_SIM_PERM])
            with self.assertRaises(FileNotFoundError):
                GraspPoseSource(config(directory, object_scale=0.9))
            with self.assertRaises(FileNotFoundError):
                GraspPoseSource(config(directory, object_type="other_object"))

    def test_explicit_pose_bypasses_cache_and_preserves_allegro_order(self):
        pose = np.arange(16, dtype=float)
        source = GraspPoseSource(config("missing", initial_pose=pose))
        for convert in (single._obs_allegro2hora, dual._obs_allegro2hora_left):
            np.testing.assert_equal(source.sample(convert), convert(pose))
        for pose in ([0] * 15, [float("nan")] * 16):
            with self.assertRaises(ValueError):
                GraspPoseSource(config(initial_pose=pose))

    def test_side_override_and_cache_object_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other_object"
            path.mkdir()
            np.save(path / "left_hand_grasp_50k_s09.npy", np.zeros((1, 23)))
            cfg = config(directory, left={"grasp_cache_name": "left_hand", "object_scale": 0.9})
            cfg["task"]["env"]["grasp_cache_object_type"] = "other_object"
            source = GraspPoseSource(cfg, "left")
            self.assertEqual(source.path.parent.name, "other_object")
            self.assertEqual(source.path.name, "left_hand_grasp_50k_s09.npy")

    def test_invalid_cache_rejected_before_hardware_start(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_object"
            path.mkdir()
            for poses in (np.zeros((0, 23)), np.zeros((2, 16)), np.full((1, 23), np.inf)):
                np.save(path / "test_hand_grasp_50k_s08.npy", poses)
                with self.assertRaises(ValueError):
                    GraspPoseSource(config(directory))


class FakeIO:
    def __init__(self, pose):
        self.pose = pose.copy()
        self.commands = []
        self.go_safe = Mock()
        self.timer = SimpleNamespace(cancel=Mock())

    def poll_joint_position(self, **kwargs):
        return self.pose

    def command_joint_position(self, pose):
        self.commands.append(pose.copy())
        self.pose = pose.copy()

    def create_timer(self, period, callback):
        # Complete initialization before the terminal receives its first command.
        callback()
        callback()
        return self.timer


class DeploymentControlTests(unittest.TestCase):
    def setUp(self):
        self.grad_enabled = torch.is_grad_enabled()
        self.addCleanup(torch.set_grad_enabled, self.grad_enabled)
        self.output = patch("builtins.print").start()
        self.addCleanup(patch.stopall)

    def make_session(self, two_hands=False):
        # Distinct per-finger values catch accidental swaps in actual player conversions.
        pose = [0.05, 0.4, 0.5, 0.6, 0.1, 0.7, 0.8, 0.9,
                0.15, 1.0, 1.1, 1.2, 1.0, 0.3, 0.2, 0.1]
        cfg = config(initial_pose=pose)
        if two_hands:
            player = dual.HardwarePlayerTwoHands(config=cfg, device="cpu", hz=2)
            bindings = [
                ("_right", dual._obs_allegro2hora_right, dual._action_hora2allegro_right,
                 player.pose_sources["right"]),
                ("_left", dual._obs_allegro2hora_left, dual._action_hora2allegro_left,
                 player.pose_sources["left"]),
            ]
        else:
            player = single.HardwarePlayer(config=cfg, device="cpu", hz=2)
            bindings = [("", single._obs_allegro2hora, single._action_hora2allegro, player.pose_source)]
        hands = []
        for suffix, from_allegro, to_allegro, source in bindings:
            io = FakeIO(single._reorder_imrt2timr(np.array(pose)))
            hand = DeploymentHand(
                player, io, source,
                lambda q, convert=from_allegro: convert(single._reorder_timr2imrt(q)),
                lambda q, convert=to_allegro: single._reorder_imrt2timr(convert(q)),
                from_allegro, suffix,
            )
            hands.append(hand)
            setattr(player, "model" + suffix, SimpleNamespace(
                act_inference=Mock(return_value=torch.ones((1, 16)) * 0.1)
            ))
            setattr(player, "running_mean_std" + suffix, torch.nn.Identity())
            setattr(player, "sa_mean_std" + suffix, torch.nn.Identity())
        if two_hands:
            player.allegro_ios = {"right": hands[0].io, "left": hands[1].io}
        else:
            player.allegro = hands[0].io
        return InteractiveDeployment(player, hands, reset_seconds=1), np.array(pose)

    def test_left_hand_cache_and_policy_use_physical_finger_order(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = config(directory, reset_seconds=0.05)
            cfg["task"]["name"] = "LeftAllegroHandDigitContactHora"
            cfg["task"]["env"]["asset"] = {"handAsset": "assets/allegro/allegro_digit_left_custom.urdf"}
            # Simulation finger-major: physical ring, thumb, middle, index on the left hand.
            q = np.array([0.05, 0.4, 0.5, 0.6, 1.0, 0.3, 0.2, 0.1,
                          0.1, 0.7, 0.8, 0.9, 0.15, 1.0, 1.1, 1.2])
            cache = np.zeros((1, 23))
            cache[0, :16] = q[HORA_SIM_PERM]
            path = Path(directory) / "test_object"
            path.mkdir()
            np.save(path / "test_hand_grasp_50k_s08.npy", cache)
            player = single.HardwarePlayer(config=cfg, device="cpu")
            self.assertEqual(player.side, "left")
            expected_ros = np.concatenate([q[4:8], q[12:16], q[8:12], q[:4]])
            io = FakeIO(expected_ros)
            action = torch.zeros((1, 16))
            action[0, 0] = 0.1  # joint_0_0 must move physical ring joint30, not index joint10.
            player.model = SimpleNamespace(act_inference=Mock(return_value=action))
            player.running_mean_std = torch.nn.Identity()
            player.sa_mean_std = torch.nn.Identity()

            def exercise(session):
                session.reset()
                session.tick()
                np.testing.assert_allclose(io.commands[-1], expected_ros)
                np.testing.assert_allclose(player._last_obs_q.numpy(), q)
                session.command("start")
                session.tick()
                expected = expected_ros.copy()
                expected[12] += player.action_scale * 0.1
                np.testing.assert_allclose(io.commands[-1], expected)
                observed = q.copy()
                observed[0] += player.action_scale * 0.1
                np.testing.assert_allclose(player._last_obs_q.numpy(), observed)

            with patch.object(single, "start_allegro_io", return_value=io) as start, \
                    patch.object(single, "stop_allegro_io") as stop, \
                    patch.object(InteractiveDeployment, "run", autospec=True, side_effect=exercise):
                player.deploy()
            start.assert_called_once_with(side="left")
            stop.assert_called_once_with(io)

    def test_hand_side_selection_and_left_right_round_trip(self):
        cfg = config()
        self.assertEqual(single._configured_hand_side(cfg), "right")
        cfg["task"]["env"]["asset"] = {"handAsset": "assets/allegro/allegro_digit_left_custom.urdf"}
        self.assertEqual(single._configured_hand_side(cfg), "left")
        cfg["deployment"]["hand_side"] = "right"
        self.assertEqual(single._configured_hand_side(cfg), "right")
        cfg["deployment"]["hand_side"] = "invalid"
        with self.assertRaises(ValueError):
            single._configured_hand_side(cfg)
        q = np.arange(16, dtype=float)
        for side, command_conversion, observation_conversion in (
            ("right", dual._action_hora2allegro_right, dual._obs_allegro2hora_right),
            ("left", dual._action_hora2allegro_left, dual._obs_allegro2hora_left),
        ):
            expected = command_conversion(q)
            np.testing.assert_equal(single._action_hora2allegro(q, side), expected)
            np.testing.assert_equal(single._action_hora2allegro(torch.tensor(q).view(1, 16), side), expected)
            np.testing.assert_equal(single._obs_allegro2hora(q, side), observation_conversion(q))
            np.testing.assert_equal(single._obs_allegro2hora(expected, side), q)

    def test_wait_stop_resume_reset_for_both_players(self):
        for two_hands in (False, True):
            with self.subTest(two_hands=two_hands):
                session, pose = self.make_session(two_hands)
                session.reset()
                session.command("start")  # Never queue rotation while initializing.
                session.tick()
                session.tick()
                self.assertEqual(session.state, "paused")
                for hand in session.hands:
                    hand.get("model").act_inference.assert_not_called()
                    np.testing.assert_allclose(hand.io.commands[-1], single._reorder_imrt2timr(pose))
                    self.assertTrue(torch.equal(hand.get("prev_target"), hand.get("cur_target")))
                session.command("")
                session.tick()
                for hand in session.hands:
                    hand.get("model").act_inference.assert_called_once()
                session.command("stop")
                targets = [hand.get("cur_target").clone() for hand in session.hands]
                session.tick()
                for hand, target in zip(session.hands, targets):
                    self.assertTrue(torch.equal(hand.get("cur_target"), target))
                    hand.get("model").act_inference.assert_called_once()
                    hand.io.pose += 0.01  # Measured pose changes while paused.
                session.command("resume")
                for hand in session.hands:
                    observed = hand.observe()
                    expected = session.player._unscale(
                        observed, session.player.allegro_dof_lower, session.player.allegro_dof_upper
                    )[HORA_SIM_PERM]
                    torch.testing.assert_close(hand.get("obs_buf")[0, :16], expected)
                session.tick()
                session.command("reset")
                session.tick()
                session.tick()
                session.tick()
                self.assertEqual(session.state, "paused")
                for hand in session.hands:
                    self.assertEqual(hand.get("model").act_inference.call_count, 2)
                    np.testing.assert_allclose(hand.io.commands[-1], single._reorder_imrt2timr(pose))

    def test_stop_during_reset_can_resume_initialization(self):
        session, _ = self.make_session()
        session.reset()
        session.tick()
        session.command("stop")
        session.tick()
        self.assertEqual(session.reset_step, 1)
        session.command("resume")
        session.tick()
        self.assertEqual(session.state, "paused")
        self.assertFalse(session.reset_pending)
        session.hands[0].get("model").act_inference.assert_not_called()

    def test_reset_samples_again_and_rebuilds_history(self):
        session, _ = self.make_session()
        hand = session.hands[0]
        first = hand.from_ros(hand.io.pose)
        second = first + 0.05
        hand.source.sample = Mock(side_effect=[first, second])
        session.reset()
        session.tick()
        session.tick()
        session.command("start")
        session.tick()
        session.command("reset")
        session.tick()
        # The first reset command must already contain the full new pose.
        np.testing.assert_allclose(hand.io.commands[-1], hand.to_ros(second))
        self.assertEqual(session.state, "resetting")
        session.tick()
        self.assertEqual(hand.source.sample.call_count, 2)
        np.testing.assert_allclose(hand.io.commands[-1], hand.to_ros(second))
        targets = torch.tensor(second[HORA_SIM_PERM], dtype=torch.float32)
        torch.testing.assert_close(hand.get("obs_buf")[0, 16:32], targets)
        torch.testing.assert_close(hand.get("proprio_hist_buf")[0, :, 16:], targets.repeat(30, 1))
        self.assertEqual(session.state, "paused")

    def test_stop_serializes_with_inflight_policy_callback(self):
        session, _ = self.make_session()
        session.reset()
        session.tick()
        session.tick()
        session.command("start")
        entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
        def step():
            entered.set()
            self.assertTrue(release.wait(2))
        session.player._control_step = Mock(side_effect=step)
        worker = threading.Thread(target=session.tick)
        worker.start()
        self.assertTrue(entered.wait(2))
        stopper = threading.Thread(target=lambda: (session.command("stop"), stopped.set()))
        stopper.start()
        self.assertFalse(stopped.wait(0.05))
        release.set()
        worker.join(2)
        stopper.join(2)
        self.assertTrue(stopped.is_set())
        session.tick()
        session.player._control_step.assert_called_once()

    def test_terminal_quit_and_eof_cleanup(self):
        for data in (b"quit\n", b""):
            session, _ = self.make_session()
            with patch("select.select", return_value=([object()], [], [])), \
                    patch("os.read", return_value=data), patch("sys.stdin"):
                session.run()
            self.assertEqual(session.state, "closed")
            session.hands[0].io.timer.cancel.assert_called_once()
            session.hands[0].io.go_safe.assert_called_once()
            session.hands[0].get("model").act_inference.assert_not_called()

    def test_callback_error_exits_and_cleans_up(self):
        session, _ = self.make_session()
        session.hands[0].io.command_joint_position = Mock(side_effect=RuntimeError("publish failed"))
        with self.assertRaisesRegex(RuntimeError, "Deployment control failed"):
            session.run()
        session.hands[0].io.go_safe.assert_called_once()
        session.hands[0].io.timer.cancel.assert_called_once()


if __name__ == "__main__":
    unittest.main()
