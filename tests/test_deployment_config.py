"""Saved-config discovery and stage-2 loading without ROS or physical hardware."""
import importlib
from pathlib import Path
import queue
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf

from hora.algo.models.models import ActorCritic
from hora.algo.models.running_mean_std import RunningMeanStd
from scripts.collect_deployment_feelsight_gui import CollectionGUI
from scripts.dataset_collection.deployment_capture import SampleBus
from scripts.dataset_collection.deployment_config import find_deployment_config, load_deployment_config
from scripts.dataset_collection.deployment_devices import PolicyWorker

with patch.dict("sys.modules", {"hora.algo.deploy.robots.allegro_ros2": Mock()}):
    single = importlib.import_module("hora.algo.deploy.deploy_ros2")


def snapshot(priv_dim=21, stage2=True):
    return OmegaConf.create({
        "seed": 42, "checkpoint": "", "rl_device": "cuda:0",
        "task": {"name": "LeftAllegroHandDigitContactHora", "env": {
            "numObservations": 96, "numActions": 16,
            "hora": {"propHistoryLen": 30, "privInfoDim": priv_dim},
            "asset": {"handAsset": "assets/allegro/allegro_digit_left_custom.urdf"},
            "object": {"type": "saved_object"}, "baseObjScale": 0.8,
            "grasp_cache_name": "saved_hand",
        }},
        "train": {
            "network": {"mlp": {"units": [64, 32]}, "priv_mlp": {"units": [32, 8]}},
            "ppo": {"priv_info": True, "priv_info_dim": "${task.env.hora.privInfoDim}",
                    "proprio_adapt": stage2},
        },
        "deployment": {"initial_pose": [0.0] * 16, "reset_seconds": 2.5},
    })


def save_checkpoint(path, priv_dim):
    model = ActorCritic({
        "actions_num": 16, "input_shape": (96,), "actor_units": [64, 32],
        "priv_mlp_units": [32, 8], "priv_info": True, "proprio_adapt": True,
        "priv_info_dim": priv_dim,
    })
    torch.save({"model": model.state_dict(),
                "running_mean_std": RunningMeanStd((96,)).state_dict(),
                "sa_mean_std": RunningMeanStd((30, 32)).state_dict()}, path)


class DeploymentConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "stage2_nn/best.pth"
        self.checkpoint.parent.mkdir()

    def save_config(self, name="config_stage2.yaml", **kwargs):
        path = self.root / name
        OmegaConf.save(snapshot(**kwargs), path)
        return path

    def test_stage2_snapshot_preferred_and_cli_overrides_applied_last(self):
        self.save_config("config_stage1.yaml", stage2=False)
        source = self.save_config()
        cfg, found = load_deployment_config(
            self.checkpoint, ["deployment.object_scale=0.9", "deployment.reset_seconds=1"], device="cpu")
        self.assertEqual(found, source)
        self.assertEqual(cfg.train.ppo.priv_info_dim, 21)
        self.assertEqual(cfg.train.network.mlp.units, [64, 32])
        self.assertEqual(cfg.task.env.object.type, "saved_object")
        self.assertEqual(cfg.deployment.object_scale, 0.9)
        self.assertEqual(cfg.deployment.reset_seconds, 1)
        self.assertEqual(cfg.deployment.hand_side, None)
        self.assertEqual(cfg.rl_device, "cpu")
        self.assertEqual(cfg.checkpoint, str(self.checkpoint))

    def test_missing_and_ambiguous_configs_require_explicit_selection(self):
        with self.assertRaisesRegex(FileNotFoundError, "No config"):
            find_deployment_config(self.checkpoint)
        source = self.save_config()
        self.save_config("config_second_stage2.yaml")
        with self.assertRaisesRegex(ValueError, "Multiple training configs"):
            find_deployment_config(self.checkpoint)
        _, found = load_deployment_config(self.checkpoint, explicit=source)
        self.assertEqual(found, source)

    def test_checkpoint_directory_precedes_parent_run_directory(self):
        self.save_config()
        source = self.save_config("stage2_nn/config.yaml", priv_dim=9)
        cfg, found = load_deployment_config(self.checkpoint)
        self.assertEqual(found, source)
        self.assertEqual(cfg.train.ppo.priv_info_dim, 9)

    def test_legacy_snapshot_gets_deployment_defaults_and_student_enabled(self):
        saved = snapshot(stage2=False)
        del saved.deployment
        OmegaConf.save(saved, self.root / "config.yaml")
        cfg, _ = load_deployment_config(self.checkpoint, ["deployment.grasp_cache_name=override"])
        self.assertEqual(cfg.deployment.reset_seconds, 4.0)
        self.assertEqual(cfg.deployment.grasp_cache_name, "override")
        self.assertTrue(cfg.train.ppo.proprio_adapt)
        self.assertEqual(cfg.train.ppo.priv_info_dim, 21)

    def test_task_mismatch_and_incomplete_snapshot_rejected(self):
        source = self.save_config()
        with self.assertRaisesRegex(ValueError, "differs from training task"):
            load_deployment_config(self.checkpoint, task="AllegroHandHora")
        source.write_text("defaults: []\n")
        with self.assertRaisesRegex(ValueError, "complete training snapshot"):
            load_deployment_config(self.checkpoint, explicit=source)

    def test_worker_switches_9_to_21_and_failed_load_preserves_policy_and_metadata(self):
        grad_enabled = torch.is_grad_enabled()
        self.addCleanup(torch.set_grad_enabled, grad_enabled)
        worker = PolicyWorker({}, "cpu", 20, SampleBus(), queue.Queue())
        worker.connect = Mock(side_effect=lambda config: setattr(worker, "io", Mock()))
        gui = CollectionGUI.__new__(CollectionGUI)
        gui.policy, gui.config = worker, worker.config
        gui.recorder = SimpleNamespace(writer=None, commands=queue.Queue())
        gui.args = SimpleNamespace(overrides=[], training_config=None, task=None, device="cpu")
        gui.checkpoint = Mock()
        gui.checkpoint.get.return_value = str(self.checkpoint)
        gui.persist, gui.message = Mock(), Mock()

        for dim in (9, 21):
            source = self.save_config(priv_dim=dim)
            save_checkpoint(self.checkpoint, dim)
            gui.load_checkpoint()
            worker.handle(*worker.commands.get_nowait())  # Pause before loading.
            command, request = worker.commands.get_nowait()
            cfg = request["config"]
            worker.handle(command, request)
            gui.sync_policy_config()
            self.assertIs(worker.config, cfg)
            self.assertEqual(gui.config_snapshot["train"]["ppo"]["priv_info_dim"], dim)
            self.assertEqual(gui.kinematics.side, "left")
            self.assertFalse(worker.ready)
            self.assertEqual(worker.config_path, str(source))

        player = worker.session.player
        self.assertEqual(player.model.env_mlp.mlp[0].in_features, 21)
        inputs = {"obs": torch.randn(1, 96), "proprio_hist": torch.randn(1, 30, 32)}
        with patch.object(player.model.env_mlp, "forward", side_effect=AssertionError("teacher called")):
            action = player.model.act_inference(inputs)
        self.assertEqual(tuple(action.shape), (1, 16))
        self.assertTrue(torch.isfinite(action).all())
        old_session, old_config = worker.session, worker.config
        broken = OmegaConf.create(OmegaConf.to_container(cfg))
        broken.train.ppo.priv_info_dim = 9
        worker.loading = True
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            worker.handle("load", dict(path=str(self.checkpoint), config=broken, config_path="wrong.yaml"))
        gui.sync_policy_config()
        self.assertIs(worker.session, old_session)
        self.assertIs(worker.config, old_config)
        self.assertEqual(worker.config_path, str(source))
        self.assertEqual(gui.config_snapshot["train"]["ppo"]["priv_info_dim"], 21)
        self.assertFalse(worker.loading)
        worker.io.command_joint_position.assert_not_called()


if __name__ == "__main__":
    unittest.main()
