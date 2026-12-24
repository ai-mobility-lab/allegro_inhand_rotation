"""Saved visualization settings and checkpoint selection without Isaac Sim."""

from pathlib import Path
import sys
import tempfile
import unittest

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visualize_policy import height_levels, height_overlay, load_visualization_config


class HeightGuideTests(unittest.TestCase):
    def test_normal_keeps_the_saved_reset_and_only_recovery_changes_it(self):
        for saved in (0.625, 0.645):
            with self.subTest(saved=saved):
                self.assertEqual(height_levels(saved, "normal"), (saved, 0.590))
                self.assertEqual(height_levels(saved, "recovery"), (0.590, saved))

    def test_disabled_overlay_needs_no_viewport(self):
        with height_overlay(None, 0.625, None):
            pass


class VisualizationConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run = Path(directory.name)
        for stage, algo in ((1, "PPO"), (2, "ProprioAdapt")):
            checkpoint = self.run / f"stage{stage}_nn" / "best.pth"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            cfg = OmegaConf.create({
                "seed": 100,
                "headless": True,
                "checkpoint": "old/stage1_nn/best.pth",
                "wandb": {"enabled": True},
                "task": {
                    "name": "LeftAllegroHandDigitContactHora",
                    "env": {
                        "numEnvs": 16384, "forceScale": 2, "randomForceProbScalar": 0.25,
                        "randomization": {"randomizeMass": True, "randomizeScaleList": [0.8, 0.9]},
                        "object": {"type": "saved_object"},
                        "reward": {"rotationDirection": 1},
                        "hora": {"privInfoDim": 17},
                    },
                },
                "train": {
                    "algo": algo, "load_path": "old/stage1_nn/best.pth",
                    "ppo": {"num_actors": "${...task.env.numEnvs}", "priv_info_dim": "${task.env.hora.privInfoDim}"},
                },
            })
            OmegaConf.save(cfg, self.run / f"config_{stage}.yaml")

    def test_stage_selects_snapshot_and_checkpoint_without_writing(self):
        def files():
            return {path: path.read_bytes() for path in self.run.rglob("*") if path.is_file()}

        before = files()
        for stage, count in ((1, 2), (2, 64)):
            cfg, source = load_visualization_config(self.run, stage)
            self.assertEqual(source, self.run / f"config_{stage}.yaml")
            self.assertEqual(cfg.checkpoint, str(self.run / f"stage{stage}_nn" / "best.pth"))
            self.assertEqual(cfg.train.load_path, cfg.checkpoint)
            self.assertEqual(cfg.train.ppo.proprio_adapt, stage == 2)
            self.assertEqual(cfg.train.ppo.num_actors, count)
            self.assertEqual(cfg.train.ppo.priv_info_dim, 17)
            self.assertEqual(cfg.task.env.object.type, "saved_object")
            self.assertEqual(cfg.task.env.reward.rotationDirection, 1)
            self.assertEqual(cfg.task.env.forceScale, 0)
            self.assertFalse(cfg.task.env.randomization.randomizeMass)
            self.assertTrue(cfg.task.env.randomization.randomizeScale)
            self.assertEqual(list(cfg.task.env.randomization.randomizeScaleList), [0.8, 0.9])
            self.assertTrue(cfg.test)
            self.assertFalse(cfg.headless)
            self.assertFalse(cfg.wandb.enabled)
        self.assertEqual(before, files())

    def test_ambiguous_stage_lists_choices_and_accepts_explicit_path(self):
        other = self.run / "config_other.yaml"
        other.write_bytes((self.run / "config_2.yaml").read_bytes())
        with self.assertRaisesRegex(ValueError, r"config_2.yaml.*config_other.yaml.*--training_config"):
            load_visualization_config(self.run, 2)
        cfg, source = load_visualization_config(self.run, 2, other, num_envs=3)
        self.assertEqual(source, other)
        self.assertEqual(cfg.train.ppo.num_actors, 3)

    def test_wrong_stage_and_missing_inputs_fail_before_launch(self):
        with self.assertRaisesRegex(ValueError, "Stage 2 requires ProprioAdapt"):
            load_visualization_config(self.run, 2, self.run / "config_1.yaml")
        (self.run / "config_2.yaml").unlink()
        with self.assertRaisesRegex(ValueError, "No training config.*stage 2"):
            load_visualization_config(self.run, 2)
        (self.run / "stage1_nn/best.pth").unlink()
        with self.assertRaisesRegex(ValueError, "Checkpoint does not exist"):
            load_visualization_config(self.run, 1)


if __name__ == "__main__":
    unittest.main()
