"""Training-snapshot discovery and evaluation overrides, without Isaac Sim.

Run using the IsaacLab Python environment (requires Hydra and OmegaConf).
"""

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_policy import find_training_config, load_evaluation_config


class EvaluationConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        self.checkpoint = self.run / "stage1_nn" / "best.pth"
        self.checkpoint.parent.mkdir()
        self.checkpoint.touch()
        self.source = self.run / "config_11251152_abcdef.yaml"
        self.source.write_text("""task_name: ${task.name}
seed: 123
sim_device: cuda:7
rl_device: cuda:7
headless: false
test: false
checkpoint: ''
wandb:
  enabled: true
task:
  name: LeftAllegroHandDigitHora
  on_evaluation: false
  env:
    numEnvs: 8192
    episodeLength: 400
    forceScale: 2
    randomForceProbScalar: 0.25
    forceDecay: 0.7
    reward:
      graspQualityRewardScale: 0.1
    hora:
      privInfoDim: 37
    object:
      type: training_object
    randomization:
      randomizeMass: true
      randomizeCOM: true
      randomizeFriction: true
      randomizePDGains: true
      randomizeScale: true
      randomizeScaleList: [0.7, 0.8]
      jointNoiseScale: 0.005
  sim:
    dt: 0.0125
    use_gpu: ${contains:'cuda',${...sim_device}}
train:
  algo: PPO
  network:
    mlp:
      units: [13, 7]
  load_path: ${..checkpoint}
  ppo:
    priv_info: false
    priv_info_dim: ${task.env.hora.privInfoDim}
    proprio_adapt: false
    num_actors: ${...task.env.numEnvs}
""")
        self.args = SimpleNamespace(training_config=self.source, checkpoint=self.checkpoint,
                                    task=None, stage=1, seed=42, headless=True,
                                    device="cuda:0", num_envs=4, episode_steps=12)

    def test_discovers_run_config_and_prefers_checkpoint_directory(self):
        self.assertEqual(find_training_config(self.checkpoint), self.source)
        local = self.checkpoint.parent / "config.yaml"
        local.write_bytes(self.source.read_bytes())
        self.assertEqual(find_training_config(self.checkpoint, stage=1), local)

    def test_stage_selects_matching_snapshot_in_shared_run(self):
        adapt = self.run / "config_11260000_abcdef.yaml"
        adapt.write_text(self.source.read_text().replace("algo: PPO", "algo: ProprioAdapt"))
        self.assertEqual(find_training_config(self.checkpoint, stage=1), self.source)
        self.assertEqual(find_training_config(self.checkpoint, stage=2), adapt)
        self.assertEqual(find_training_config(self.checkpoint, self.source, stage=2), self.source)

    def test_skips_wrong_stage_beside_checkpoint_and_reads_nested_algo(self):
        local = self.checkpoint.parent / "config.yaml"
        saved = OmegaConf.load(self.source)
        del saved.train.algo
        saved.task.train = {"algo": "ProprioAdapt"}
        OmegaConf.save(saved, local)
        self.assertEqual(find_training_config(self.checkpoint, stage=1), self.source)
        self.assertEqual(find_training_config(self.checkpoint, stage=2), local)

    def test_wrong_stage_alone_does_not_match(self):
        with self.assertRaisesRegex(ValueError, "No training config.*stage 2.*ProprioAdapt"):
            find_training_config(self.checkpoint, stage=2)

    def test_ambiguous_config_requires_explicit_selection(self):
        other = self.run / "config_11260000_abcdef.yaml"
        other.write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "Multiple training configs.*stage 1.*PPO"):
            find_training_config(self.checkpoint, stage=1)
        self.assertEqual(find_training_config(self.checkpoint, self.source), self.source)

    def test_missing_config_does_not_fall_back_to_repository(self):
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, "No training config"):
            find_training_config(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            find_training_config(self.checkpoint, self.source)

    def test_uses_training_values_and_resolves_runtime_interpolations(self):
        original = self.source.read_bytes()
        cfg = load_evaluation_config(self.args, [])
        self.assertEqual(cfg.task.name, "LeftAllegroHandDigitHora")
        self.assertEqual(cfg.task.env.reward.graspQualityRewardScale, .1)
        self.assertEqual(cfg.task.env.reward.rotationDirection, -1)  # legacy snapshot
        self.assertEqual(cfg.task.env.object.type, "training_object")
        self.assertEqual(cfg.task.sim.dt, .0125)
        self.assertEqual(list(cfg.train.network.mlp.units), [13, 7])
        self.assertEqual(cfg.train.ppo.priv_info_dim, 37)
        self.assertFalse(cfg.train.ppo.priv_info)
        self.assertFalse(cfg.task.env.randomization.randomizeMass)
        self.assertEqual(cfg.task.env.numEnvs, 4)
        self.assertEqual(cfg.train.ppo.num_actors, 4)
        self.assertEqual(cfg.task.env.episodeLength, 13)
        self.assertEqual(cfg.train.load_path, str(self.checkpoint))
        self.assertTrue(cfg.task.sim.use_gpu)
        self.assertTrue(cfg.test)
        self.assertFalse(cfg.wandb.enabled)
        self.assertEqual(self.source.read_bytes(), original)
        # The effective snapshot can be saved without unresolved interpolations.
        self.assertNotIn("${", OmegaConf.to_yaml(cfg, resolve=True))

    def test_explicit_overrides_and_stage2(self):
        self.args.stage = 2
        cfg = load_evaluation_config(self.args, [
            "task.env.reward.graspQualityRewardScale=0.5",
            "task.env.randomization.randomizeMass=True",
            "task.env.numEnvs=1000", "+task.env.newOption=[1,2]",
        ])
        self.assertEqual(cfg.task.env.reward.graspQualityRewardScale, .5)
        self.assertTrue(cfg.task.env.randomization.randomizeMass)
        self.assertEqual(list(cfg.task.env.newOption), [1, 2])
        self.assertEqual(cfg.task.env.numEnvs, 4)
        self.assertEqual(cfg.train.algo, "ProprioAdapt")
        self.assertTrue(cfg.train.ppo.proprio_adapt)

    def test_saved_rotation_direction_is_used_for_both_stages(self):
        for direction in (-1, 1):
            saved = OmegaConf.load(self.source)
            saved.task.env.reward.rotationDirection = direction
            OmegaConf.save(saved, self.source)
            for stage in (1, 2):
                self.args.stage = stage
                cfg = load_evaluation_config(self.args, [])
                self.assertEqual(cfg.task.env.reward.rotationDirection, direction)

    def test_rotation_direction_override_and_validation(self):
        cfg = load_evaluation_config(self.args, ["++task.env.reward.rotationDirection=1"])
        self.assertEqual(cfg.task.env.reward.rotationDirection, 1)
        for value in ("0", "2", "true", "clockwise", "null"):
            with self.assertRaisesRegex(ValueError, "rotationDirection must be"):
                load_evaluation_config(self.args, [f"++task.env.reward.rotationDirection={value}"])

    def test_training_tasks_inherit_and_accept_direction_override(self):
        import hydra
        from evaluate_policy import REPO_ROOT

        # Register the repository's resolvers before composing training configs.
        load_evaluation_config(self.args, [])
        with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
            for task in ("AllegroHandHora", "LeftAllegroHandHora", "RightAllegroHandHora",
                         "LeftAllegroHandDigitHora", "LeftAllegroHandDigitContactHora"):
                cfg = hydra.compose(config_name="config", overrides=[f"task={task}"])
                self.assertEqual(cfg.task.env.reward.rotationDirection, -1)
                cfg = hydra.compose(config_name="config", overrides=[
                    f"task={task}", "task.env.reward.rotationDirection=1",
                ])
                self.assertEqual(cfg.task.env.reward.rotationDirection, 1)

    def test_training_script_force_overrides_use_task_defaults(self):
        original = self.source.read_bytes()
        cfg = load_evaluation_config(self.args, [])
        self.assertEqual(cfg.task.env.forceScale, 0)
        self.assertEqual(cfg.task.env.randomForceProbScalar, 0)
        # Force decay stays as trained; evaluation disables mass randomization.
        self.assertEqual(cfg.task.env.forceDecay, .7)
        self.assertFalse(cfg.task.env.randomization.randomizeMass)
        self.assertEqual(self.source.read_bytes(), original)

    def test_collection_randomization_defaults_use_fixed_scale_and_preserve_noise(self):
        cfg = load_evaluation_config(self.args, [])
        for key in ("randomizeMass", "randomizeCOM", "randomizeFriction", "randomizePDGains"):
            self.assertFalse(cfg.task.env.randomization[key], key)
        self.assertFalse(cfg.task.env.randomization.randomizeScale)
        self.assertEqual(cfg.task.env.baseObjScale, .8)
        self.assertEqual(list(cfg.task.env.randomization.randomizeScaleList), [.7, .8])
        self.assertEqual(cfg.task.env.randomization.jointNoiseScale, .005)

    def test_explicit_evaluation_force_overrides_take_precedence(self):
        cfg = load_evaluation_config(self.args, [
            "task.env.forceScale=1.5", "task.env.randomForceProbScalar=0.1",
        ])
        self.assertEqual(cfg.task.env.forceScale, 1.5)
        self.assertEqual(cfg.task.env.randomForceProbScalar, .1)

    def test_task_mismatch_fails_instead_of_replacing_training_task(self):
        self.args.task = "LeftAllegroHandDigitContactHora"
        with self.assertRaisesRegex(ValueError, "differs from training task"):
            load_evaluation_config(self.args, [])


if __name__ == "__main__":
    unittest.main()
