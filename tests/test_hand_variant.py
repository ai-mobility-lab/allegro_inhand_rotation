"""Hand/cache selection across grasp generation, training, and recorded rollouts."""

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import hydra
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_policy import load_evaluation_config
from dataset_collection.config import load_collection_config, save_collection_config
from dataset_collection.neuralfeels_compat import NeuralFeelsAllegro
from hora.utils.hand_asset import normalize_digit_hand_config, validate_digit_hand_config


class HandVariantTests(unittest.TestCase):
    def setUp(self):
        for name, resolver in {
            "eq": lambda x, y: x.lower() == y.lower(),
            "contains": lambda x, y: x.lower() in y.lower(),
            "if": lambda pred, a, b: a if pred else b,
            "resolve_default": lambda default, arg: default if arg == "" else arg,
        }.items():
            if not OmegaConf.has_resolver(name):
                OmegaConf.register_new_resolver(name, resolver)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        self.checkpoint = self.run / "stage1_nn" / "best.pth"
        self.checkpoint.parent.mkdir()
        self.checkpoint.touch()
        self.source = self.run / "config.yaml"
        self.args = SimpleNamespace(
            training_config=self.source, checkpoint=self.checkpoint, task=None, stage=1,
            seed=42, headless=True, device="cuda:0", num_envs=2, episode_steps=12,
            object_name=None,
        )

    def compose(self, task, variant):
        with hydra.initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            return hydra.compose(config_name="config", overrides=[
                f"task={task}", f"task.env.asset.handVariant={variant}",
            ])

    def test_grasp_and_training_tasks_select_matching_asset_and_cache(self):
        for variant, cache in (("custom", "allegro_digit_left_custom"),
                               ("neuralfeels", "allegro_digit_left")):
            for task in ("LeftAllegroHandDigitGrasp", "LeftAllegroHandDigitHora",
                         "LeftAllegroHandDigitContactHora"):
                cfg = self.compose(task, variant)
                validate_digit_hand_config(cfg.task.env)
                self.assertEqual(cfg.task.env.grasp_cache_name, cache)
                path = ROOT / cfg.task.env.asset.handAsset
                self.assertEqual(path.name, f"allegro_digit_left_{variant}.urdf")
                links = {link.get("name") for link in ET.parse(path).findall("link")}
                self.assertTrue(set(cfg.task.env.asset.fingertipLinkNames) <= links)

    def test_saved_hand_is_preserved_in_evaluation_and_both_collectors(self):
        for variant in ("custom", "neuralfeels"):
            trained = self.compose("LeftAllegroHandDigitContactHora", variant)
            for resolved in (False, True):
                OmegaConf.save(trained, self.source, resolve=resolved)
                for stage in (1, 2):
                    self.args.stage = stage
                    evaluated = load_evaluation_config(self.args, [])
                    collected, source = load_collection_config(self.args, self.checkpoint, stage, [])
                    for cfg in (evaluated, collected):
                        self.assertEqual(cfg.task.env.asset.handAsset, trained.task.env.asset.handAsset)
                        self.assertEqual(cfg.task.env.grasp_cache_name, trained.task.env.grasp_cache_name)
                    self.assertEqual(collected.task.env.episodeLength, self.args.episode_steps + 2)
                    self.assertEqual(collected.task.env.numEnvs, 1)
                    self.assertEqual(collected.train.ppo.proprio_adapt, stage == 2)
                    save_collection_config(self.run, collected, source)
                    saved = OmegaConf.load(self.run / "collection_config.yaml")
                    self.assertEqual(saved.task.env.asset.handAsset, trained.task.env.asset.handAsset)
                    self.assertEqual((self.run / "training_config.yaml").read_bytes(), source.read_bytes())

    def test_legacy_snapshot_keeps_explicit_asset_and_cache(self):
        cfg = self.compose("LeftAllegroHandDigitHora", "custom")
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        del cfg.task.env.asset.handVariant
        cfg.task.env.grasp_cache_name = "legacy_custom_cache"
        OmegaConf.save(cfg, self.source)
        for evaluated in (load_evaluation_config(self.args, []),
                          load_collection_config(self.args, self.checkpoint, 1, [])[0]):
            self.assertEqual(evaluated.task.env.grasp_cache_name, "legacy_custom_cache")
            self.assertEqual(evaluated.task.env.asset.handAsset, cfg.task.env.asset.handAsset)

    def test_invalid_variant_and_mismatched_snapshot_fail(self):
        cfg = self.compose("LeftAllegroHandDigitHora", "typo")
        with self.assertRaisesRegex(ValueError, "handVariant must be"):
            validate_digit_hand_config(cfg.task.env)
        cfg = self.compose("LeftAllegroHandDigitHora", "neuralfeels")
        cfg.task.env.grasp_cache_name = "allegro_digit_left_custom"
        with self.assertRaisesRegex(ValueError, "other hand variant"):
            validate_digit_hand_config(cfg.task.env)
        cfg = self.compose("LeftAllegroHandDigitHora", "custom")
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        cfg.task.env.asset.handVariant = "neuralfeels"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_digit_hand_config(cfg.task.env)

    def test_renamed_asset_in_old_snapshots_preserves_cache_and_source(self):
        for selector in (False, True):
            for resolved in (False, True):
                cfg = self.compose("LeftAllegroHandDigitHora", "custom")
                if selector:
                    cfg.task.env.asset.handVariant = "elastomer"
                    cfg.task.env.grasp_cache_name = (
                        "${if:${eq:${.asset.handVariant},elastomer},"
                        "allegro_digit_left,allegro_digit_left_${.asset.handVariant}}"
                    )
                else:
                    cfg.task.env.asset.handAsset = "assets/allegro/allegro_digit_left_elastomer.urdf"
                    cfg.task.env.grasp_cache_name = "legacy_cache"
                    del cfg.task.env.asset.handVariant
                expected_cache = "allegro_digit_left_custom" if selector else "legacy_cache"
                OmegaConf.save(cfg, self.source, resolve=resolved)
                original = self.source.read_bytes()
                results = [load_evaluation_config(self.args, [])]
                results.extend(load_collection_config(self.args, self.checkpoint, stage, [])[0]
                               for stage in (1, 2))
                for loaded in results:
                    self.assertEqual(loaded.task.env.asset.handAsset,
                                     "assets/allegro/allegro_digit_left_custom.urdf")
                    self.assertEqual(loaded.task.env.grasp_cache_name, expected_cache)
                    if selector:
                        self.assertEqual(loaded.task.env.asset.handVariant, "custom")
                self.assertEqual(self.source.read_bytes(), original)

        # Grasp generation/training receive plain dictionaries at the env builder.
        env_cfg = OmegaConf.to_container(self.compose("LeftAllegroHandDigitGrasp", "elastomer").task.env,
                                        resolve=True)
        normalize_digit_hand_config(env_cfg)
        validate_digit_hand_config(env_cfg)
        self.assertEqual(env_cfg["asset"]["handVariant"], "custom")
        self.assertEqual(env_cfg["grasp_cache_name"], "allegro_digit_left_custom")

    def test_existing_cache_prefix_is_reserved_for_neuralfeels(self):
        for variant in ("custom", "neuralfeels"):
            for selector in (False, True):
                cfg = self.compose("LeftAllegroHandDigitHora", variant)
                cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
                cfg.task.env.grasp_cache_name = "allegro_digit_left"
                if not selector:
                    del cfg.task.env.asset.handVariant
                if variant == "custom":
                    with self.assertRaisesRegex(ValueError, "other hand variant"):
                        validate_digit_hand_config(cfg.task.env)
                OmegaConf.save(cfg, self.source)
                original = self.source.read_bytes()
                expected = "allegro_digit_left_custom" if variant == "custom" else "allegro_digit_left"
                results = [load_evaluation_config(self.args, [])]
                results.extend(load_collection_config(self.args, self.checkpoint, stage, [])[0]
                               for stage in (1, 2))
                for loaded in results:
                    self.assertEqual(loaded.task.env.grasp_cache_name, expected)
                    self.assertEqual(loaded.task.env.asset.handAsset, cfg.task.env.asset.handAsset)
                self.assertEqual(self.source.read_bytes(), original)

    def test_dataset_fk_uses_selected_thumb_geometry(self):
        from scipy.spatial.transform import Rotation

        poses = []
        for variant in ("custom", "neuralfeels"):
            cfg = self.compose("LeftAllegroHandDigitHora", variant)
            hand = NeuralFeelsAllegro(ROOT / cfg.task.env.asset.handAsset)
            poses.append(hand.poses(np.zeros(16), np.eye(4)))
        custom_tips, custom_cameras = poses[0]
        neural_tips, neural_cameras = poses[1]
        np.testing.assert_allclose(custom_tips[:3], neural_tips[:3])
        yaw = np.eye(4)
        yaw[:3, :3] = Rotation.from_euler("z", 1.047).as_matrix()
        np.testing.assert_allclose(custom_tips[3] @ yaw, neural_tips[3], atol=1e-12)
        self.assertFalse(np.allclose(custom_cameras[3], neural_cameras[3]))


if __name__ == "__main__":
    unittest.main()
