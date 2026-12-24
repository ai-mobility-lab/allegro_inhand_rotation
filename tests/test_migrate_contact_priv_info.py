"""Saved-config migration, backups, and filename-based variant selection."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "migration", ROOT / "scripts/migrate_contact_priv_info.py",
)
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)

CONFIG = """# Preserve this comment and the interpolation below.
task:
  name: LeftAllegroHandDigitContactHora
  env:
    hora:
      privInfoDim: DIMENSION
    privInfo:
      enableObjPos: true  # object flag
      enableObjMass: false
train:
  ppo:
    priv_info_dim: ${task.env.hora.privInfoDim}
"""


class MigrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def config(self, relative, dimension=17):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CONFIG.replace("DIMENSION", str(dimension)))
        return path

    def run_script(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return migration.main([str(self.root), *args])

    def test_preview_apply_multiple_snapshots_and_idempotence(self):
        paths = [
            self.config("lemon_obs2_17_1/config.yaml"),
            self.config("lemon_obs2_17_1/config_123_hash.yaml"),
            self.config("lemon_obs2_17_1/stage2_nn/config.yaml"),
            self.config("lemon_obs_21_1/config.yaml", 21),
        ]
        originals = {p: p.read_bytes() for p in paths}
        self.assertEqual(self.run_script(), 0)
        for path in paths:
            self.assertEqual(path.read_bytes(), originals[path])
        self.assertFalse(list(self.root.rglob("*.bak")))
        self.assertEqual(self.run_script("--apply"), 0)
        for path in paths:
            original = originals[path].decode()
            variant = "obs_21" if "obs_21" in str(path) else "obs2_17"
            addition = f"      contactVariant: {variant}\n"
            self.assertEqual(path.read_text().replace(addition, ""), original)
            expected = yaml.safe_load(original)
            expected["task"]["env"]["privInfo"]["contactVariant"] = variant
            self.assertEqual(yaml.safe_load(path.read_text()), expected)
            backup = path.with_name(path.name + migration.BACKUP_SUFFIX)
            self.assertEqual(backup.read_bytes(), originals[path])
        self.assertEqual(self.run_script("--apply"), 0)

    def test_inference_boundaries_and_single_run_root(self):
        for label in ("obs0_17", "obs1_17", "obs2_17", "obs3_17", "obs4_17", "obs_21"):
            folder = self.root / f"lemon_{label}_3"
            path = folder / "stage1_nn/config.yaml"
            self.assertEqual(migration.infer_variant(path, folder), label)
        for label in ("obs_17", "obs_13", "obs5_17", "obs_210", "xobs2_17", "baseline"):
            path = self.root / label / "config.yaml"
            self.assertIsNone(migration.infer_variant(path, self.root))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            migration.infer_variant(self.root / "obs1_17_obs2_17/config.yaml", self.root)

    def test_unknown_labels_and_archives(self):
        ambiguous = self.config("lemon_obs_17_1/config.yaml")
        archive = self.config("backup_old/lemon_obs4_17_1/config.yaml")
        original = ambiguous.read_bytes()
        self.assertEqual(self.run_script("--apply"), 0)
        self.assertEqual(ambiguous.read_bytes(), original)
        self.assertEqual(archive.read_bytes(), original)
        self.assertEqual(self.run_script("--apply", "--include-backups"), 0)
        self.assertIn("contactVariant: obs4_17", archive.read_text())
        self.assertEqual(ambiguous.read_bytes(), original)

    def test_preflight_error_prevents_all_writes(self):
        good = self.config("a_obs1_17/config.yaml")
        bad = self.config("z_obs_21/config.yaml", 17)
        original = good.read_bytes()
        self.assertEqual(self.run_script("--apply"), 1)
        self.assertEqual(good.read_bytes(), original)
        self.assertEqual(bad.read_bytes(), original)
        self.assertFalse(list(self.root.rglob("*.bak")))

    def test_null_selector_crlf_and_conflicts(self):
        original = CONFIG.replace("DIMENSION", "17").replace(
            "    privInfo:\n", "    privInfo:\n      contactVariant: null # keep comment\n",
        ).replace("\n", "\r\n")
        self.assertEqual(
            migration.updated_config(original, "obs3_17"),
            original.replace("contactVariant: null", "contactVariant: obs3_17"),
        )
        with self.assertRaisesRegex(ValueError, "conflicts"):
            migration.updated_config(original.replace("null #", "obs4_17 #"), "obs3_17")
        with self.assertRaisesRegex(ValueError, "priv_info_dim"):
            migration.updated_config(original.replace("${task.env.hora.privInfoDim}", "21"), "obs3_17")

    def test_existing_backup_is_not_overwritten(self):
        path = self.config("lemon_obs2_17/config.yaml")
        original = path.read_bytes()
        backup = path.with_name(path.name + migration.BACKUP_SUFFIX)
        backup.write_text("original snapshot")
        self.assertEqual(self.run_script("--apply"), 1)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(backup.read_text(), "original snapshot")


if __name__ == "__main__":
    unittest.main()
