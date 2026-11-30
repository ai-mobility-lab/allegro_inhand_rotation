"""Fixed and randomized scale cache selection without Isaac Sim."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "grasp_cache", Path(__file__).resolve().parents[1] / "hora/tasks/isaaclab/grasp_cache.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GraspCacheTests(unittest.TestCase):
    def test_fixed_scale_ignores_training_buckets(self):
        for scale_list_init in (False, True):
            scales = module.rollout_cache_scales(False, scale_list_init, [.7, .8, .86], .9)
            self.assertEqual(scales, [.9])
        with tempfile.TemporaryDirectory() as directory:
            poses = np.arange(46, dtype=np.float32).reshape(2, 23)
            np.save(Path(directory) / "hand_grasp_50k_s09.npy", poses)
            loaded = module.load_grasp_cache_arrays(directory, "hand", scales)
            self.assertEqual(list(loaded), ["0.9"])
            np.testing.assert_array_equal(loaded["0.9"], poses)

    def test_randomized_scale_keeps_training_bucket_order(self):
        self.assertEqual(module.rollout_cache_scales(True, True, [.8, .7], .9), [.8, .7])
        with self.assertRaisesRegex(ValueError, "scaleListInit"):
            module.rollout_cache_scales(True, False, [.7], .9)

    def test_missing_scale_never_substitutes_other_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            np.save(Path(directory) / "hand_grasp_50k_s08.npy", np.zeros((1, 23)))
            with self.assertRaisesRegex(FileNotFoundError, "baseObjScale=0.9"):
                module.load_grasp_cache_arrays(directory, "hand", [.9])

    def test_invalid_scales_and_cache_data(self):
        for scale in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                module.rollout_cache_scales(False, False, [], scale)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hand_grasp_50k_s09.npy"
            for poses in (np.zeros((0, 23)), np.zeros((1, 22)), np.full((1, 23), np.nan)):
                np.save(path, poses)
                with self.assertRaises(ValueError):
                    module.load_grasp_cache_arrays(directory, "hand", [.9])


if __name__ == "__main__":
    unittest.main()
