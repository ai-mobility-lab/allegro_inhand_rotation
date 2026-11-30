"""Scale selection and loading for rotation-policy initial grasp states."""

from pathlib import Path

import numpy as np


def rollout_cache_scales(randomize_scale, scale_list_init, scale_list, base_scale):
    if randomize_scale:
        if not scale_list_init:
            raise ValueError("Randomized-scale rollouts require scaleListInit=True")
        scales = list(scale_list)
    else:
        scales = [base_scale]
    if not scales or any(not np.isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError("Grasp-cache scales must be finite and positive")
    return scales


def load_grasp_cache_arrays(directory, name, scales):
    arrays = {}
    for scale in scales:
        path = Path(directory) / f"{name}_grasp_50k_s{str(scale).replace('.', '')}.npy"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing grasp cache for object scale {scale}: {path}. "
                f"Generate grasps with task.env.baseObjScale={scale} and "
                "task.env.randomization.randomizeScale=False before running this rollout."
            )
        poses = np.load(path, allow_pickle=False)
        if poses.ndim != 2 or poses.shape[1] != 23 or len(poses) == 0 or not np.isfinite(poses).all():
            raise ValueError(f"Expected a nonempty finite (N, 23) grasp cache: {path}")
        arrays[str(scale)] = poses
    return arrays
