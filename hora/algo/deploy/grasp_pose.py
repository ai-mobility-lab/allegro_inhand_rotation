"""Select deployment grasps without importing Isaac Sim or ROS."""

from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
HORA_SIM_PERM = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]


class GraspPoseSource:
    """Return finger-major policy poses; cache columns 16:23 describe the object."""

    def __init__(self, config, side=None):
        if config is None:
            raise ValueError("Deployment requires a task config; launch with python run.py checkpoint=...")
        env = config["task"]["env"]
        options = dict(config.get("deployment", {}))
        if side is not None:
            options.update({k: v for k, v in options.get(side, {}).items() if v is not None})
        self.rng = np.random.default_rng(config.get("seed", None))
        self.explicit_pose = options.get("initial_pose")
        self.poses = None
        self.path = None
        if self.explicit_pose is not None:
            # Explicit poses retain the old init_pose convention: index, middle, ring, thumb.
            self.explicit_pose = np.asarray(self.explicit_pose, dtype=np.float64)
            if self.explicit_pose.shape != (16,) or not np.isfinite(self.explicit_pose).all():
                raise ValueError("deployment.initial_pose must contain 16 finite joint angles (radians)")
            return

        object_type = options.get("object_type") or env.get("grasp_cache_object_type", env["object"]["type"])
        name = options.get("grasp_cache_name") or env["grasp_cache_name"]
        scale = options.get("object_scale")
        if scale is None:
            scale = env["baseObjScale"]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("deployment.object_scale must be finite and positive")
        root = Path(options.get("grasp_cache_root", "cache")).expanduser()
        if not root.is_absolute():
            root = REPO_ROOT / root
        self.path = root / object_type / f"{name}_grasp_50k_s{str(scale).replace('.', '')}.npy"
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Missing deployment grasp cache: {self.path}. Check task/object/scale and "
                "deployment.grasp_cache_name, or set deployment.initial_pose explicitly."
            )
        self.poses = np.load(self.path, allow_pickle=False)
        if (self.poses.ndim != 2 or self.poses.shape[1] != 23 or len(self.poses) == 0
                or not np.isfinite(self.poses).all()):
            raise ValueError(f"Expected a nonempty finite (N, 23) grasp cache: {self.path}")

    def sample(self, from_allegro):
        if self.explicit_pose is not None:
            print("Using deployment.initial_pose (index, middle, ring, thumb).")
            return from_allegro(self.explicit_pose.copy())
        index = int(self.rng.integers(len(self.poses)))
        print(f"Sampled grasp {index} from {self.path}")
        return self.poses[index, :16][HORA_SIM_PERM].astype(np.float64, copy=True)
