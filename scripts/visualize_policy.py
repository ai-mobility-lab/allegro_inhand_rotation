#!/usr/bin/env python3
"""Visualize a trained HORA policy using its saved configuration and best checkpoint."""

import argparse
import os
from pathlib import Path
import sys
import traceback

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hora.utils.training_config import STAGE_ALGOS, find_training_config, register_resolvers, training_algorithm


def load_visualization_config(run_dir, stage, training_config=None, *, num_envs=None, headless=False, device=None):
    checkpoint = run_dir / f"stage{stage}_nn" / "best.pth"
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")

    register_resolvers()
    source = find_training_config(checkpoint, training_config, stage=stage)
    cfg = OmegaConf.load(source)
    if "defaults" in cfg or not all(OmegaConf.is_dict(cfg.get(key)) for key in ("task", "train")):
        raise ValueError(f"Expected a complete training snapshot containing task and train: {source}")
    algo = training_algorithm(cfg)
    if algo != STAGE_ALGOS[stage]:
        raise ValueError(f"Stage {stage} requires {STAGE_ALGOS[stage]}, found {algo} in {source}")

    # Stage 2 training loads a teacher checkpoint. Playback always loads the selected stage.
    cfg.checkpoint = str(checkpoint)
    cfg.train.load_path = cfg.checkpoint
    cfg.train.algo = algo
    cfg.train.ppo.proprio_adapt = stage == 2
    cfg.test = True
    cfg.headless = headless
    cfg.wandb.enabled = False
    cfg.task.on_evaluation = False
    if device is not None:
        cfg.sim_device = cfg.rl_device = device

    # Preserve the GUI scripts' randomization settings and omit training disturbances.
    env = cfg.task.env
    env.numEnvs = num_envs if num_envs is not None else (2 if stage == 1 else 64)
    env.forceScale = 0.0
    env.randomForceProbScalar = 0.0
    for key in ("randomizeMass", "randomizeCOM", "randomizeFriction", "randomizePDGains"):
        env.randomization[key] = False
    env.randomization.randomizeScale = True
    return cfg, source


def visualize(cfg, app, steps):
    # Import simulator-dependent modules only after AppLauncher has started.
    import torch
    from hora.algo.inference import load_policy
    from hora.tasks import isaaclab_task_map
    from hora.utils.misc import set_seed
    from hora.utils.reformat import omegaconf_to_dict

    set_seed(cfg.seed)
    task = omegaconf_to_dict(cfg.task)
    task["rl_device"] = cfg.rl_device
    env = isaaclab_task_map[cfg.task.name](config=task, sim_device=cfg.sim_device, headless=cfg.headless)
    try:
        policy = load_policy(cfg, env)
        obs = env.reset()
        with torch.inference_mode():
            count = 0
            while app.is_running() and (steps is None or count < steps):
                obs, _, _, _ = env.step(policy(obs))
                count += 1
        print(f"[vis] Completed {count} steps", flush=True)
    finally:
        env.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Run name under outputs/LeftAllegroHandDigitContactHora")
    parser.add_argument("--stage", type=int, required=True, choices=STAGE_ALGOS)
    parser.add_argument("--training_config", "--training-config", type=Path,
                        help="Path to the saved YAML if multiple snapshots match the stage")
    parser.add_argument("--num_envs", type=int, help="Parallel environments (stage 1: 2, stage 2: 64)")
    parser.add_argument("--device", help="Override the saved simulation and policy devices")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, help="Stop after this many steps (default: until the GUI closes)")
    args = parser.parse_args()
    for name in ("num_envs", "steps"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name} must be positive")

    run_dir = REPO_ROOT / "outputs" / "LeftAllegroHandDigitContactHora" / args.cache
    try:
        cfg, source = load_visualization_config(
            run_dir, args.stage, args.training_config, num_envs=args.num_envs,
            headless=args.headless, device=args.device,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"[vis] Stage {args.stage} ({cfg.train.algo})\n[vis] Config: {source}\n[vis] Checkpoint: {cfg.checkpoint}",
          flush=True)

    # Asset and grasp-cache paths in snapshots are relative to the repository.
    os.chdir(REPO_ROOT)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=cfg.headless, device=cfg.sim_device).app
    try:
        visualize(cfg, app, args.steps)
    except KeyboardInterrupt:
        pass
    except Exception:
        # Isaac Sim may exit during shutdown before Python displays the traceback.
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
