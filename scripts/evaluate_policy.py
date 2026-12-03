#!/usr/bin/env python3
"""Evaluate a stage-1/2 DIGIT policy, including early failures and terminal frames.

Run with IsaacLab's Python and --enable_cameras. Extra Hydra overrides go after --.
See docs/evaluation.md for metric definitions, examples, and output files.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys
import traceback


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hora.utils.rotation import validate_rotation_direction
from hora.utils.hand_asset import normalize_digit_hand_config, validate_digit_hand_config


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=None,
                        help="Optional check against the task in the saved training config",
                        choices=("LeftAllegroHandDigitHora", "LeftAllegroHandDigitContactHora"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training_config", type=Path,
                        help="Training YAML; otherwise discover config.yaml/config_*.yaml beside the checkpoint or in its run directory")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--num_envs", type=int, default=1,
                        help="Parallel environments, each with four DIGIT cameras (default: 1)")
    parser.add_argument("--episode_steps", type=int, default=600,
                        help="Maximum control steps per episode, including the terminal step")
    parser.add_argument("--output_dir", type=Path, help="New or empty output directory")
    parser.add_argument("--min_active_percent", type=float, default=1.0,
                        help="Inclusive minimum active percentage of each entire mask image")
    parser.add_argument("--tactile_mask_eps", type=float, default=3e-4,
                        help="Gel deformation threshold in meters, matching dataset collection")
    parser.add_argument("--tactile_width", type=int, default=320,
                        help="Pre-portrait width, matching dataset collection")
    parser.add_argument("--tactile_height", type=int, default=240)
    parser.add_argument("--digit_calib_dir", type=Path, default=REPO_ROOT / "assets/digit_data")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def find_training_config(checkpoint: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Training config does not exist: {path}")
        return path
    for directory in (checkpoint.parent, checkpoint.parent.parent):
        candidates = sorted({path for pattern in ("config.yaml", "config_*.yaml")
                             for path in directory.glob(pattern) if path.is_file()})
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            names = ", ".join(str(path) for path in candidates)
            raise ValueError(f"Multiple training configs found: {names}. "
                             "Select the checkpoint's training config with --training_config.")
    raise ValueError(f"No training config found beside {checkpoint} or in {checkpoint.parent.parent}. "
                     "Provide --training_config; current repository configs are not used as a fallback.")


def load_evaluation_config(args, extra_overrides):
    """Load trained settings, apply collection-style randomization defaults, then CLI settings."""
    import hydra
    from omegaconf import OmegaConf

    resolvers = {
        "eq": lambda x, y: x.lower() == y.lower(),
        "contains": lambda x, y: x.lower() in y.lower(),
        "if": lambda pred, a, b: a if pred else b,
        "resolve_default": lambda default, arg: default if arg == "" else arg,
    }
    for name, resolver in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)
    saved = OmegaConf.load(args.training_config)
    if "defaults" in saved or not all(key in saved for key in ("task", "train")):
        raise ValueError("--training_config must be a complete training snapshot containing task and train")
    if args.task is not None and args.task != saved.task.name:
        raise ValueError(f"--task {args.task} differs from training task {saved.task.name}")
    if saved.task.name not in ("LeftAllegroHandDigitHora", "LeftAllegroHandDigitContactHora"):
        raise ValueError("Evaluation requires a saved DIGIT task configuration")
    # train_s1.sh/train_s2.sh inject random force disturbances. Use the task's
    # YAML defaults for those two fields.
    # Apply these before user overrides so evaluation can explicitly enable forces.
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
        task_defaults = hydra.compose(config_name="config", overrides=[f"task={saved.task.name}"])
    force_defaults = [f"++task.env.{key}={task_defaults.task.env[key]}"
                      for key in ("forceScale", "randomForceProbScalar")]
    # Match the dataset collector's fixed mass/COM/friction/controller settings.
    # Use the same fixed object scale as collection; explicit overrides win.
    randomization_defaults = [f"++task.env.randomization.{key}=False" for key in (
        "randomizeMass", "randomizeCOM", "randomizeFriction", "randomizePDGains", "randomizeScale",
    )]
    randomization_defaults.append("++task.env.baseObjScale=0.8")
    with hydra.initialize_config_dir(config_dir=str(args.training_config.parent), version_base=None):
        cfg = hydra.compose(config_name=args.training_config.name,
                            overrides=force_defaults + randomization_defaults + extra_overrides)
    if not OmegaConf.is_dict(cfg.task) or cfg.task.name not in (
        "LeftAllegroHandDigitHora", "LeftAllegroHandDigitContactHora"
    ):
        raise ValueError("Evaluation requires a saved DIGIT task configuration")
    # Use the training snapshot, never the current task YAML's direction.
    # Older snapshots used hardcoded -Z. Persist that fallback in the effective config.
    direction = validate_rotation_direction(cfg.task.env.reward.get("rotationDirection", -1))
    OmegaConf.update(cfg, "task.env.reward.rotationDirection", direction, force_add=True)
    normalize_digit_hand_config(cfg.task.env)
    validate_digit_hand_config(cfg.task.env)
    runtime_settings = {
        "headless": args.headless, "sim_device": args.device, "rl_device": args.device,
        "seed": args.seed, "test": True, "wandb.enabled": False, "task.on_evaluation": True,
        "train.algo": "PPO" if args.stage == 1 else "ProprioAdapt",
        "train.ppo.proprio_adapt": args.stage == 2,
        "task.env.numEnvs": args.num_envs,
        # The base task terminates at max_episode_length - 1.
        "task.env.episodeLength": args.episode_steps + 1,
        "checkpoint": str(args.checkpoint),
    }
    for key, value in runtime_settings.items():
        OmegaConf.update(cfg, key, value)
    return cfg


def evaluation_env_class(base_class):
    """Observe physics results before DirectRLEnv resets any terminal state."""
    class EvaluationEnv(base_class):
        def _setup_scene(self):
            super()._setup_scene()
            # HORA disables physics replication for varying object geometries,
            # so IsaacLab cannot automatically isolate collisions between envs.
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        def _get_dones(self):
            terminated, truncated = super()._get_dones()
            callback = getattr(self, "evaluation_callback", None)
            if callback is not None:
                callback(self, terminated, truncated)
            return terminated, truncated

    return EvaluationEnv


def run_evaluation(args, extra_overrides, simulation_app):
    # Isaac-dependent imports must follow AppLauncher construction.
    import torch
    from omegaconf import OmegaConf

    from hora.algo.models.models import ActorCritic
    from hora.algo.models.running_mean_std import RunningMeanStd
    from hora.tasks.isaaclab.allegro_hand_hora_env import build_hora_env_cfg
    from hora.tasks.isaaclab.wrapper import HoraDirectEnvWrapper
    from hora.utils.misc import set_seed
    from hora.utils.reformat import omegaconf_to_dict
    from dataset_collection.sensors import build_digit_render_cfg, dataset_env_class
    from evaluation_metrics import ParallelEpisodeMetrics, contact_mask, save_report

    cfg = load_evaluation_config(args, extra_overrides)
    rotation_direction = cfg.task.env.reward.rotationDirection
    rotation_axis = "+Z" if rotation_direction == 1 else "-Z"
    seed = set_seed(args.seed)
    task_cfg = omegaconf_to_dict(cfg.task)
    task_cfg["rl_device"] = str(cfg.rl_device)
    env_cfg = build_hora_env_cfg(task_cfg, cfg.sim_device, headless=cfg.headless)
    env_cfg.sim.render_interval = 1
    env_cfg.seed = seed
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.training_config, output_dir / "config.yaml")
    (output_dir / "evaluation_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"[eval] Training config: {args.training_config}", flush=True)
    print(f"[eval] Hand: {cfg.task.env.asset.handAsset}; grasp cache: {cfg.task.env.grasp_cache_name}", flush=True)
    print(f"[eval] Rotation target: world {rotation_axis} (rotationDirection={rotation_direction})", flush=True)
    metadata = {
        "checkpoint": str(args.checkpoint), "stage": args.stage, "task": cfg.task.name,
        "training_config": str(args.training_config), "overrides": list(extra_overrides),
        "force_defaults_source": str(REPO_ROOT / "configs"),
        "seed": seed, "requested_episodes": args.num_episodes,
        "num_envs": args.num_envs,
        "max_episode_steps": args.episode_steps,
        "min_active_percent": args.min_active_percent, "tactile_mask_eps_m": args.tactile_mask_eps,
        "mask_width": args.tactile_height, "mask_height": args.tactile_width,
        "digit_calib_dir": str(args.digit_calib_dir.resolve()),
        "rotation_direction": rotation_direction,
        "hand_asset": cfg.task.env.asset.handAsset,
        "grasp_cache_name": cfg.task.env.grasp_cache_name,
        "rotation_axis_world": [0, 0, rotation_direction],
        "rotation_definition": f"sum of shortest world-frame rotation increments projected onto {rotation_axis} / (2*pi); signed fractional net turns",
        "contact_ratio_definition": "qualifying finger images / all finger images, including terminal step; summary mean weights episodes equally",
        "contact_ratio_length_weighted_mean_definition": "mean(contact_mask_ratio * episode_length_steps / max_episode_steps), across completed episodes; max_episode_steps is the commanded --episode_steps limit",
        "sampling": "one mask per finger per control step, before auto-reset; no initial reset frame",
    }
    episodes = []
    status = "running"
    raw_env = None
    save_report(output_dir, episodes, metadata, status)
    try:
        raw_env = evaluation_env_class(dataset_env_class(cfg.task.name))(
            env_cfg, render_mode=None if cfg.headless else "human",
            digit_render_cfg=build_digit_render_cfg(args.digit_calib_dir),
        )
        if raw_env.max_episode_length - 1 != args.episode_steps:
            raise RuntimeError("Environment timeout differs from requested episode_steps")
        env = HoraDirectEnvWrapper(raw_env, task_cfg)
        device = cfg.rl_device
        net_config = {
            "actor_units": cfg.train.network.mlp.units,
            "priv_mlp_units": cfg.train.network.priv_mlp.units,
            "actions_num": env.action_space.shape[0], "input_shape": env.observation_space.shape,
            "priv_info": cfg.train.ppo.priv_info, "proprio_adapt": cfg.train.ppo.proprio_adapt,
            "priv_info_dim": cfg.train.ppo.priv_info_dim,
        }
        model = ActorCritic(net_config).to(device)
        obs_normalizer = RunningMeanStd(env.observation_space.shape).to(device)
        checkpoint = torch.load(str(args.checkpoint), map_location=device)
        model.load_state_dict(checkpoint["model"])
        obs_normalizer.load_state_dict(checkpoint["running_mean_std"])
        model.eval()
        obs_normalizer.eval()
        history_normalizer = None
        if args.stage == 2:
            history_normalizer = RunningMeanStd((env.prop_hist_len, 32)).to(device)
            history_normalizer.load_state_dict(checkpoint["sa_mean_std"])
            history_normalizer.eval()
        del checkpoint

        raw_env.capture_initial_tactile_render()
        metadata["control_dt_seconds"] = raw_env.step_dt
        metadata["fingers"] = list(raw_env.tactile_sensors)
        tracker = ParallelEpisodeMetrics(args.num_envs, args.num_episodes,
                                         raw_env.step_dt, args.min_active_percent,
                                         rotation_direction=rotation_direction)
        episodes = tracker.episodes
        metadata["episodes_per_env"] = tracker.quotas
        # The baseline never changes; copy it once rather than every control step.
        nominal_depths = {finger: depth[..., 0].detach().cpu().numpy().copy()
                          for finger, depth in raw_env.nominal_tactile_depth.items()}

        def observe_step(source, terminated, truncated):
            # Transfer each batched sensor once, then count masks per active env.
            depths = {finger: sensor.data.tactile_depth_image[..., 0].detach().cpu().numpy()
                      for finger, sensor in source.tactile_sensors.items()}
            previous = source.object_rot_prev.detach().cpu().numpy()
            current = source.object_rot.detach().cpu().numpy()
            fell = terminated.detach().cpu().numpy()
            timed_out = truncated.detach().cpu().numpy()
            for env_id in tracker.active_env_ids:
                masks = [contact_mask(depth[env_id], nominal_depths[finger][env_id],
                                      args.tactile_mask_eps, (args.tactile_height, args.tactile_width))
                         for finger, depth in depths.items()]
                tracker.add_step(env_id, previous[env_id], current[env_id], masks,
                                 bool(fell[env_id]), bool(timed_out[env_id]))

        obs = env.reset()
        raw_env.evaluation_callback = observe_step
        with torch.inference_mode():
            while len(episodes) < args.num_episodes and simulation_app.is_running():
                inputs = {"obs": obs_normalizer(obs["obs"])}
                if history_normalizer is None:
                    inputs["priv_info"] = obs["priv_info"]
                else:
                    inputs["proprio_hist"] = history_normalizer(obs["proprio_hist"].detach())
                previous_count = len(episodes)
                obs, _, _, _ = env.step(model.act_inference(inputs).clamp(-1, 1))
                if len(episodes) > previous_count:
                    save_report(output_dir, episodes, metadata, "running")
                    for row in episodes[previous_count:]:
                        print(f"[eval] {row['episode'] + 1}/{args.num_episodes} env={row['env_id']}: "
                              f"steps={row['episode_length_steps']} rotations={row['rotations']:.4f} "
                              f"contact_ratio={row['contact_mask_ratio']:.4f} "
                              f"terminated={row['terminated']} truncated={row['truncated']}", flush=True)
        status = "complete" if len(episodes) == args.num_episodes else "interrupted"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except BaseException as exc:
        status = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        # Isaac Sim shutdown can exit before Python prints an uncaught exception.
        traceback.print_exc()
        raise
    finally:
        report = save_report(output_dir, episodes, metadata, status)
        if raw_env is not None:
            raw_env.close()
    for name, values in report["metrics"].items():
        print(f"[eval] {name}: {values}")
    print(f"[eval] {status}: {len(episodes)} episodes saved to {output_dir}")
    if status != "complete":
        raise SystemExit(1)


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = build_arg_parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv[:split])
    for name in ("num_envs", "num_episodes", "episode_steps", "tactile_width", "tactile_height"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if not 0 <= args.min_active_percent <= 100:
        parser.error("--min_active_percent must be between 0 and 100")
    if not math.isfinite(args.tactile_mask_eps) or args.tactile_mask_eps < 0:
        parser.error("--tactile_mask_eps must be finite and nonnegative")
    if not args.enable_cameras:
        parser.error("DIGIT evaluation requires --enable_cameras (also with --headless)")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.digit_calib_dir = args.digit_calib_dir.expanduser().resolve()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    try:
        args.training_config = find_training_config(args.checkpoint, args.training_config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent.parent / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error(f"Output directory must be new or empty: {args.output_dir}")
    app = AppLauncher(args).app
    try:
        run_evaluation(args, argv[split + 1:], app)
    finally:
        app.close()


if __name__ == "__main__":
    main()
