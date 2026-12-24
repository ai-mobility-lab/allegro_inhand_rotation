#!/usr/bin/env python3
"""Visualize a trained HORA policy using its saved configuration and best checkpoint."""

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import traceback

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hora.utils.training_config import STAGE_ALGOS, find_training_config, register_resolvers, training_algorithm


RECOVERY_HEIGHT = 0.590  # metres above the environment origin in the lemon continuation test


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


def height_levels(saved_height, mode):
    """Return the active and reference heights for playback, in environment-local metres."""
    if mode == "recovery":
        return RECOVERY_HEIGHT, saved_height
    return saved_height, RECOVERY_HEIGHT


@contextmanager
def height_overlay(env, saved_height, mode):
    """Draw in the viewport only. No USD collision, camera sensor or policy input is added."""
    if mode is None:
        yield
        return

    import omni.kit.app
    import omni.ui as ui
    from omni.kit.viewport.utility import get_active_viewport_window
    from omni.ui import color, scene as sc
    from pxr import UsdGeom

    window = get_active_viewport_window()
    if window is None:
        raise RuntimeError("--height-lines requires an active Isaac Sim viewport")
    viewport = window.viewport_api
    camera = UsdGeom.Camera.Get(env.sim.stage, viewport.camera_path)
    # Look between thumb and index finger. Fit the hand and both labels in the viewport.
    ox, oy, oz = env.scene.env_origins[0].tolist()
    target = (ox, oy - 0.010, oz + 0.586)
    width, height = viewport.resolution
    span = max(0.34, 0.22 * width / max(height, 1))
    distance = span * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    dx, dy = -0.5, math.sqrt(3) / 2
    eye = (target[0] + distance * dx, target[1] + distance * dy, target[2])
    env.sim.set_camera_view(eye, target, str(viewport.camera_path))

    # All three guides pass through the object's XY position at the same camera depth.
    def point(offset, z):
        return [-dy * offset, dx * offset, z]

    translate = sc.Matrix44.get_translation_matrix
    blue = color("#006aa6")
    with window.get_frame("hora.height_lines"):
        view = sc.SceneView()
        with view.scene:
            with sc.Transform() as guides:
                levels = [(saved_height, color("#c34217"))]
                if saved_height != RECOVERY_HEIGHT:
                    levels.append((RECOVERY_HEIGHT, color("#8543ad")))
                for z, tint in levels:
                    for i in range(-10, 10):
                        sc.Line(point(i * .007, z), point((i + .68) * .007, z), color=tint, thickness=2)
                    role = "reset" if z == env.reset_z_threshold else "reference"
                    with sc.Transform(transform=translate(*point(.073, z))):
                        sc.Label(f"{z * 1000:g} mm  {role}", size=16, color=tint, alignment=ui.Alignment.LEFT_CENTER)
            with sc.Transform() as marker:
                sc.Line(point(-.070, 0), [0, 0, 0], color=blue, thickness=2.5)
                sc.Points([[0, 0, 0]], colors=[blue], sizes=[10])
                with sc.Transform(transform=translate(*point(-.073, 0))):
                    label = sc.Label("", size=16, color=blue, alignment=ui.Alignment.RIGHT_CENTER)
        viewport.add_scene_view(view)

    def update(_):
        # Isaac Lab renders inside the physics loop, before the cached scene buffers update.
        x, y, z = env.object.root_physx_view.get_transforms()[0, :3].tolist()
        guides.transform = translate(x, y, oz)
        marker.transform = translate(x, y, z)
        label.text = f"Root  {(z - oz) * 1000:.1f} mm"

    # The default floating PhysX panel otherwise covers the live readout.
    panel = ui.Workspace.get_window("Simulation Settings")
    moved_panel = (panel is not None and panel.visible and not panel.docked
                   and panel.position_y < window.position_y + window.height
                   and panel.position_x < window.position_x + window.width)
    if moved_panel:
        original_y = panel.position_y
        panel.position_y = window.position_y + window.height + 4
    subscription = None
    try:
        update(None)
        stream = omni.kit.app.get_app().get_pre_update_event_stream()
        subscription = stream.create_subscription_to_pop(update)
        yield
    finally:
        if subscription is not None:
            subscription.unsubscribe()
        viewport.remove_scene_view(view)
        view.scene.clear()
        if moved_panel:
            panel.position_y = original_y


def visualize(cfg, app, steps, height_lines=None):
    # Import simulator-dependent modules only after AppLauncher has started.
    import torch
    from hora.algo.inference import load_policy
    from hora.tasks import isaaclab_task_map
    from hora.utils.misc import set_seed
    from hora.utils.reformat import omegaconf_to_dict

    set_seed(cfg.seed)
    task = omegaconf_to_dict(cfg.task)
    task["rl_device"] = cfg.rl_device
    saved_height = task["env"]["reset_height_threshold"]
    if height_lines:
        active, reference = height_levels(saved_height, height_lines)
        task["env"]["reset_height_threshold"] = active
        print(f"[vis] Env 0 · root height · reset {active * 1000:g} mm · reference {reference * 1000:g} mm",
              flush=True)
    env = isaaclab_task_map[cfg.task.name](config=task, sim_device=cfg.sim_device, headless=cfg.headless)
    try:
        policy = load_policy(cfg, env)
        obs = env.reset()
        with height_overlay(env.env, saved_height, height_lines), torch.inference_mode():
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
    parser.add_argument("--height-lines", nargs="?", const="normal", choices=("normal", "recovery"),
                        help="Frame env 0 and show the live root, saved reset and 590 mm heights. "
                             "Use 'recovery' to move the playback reset to 590 mm.")
    parser.add_argument("--steps", type=int, help="Stop after this many steps (default: until the GUI closes)")
    args = parser.parse_args()
    if args.height_lines and args.headless:
        parser.error("--height-lines needs a GUI viewport, remove --headless")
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
        visualize(cfg, app, args.steps, args.height_lines)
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
