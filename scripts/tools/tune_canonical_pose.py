"""Tune AllegroHandGraspEnv.CANONICAL_POSE with Isaac Sim joint sliders.

From the repository root (with the IsaacLab environment activated)::

    bash scripts/tune_canonical_pose.sh
    bash scripts/tune_canonical_pose.sh --object_name ycb_014_lemon --scale 0.8
    bash scripts/tune_canonical_pose.sh --task LeftAllegroHandGrasp --dynamic_object

Hydra overrides can follow a bare ``--``. The tool always uses one environment,
disables domain randomization, and skips grasp-cache loading and generation.
Print / Save exports a paste-ready CANONICAL_POSE list in articulation order;
copy that assignment into hora/tasks/isaaclab/allegro_hand_grasp_env.py to apply it.
The source file is not changed by the tool. Angles are in radians.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
FINGER_JOINTS = {
    "Index": [f"joint_{i}_0" for i in range(4)],
    "Middle": [f"joint_{i}_0" for i in range(4, 8)],
    "Ring": [f"joint_{i}_0" for i in range(8, 12)],
    "Thumb": [f"joint_{i}_0" for i in range(12, 16)],
}


def format_pose(joint_names, values):
    """Preserve the runtime joint ordering used by the grasp environment."""
    if len(joint_names) != len(values):
        raise ValueError("Joint names and pose must have the same length.")
    lines = ["CANONICAL_POSE = ["]
    lines.extend(f"    {value:.6f},  # {name}" for name, value in zip(joint_names, values))
    lines.append("]")
    return "\n".join(lines) + "\n"


def main():
    from isaaclab.app import AppLauncher

    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    overrides = argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="LeftAllegroHandDigitGrasp", help="Task YAML selecting the hand asset.")
    parser.add_argument("--object_name", help="Object type, e.g. ycb_014_lemon or cuboid_default.")
    parser.add_argument("--scale", type=float, help="Object scale; otherwise uses task.env.baseObjScale.")
    parser.add_argument("--dynamic_object", action="store_true", help="Allow object physics while posing the hand.")
    parser.add_argument("--save_dir", type=Path, default=REPO_ROOT / "outputs/tune_canonical_pose")
    parser.add_argument("--max_steps", type=int, default=0, help="Exit after this many simulation steps (0: unlimited).")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv[:split])
    if args.headless:
        parser.error("This interactive tool requires a GUI; omit --headless.")
    if args.scale is not None and args.scale <= 0:
        parser.error("--scale must be positive.")
    if args.max_steps < 0:
        parser.error("--max_steps must be nonnegative.")

    simulation_app = AppLauncher(args).app
    env = None
    try:
        import hydra
        import omni.ui as ui
        import torch
        from omegaconf import OmegaConf
        from isaacsim.gui.components.ui_utils import btn_builder, combo_floatfield_slider_builder

        sys.path.insert(0, str(REPO_ROOT))
        from hora.tasks.isaaclab.allegro_hand_grasp_env import AllegroHandGraspEnv, CANONICAL_POSE
        from hora.tasks.isaaclab.allegro_hand_hora_env import build_hora_env_cfg

        for name, resolver in {
            "eq": lambda x, y: x.lower() == y.lower(),
            "contains": lambda x, y: x.lower() in y.lower(),
            "if": lambda pred, a, b: a if pred else b,
            "resolve_default": lambda default, arg: default if arg == "" else arg,
        }.items():
            if not OmegaConf.has_resolver(name):
                OmegaConf.register_new_resolver(name, resolver)

        with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
            cfg = hydra.compose(config_name="config", overrides=[f"task={args.task}", *overrides])
        task_config = OmegaConf.to_container(cfg.task, resolve=True)
        settings = task_config["env"]
        settings["numEnvs"] = 1
        settings["genGrasps"] = True  # avoids requiring an existing grasp cache
        for key in ("randomizeMass", "randomizeCOM", "randomizeFriction", "randomizeScale", "randomizePDGains"):
            settings["randomization"][key] = False
        if args.object_name is not None:
            settings["object"]["type"] = args.object_name
            settings["object"]["sampleProb"] = [1.0]
        if args.scale is not None:
            settings["baseObjScale"] = args.scale

        env_cfg = build_hora_env_cfg(task_config, args.device, cfg.graphics_device_id, headless=False)
        env = AllegroHandGraspEnv(env_cfg, render_mode="human")
        # DirectRLEnv construction initializes the simulation. Do not call env.reset()
        # or env.step(): those sample noisy poses and run the grasp-cache machinery.
        robot = env.hand
        joint_names = list(robot.joint_names)
        expected_names = {name for names in FINGER_JOINTS.values() for name in names}
        if len(joint_names) != len(CANONICAL_POSE) or set(joint_names) != expected_names:
            raise ValueError(f"Expected the 16 Allegro joints, got {joint_names}")
        limits = robot.root_physx_view.get_dof_limits()[0].cpu().tolist()
        defaults = dict(zip(joint_names, CANONICAL_POSE))
        models = {}
        object_state = env.object.data.default_root_state.clone()
        object_state[:, :3] += env.scene.env_origins
        zero_velocity = torch.zeros((1, 6), device=env.device)
        env.sim.set_camera_view(eye=(0.35, -0.35, 0.9), target=(0.0, 0.0, 0.6))

        def reset_object():
            env.object.write_root_pose_to_sim(object_state[:, :7])
            env.object.write_root_velocity_to_sim(zero_velocity)

        def reset_pose():
            for name, model in models.items():
                index = joint_names.index(name)
                lo, hi = limits[index]
                model.set_value(max(lo, min(hi, defaults[name])))

        def read_pose():
            # Float fields allow typing beyond slider limits; clamp before export too.
            values = []
            for name, (lo, hi) in zip(joint_names, limits):
                raw_value = models[name].get_value_as_float()
                value = max(lo, min(hi, raw_value))
                if value != raw_value:
                    models[name].set_value(value)
                values.append(value)
            return values

        def save_pose():
            snippet = format_pose(joint_names, read_pose())
            print(snippet, flush=True)
            try:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                path = args.save_dir / f"canonical_pose_{datetime.now():%Y%m%d_%H%M%S_%f}.py"
                metadata = (
                    f"# task: {cfg.task.name}\n"
                    f"# hand: {settings['asset']['handAsset']}\n"
                    f"# object: {settings['object']['type']}, scale: {settings['baseObjScale']}\n"
                    "# Angles in radians, in runtime articulation joint order.\n"
                )
                path.write_text(metadata + snippet)
                status.text = f"Saved: {path.resolve()}"
                print(f"[INFO] {status.text}", flush=True)
            except OSError as error:
                status.text = f"Save failed: {error}. Pose printed to console."
                print(f"[ERROR] {status.text}", flush=True)

        window = ui.Window("Tune CANONICAL_POSE", width=520, height=800, dockPreference=ui.DockPreference.MAIN)
        window.deferred_dock_in("Property", ui.DockPolicy.DO_NOTHING)
        with window.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=5, height=0):
                    ui.Label(f"{cfg.task.name}\nObject: {settings['object']['type']} | Scale: {settings['baseObjScale']}", height=40)
                    ui.Label("Joint angles in radians. The hand is held at the slider pose.", word_wrap=True, height=35)
                    for finger, names in FINGER_JOINTS.items():
                        with ui.CollapsableFrame(finger, height=0):
                            with ui.VStack(spacing=3, height=0):
                                for name in names:
                                    index = joint_names.index(name)
                                    lo, hi = limits[index]
                                    value = max(lo, min(hi, defaults[name]))
                                    if value != defaults[name]:
                                        print(f"[WARN] {name}: canonical {defaults[name]} clamped to joint limit {value}.")
                                    model, _ = combo_floatfield_slider_builder(
                                        label=name, default_val=value, min=lo, max=hi, step=0.001,
                                    )
                                    models[name] = model
                    with ui.HStack(height=25):
                        ui.Label("Hold object at initial pose")
                        hold_object = ui.SimpleBoolModel(not args.dynamic_object)
                        ui.CheckBox(model=hold_object, width=30)
                    btn_builder(label="", text="Reset to CANONICAL_POSE", on_clicked_fn=reset_pose)
                    btn_builder(label="", text="Reset object", on_clicked_fn=reset_object)
                    btn_builder(label="", text="Print / Save current pose", on_clicked_fn=save_pose)
                    status = ui.Label("Save exports a Python assignment to paste into allegro_hand_grasp_env.py.", word_wrap=True, height=65)
        window.visible = True
        reset_object()
        steps = 0
        print(f"[INFO] Canonical pose tuner ready. Joint order: {joint_names}", flush=True)
        with torch.inference_mode():
            while simulation_app.is_running():
                if env.sim.is_stopped():
                    break
                if not env.sim.is_playing():
                    env.sim.render()
                    continue
                target = torch.tensor([read_pose()], device=env.device)
                robot.write_joint_state_to_sim(target, torch.zeros_like(target))
                robot.set_joint_position_target(target)
                if hold_object.get_value_as_bool():
                    reset_object()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(env.physics_dt)
                # Restore before rendering so contacts do not visibly deflect the pose.
                robot.write_joint_state_to_sim(target, torch.zeros_like(target))
                if hold_object.get_value_as_bool():
                    reset_object()
                env.sim.render()
                steps += 1
                if args.max_steps and steps >= args.max_steps:
                    break
        print(f"[INFO] Tuner closed after {steps} simulation steps.", flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            simulation_app.close()


if __name__ == "__main__":
    main()
