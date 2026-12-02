#!/usr/bin/env python3
"""Check shared DIGIT materials, per-env friction, contacts, and optional tactile RGB/depth.

Run with IsaacLab Python, --headless --device cuda:0 --enable_cameras.
Use CUDA_VISIBLE_DEVICES to select the physical GPU (Fabric requires logical 0).
Without --enable_cameras this checks physics/materials at a larger --num_envs.
Uses the production hand spawner, prestartup friction events, contact sensors and
dataset camera rig. A small kinematic sphere replaces the training object so
only one chosen environment/fingertip is touched at a time. No policy or grasp
cache is needed, and no training output is modified.
"""

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=3)
    parser.add_argument("--no-friction-randomization", action="store_true")
    parser.add_argument("--damping-only", action="store_true", help="Compare a randomized pad with an unchanged pad in a vertical drop test.")
    parser.add_argument("--output", type=Path, default=Path("outputs/shared_digit_material_check"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 3:
        parser.error("Use at least 3 environments (two swapped contacts and an untouched control).")
    launcher = AppLauncher(args)
    try:
        if args.damping_only:
            check_damping(args)
        else:
            run(args)
    except BaseException:
        import traceback
        import omni.kit.app
        traceback.print_exc()
        # Kit's fast shutdown exits before Python propagates an exception.
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close(skip_cleanup=False)


def run(args):
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from pxr import Usd, UsdPhysics, UsdShade
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.utils.math import quat_apply

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "scripts")]
    from hora.tasks.isaaclab.allegro_hand_hora_env import build_hora_env_cfg
    from dataset_collection.sensors import (
        DatasetAllegroHandContactHoraEnv, ELASTOMER_LINKS, FINGER_NAMES, build_digit_render_cfg,
    )

    for name, resolver in {
        "eq": lambda x, y: x.lower() == y.lower(),
        "contains": lambda x, y: x.lower() in y.lower(),
        "if": lambda pred, a, b: a if pred else b,
        "resolve_default": lambda default, arg: default if arg == "" else arg,
    }.items():
        OmegaConf.register_new_resolver(name, resolver, replace=True)
    torch.manual_seed(42)
    np.random.seed(42)
    with hydra.initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        config = hydra.compose(config_name="config", overrides=[
            "task=LeftAllegroHandDigitContactHora", f"task.env.numEnvs={args.num_envs}",
            "task.env.envSpacing=1.0", "task.env.genGrasps=True",
            "task.env.randomization.randomizeMass=False", "task.env.randomization.randomizeCOM=False",
            "task.env.randomization.randomizeScale=False", "task.env.randomization.randomizePDGains=False",
            f"task.env.randomization.randomizeFriction={not args.no_friction_randomization}",
            "task.env.controller.torque_control=False",
        ])
    cfg = build_hora_env_cfg(OmegaConf.to_container(config.task, resolve=True), args.device)
    cfg.seed = 42

    class ProbeEnv(DatasetAllegroHandContactHoraEnv):
        def _build_object_cfg(self):
            self._object_scales = torch.ones(self.cfg.scene.num_envs, device=self.device)
            return RigidObjectCfg(
                prim_path="/World/envs/env_.*/Object",
                spawn=sim_utils.SphereCfg(
                    radius=0.006,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.4, 1.0)),
            )

    render_cfg = build_digit_render_cfg(root / "assets/digit_data") if args.enable_cameras else None
    env = ProbeEnv(cfg, digit_render_cfg=render_cfg, scene_camera_cfgs=None)
    try:
        report = {"num_envs": args.num_envs, "cameras": args.enable_cameras,
                  "friction_randomization": not args.no_friction_randomization}
        materials = [p for p in env.sim.stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
        compliant = [p for p in materials if p.GetName().startswith("HoraDigitCompliant_")]
        assert len(compliant) == 1, [str(p.GetPath()) for p in compliant]
        shared_path = compliant[0].GetPath()
        assert compliant[0].GetAttribute("physxMaterial:compliantContactStiffness").Get() == 100.0
        assert compliant[0].GetAttribute("physxMaterial:compliantContactDamping").Get() == 10.0
        pool = [p for p in materials if p.GetName().startswith("HoraHandFriction_")]
        assert len(pool) == (0 if args.no_friction_randomization else 128), len(pool)
        collider_count = 0
        for i in range(args.num_envs):
            for link in ELASTOMER_LINKS.values():
                body = env.sim.stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot/{link}")
                colliders = [p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                             if p.HasAPI(UsdPhysics.CollisionAPI)]
                assert colliders, body.GetPath()
                for collider in colliders:
                    material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                    if args.no_friction_randomization:
                        assert material.GetPath() == shared_path, (collider.GetPath(), material.GetPath())
                    else:
                        assert str(material.GetPath()).startswith("/World/PhysicsMaterials/HoraHandFriction_")
                    assert material.GetPrim().GetAttribute("physxMaterial:compliantContactStiffness").Get() == 100.0
                    assert material.GetPrim().GetAttribute("physxMaterial:compliantContactDamping").Get() == 10.0
                    collider_count += 1
        assert not any(str(p.GetPath()).startswith("/World/envs/") for p in materials), [
            str(p.GetPath()) for p in materials
        ]
        report.update(physics_material_prims=len(materials), compliant_materials=len(compliant),
                      bound_pad_colliders=collider_count, shared_path=str(shared_path), friction_pool_materials=len(pool))

        # Production randomization must keep distinct values across environments.
        view = env.hand.root_physx_view
        before = view.get_material_properties().clone()
        assert (before[..., 2] == -100.0).sum() == args.num_envs * 4, before[..., 2]
        unique = torch.unique(before[..., :2].reshape(-1, 2), dim=0).shape[0]
        if args.no_friction_randomization:
            assert unique == 1, unique
        else:
            assert not torch.equal(before[0], before[1]), "Startup friction was broadcast across environments"
            assert 1 < unique <= 64, unique
        report["friction_buckets_observed"] = unique
        print("PASS material bindings and friction:", report, flush=True)

        hand_q = env.hand.data.joint_pos.clone()
        hand_zero = torch.zeros_like(hand_q)
        env.hand.set_joint_position_target(hand_q)
        if args.enable_cameras:
            env.capture_initial_tactile_render()

        def step(count=8):
            for _ in range(count):
                env.hand.write_joint_state_to_sim(hand_q, hand_zero)
                env.scene.write_data_to_sim()
                env.sim.step(render=args.enable_cameras)
                env.scene.update(env.physics_dt)

        far = env.object.data.default_root_state[:, :7].clone()
        far[:, :3] += env.scene.env_origins

        def position_probe(finger, touched):
            pose = far.clone()
            if touched is not None:
                body_id = env.hand.find_bodies(ELASTOMER_LINKS[finger])[0][0]
                # The camera sees the gel's inner face (~0.016 m), so the probe
                # must cross that face to create an observable depth change.
                local = torch.tensor([[0.016 if finger == "thumb" else 0.019, 0.0, 0.017]], device=env.device)
                q = env.hand.data.body_quat_w[touched:touched + 1, body_id]
                pose[touched, :3] = env.hand.data.body_pos_w[touched, body_id] + quat_apply(q, local)[0]
            env.object.write_root_pose_to_sim(pose)
            env.object.write_root_velocity_to_sim(torch.zeros(args.num_envs, 6, device=env.device))

        args.output.mkdir(parents=True, exist_ok=True)
        report["contacts"] = []
        for finger_id, finger in enumerate(FINGER_NAMES):
            position_probe(finger, None)
            step()
            if args.enable_cameras:
                data = env.tactile_sensors[finger].data
                baseline_depth = data.tactile_depth_image.clone()
                baseline_rgb = data.tactile_rgb_image.clone()
            for touched in (0, 1):
                position_probe(finger, touched)
                step()
                forces = env._fingertip_object_forces()[:, finger_id].norm(dim=-1)
                control = [i for i in range(args.num_envs) if i != touched]
                assert forces[touched] > 1e-5, (finger, touched, forces)
                assert forces[control].max() < 1e-5, (finger, touched, forces)
                result = {"finger": finger, "touched_env": touched, "forces_N": forces.cpu().tolist()}
                if args.enable_cameras:
                    data = env.tactile_sensors[finger].data
                    depth, rgb = data.tactile_depth_image.clone(), data.tactile_rgb_image.clone()
                    assert torch.isfinite(depth).all()
                    delta = (depth - baseline_depth).abs().flatten(1).max(dim=1).values
                    rgb_delta = (rgb.float() - baseline_rgb.float()).abs().flatten(1).max(dim=1).values
                    result.update(depth_change_m=delta.cpu().tolist(), rgb_change=rgb_delta.cpu().tolist())
                    assert delta[touched] > 5e-5, result
                    assert delta[control].max() < 2e-5, result
                    assert rgb_delta[touched] > 1, result
                    assert rgb_delta[control].max() < 1, result
                    import cv2
                    for i in range(min(args.num_envs, 3)):
                        img = rgb[i].clamp(0, 255).byte().cpu().numpy()
                        cv2.imwrite(str(args.output / f"{finger}_touch{touched}_env{i}.png"), img[..., ::-1])
                report["contacts"].append(result)
                print("PASS contact swap:", result, flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"PASS: report saved to {args.output / 'report.json'}", flush=True)
    finally:
        env.close()


def check_damping(args):
    """Friction changes must not change the vertical compliant-contact response."""
    import torch
    from types import SimpleNamespace
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hora.tasks.isaaclab.sim_cfg import randomize_hand_friction_usd

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=0.002))
    scene = InteractiveScene(InteractiveSceneCfg(num_envs=2, env_spacing=1.0, replicate_physics=False))
    try:
        pad = RigidObject(RigidObjectCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=sim_utils.CuboidCfg(
                size=(0.2, 0.2, 0.02), collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                physics_material_path="/World/SharedPadMaterial",
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    compliant_contact_stiffness=100.0, compliant_contact_damping=10.0),
            ), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.5)),
        ))
        ball = RigidObject(RigidObjectCfg(
            prim_path="/World/envs/env_.*/Ball",
            spawn=sim_utils.SphereCfg(
                radius=0.02, collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            ), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.56)),
        ))
        scene.rigid_objects.update(pad=pad, ball=ball)
        scene.clone_environments(copy_from_source=False)
        env = SimpleNamespace(sim=sim, scene=scene, cfg=SimpleNamespace(scene=scene.cfg))
        randomize_hand_friction_usd(env, torch.tensor([0]), (0.3, 0.8), 64)
        sim.reset()
        assert (pad.root_physx_view.get_material_properties()[..., 2] == -100.0).all()
        traces = []
        for _ in range(350):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(0.002)
            traces.append(ball.data.root_pos_w[:, 2].clone())
        traces = torch.stack(traces)
        difference = (traces[:, 0] - traces[:, 1]).abs().max().item()
        report = {"max_height_difference_m": difference,
                  "min_heights_m": traces.min(dim=0).values.tolist(),
                  "final_heights_m": traces[-1].tolist()}
        # Verify contact occurred and that both pads produce the same response.
        assert traces.min() < 0.53, report
        assert difference < 1e-5, report
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "damping_check.json").write_text(json.dumps(report, indent=2) + "\n")
        print("PASS damping comparison:", report, flush=True)
    finally:
        # Unsubscribe the standalone STOP handler before stopping; otherwise
        # IsaacLab keeps rendering while waiting for the timeline to resume.
        import omni.physx
        omni.physx.get_physx_simulation_interface().detach_stage()
        sim.clear_all_callbacks()
        sim.clear_instance()
        sim.stop()
        sim.clear()


if __name__ == "__main__":
    main()
