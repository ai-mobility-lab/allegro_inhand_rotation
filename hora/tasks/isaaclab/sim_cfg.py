# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Modified by Wonik Robotics (2025)
# Builds IsaacLab configclasses from the repo's `sim` config dict. Per-asset
# blocks use IsaacLab property names and require the current config schema.
# See docs/isaaclab_config_compatibility.md. Helpers take the `sim` sub-dict.
# --------------------------------------------------------

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import sample_uniform


def randomize_hand_friction_usd(
    env, env_ids, friction_range: tuple[float, float], num_buckets: int
):
    """Assign a bounded material pool before physics starts, preserving gel damping.

    The tensor material setter exposes only friction/restitution and loses
    compliant damping when it creates replacement materials. Bind USD materials
    instead. Each hand body independently selects one friction pair; compliant
    and rigid bodies use separate variants of the same 64 pairs. Strong body
    bindings also reach instanceable collision geometry without duplicating it.
    """
    from pxr import Usd, UsdPhysics, UsdShade

    if env.cfg.scene.replicate_physics:
        raise ValueError("Per-environment USD hand friction requires replicate_physics=False")
    stage = env.sim.stage
    source_path = f"{env.scene.env_prim_paths[0]}/Robot"
    source = stage.GetPrimAtPath(source_path)
    bodies = []
    for body in Usd.PrimRange(source):
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        colliders = [p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                     if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            continue
        settings = set()
        for collider in colliders:
            material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
            stiff = damp = 0.0
            if material:
                stiff = material.GetPrim().GetAttribute("physxMaterial:compliantContactStiffness").Get() or 0.0
                damp = material.GetPrim().GetAttribute("physxMaterial:compliantContactDamping").Get() or 0.0
            settings.add((stiff, damp))
        if len(settings) != 1:
            raise ValueError(f"Mixed compliance within hand body: {body.GetPath()}")
        bodies.append((str(body.GetPath())[len(source_path):], settings.pop()))

    buckets = sample_uniform(*friction_range, (num_buckets, 2), device="cpu").tolist()
    pools = {}
    for family, (stiff, damp) in enumerate(sorted({settings for _, settings in bodies})):
        pool = []
        for bucket, (static, dynamic) in enumerate(buckets):
            path = f"/World/PhysicsMaterials/HoraHandFriction_{family}_{bucket}"
            cfg = sim_utils.RigidBodyMaterialCfg(
                static_friction=static, dynamic_friction=dynamic,
                compliant_contact_stiffness=stiff, compliant_contact_damping=damp,
            )
            cfg.func(path, cfg)
            pool.append(UsdShade.Material(stage.GetPrimAtPath(path)))
        pools[(stiff, damp)] = pool

    ids = range(env.scene.num_envs) if env_ids is None else env_ids.tolist()
    choices = torch.randint(num_buckets, (len(ids), len(bodies))).tolist()
    for row, env_id in enumerate(ids):
        for column, (suffix, settings) in enumerate(bodies):
            body = stage.GetPrimAtPath(f"{env.scene.env_prim_paths[env_id]}/Robot{suffix}")
            UsdShade.MaterialBindingAPI.Apply(body).Bind(
                pools[settings][choices[row][column]],
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                materialPurpose="physics",
            )


def randomize_rigid_object_com(env, env_ids: torch.Tensor | None, com_range: dict, asset_cfg: SceneEntityCfg):
    """`isaaclab.envs.mdp.randomize_rigid_body_com`, but for a `RigidObject`.

    That mdp term indexes `coms[env_ids[:, None], body_ids, :3]`, assuming the
    `(count, max_links, 7)` shape `Articulation.root_physx_view.get_coms()` returns.
    `RigidObject.root_physx_view.get_coms()` instead returns `(count, 7)` -- there's no
    per-body dimension for a single-rigid-body asset -- so that indexing raises
    "too many indices for tensor of dimension 2". Same sampling logic, 2D indexing.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z")]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu")

    coms = asset.root_physx_view.get_coms().clone()
    coms[env_ids, :3] += rand_samples
    asset.root_physx_view.set_coms(coms, env_ids)


def to_plain_container(obj):
    """Recursively strip any OmegaConf `DictConfig`/`ListConfig` out of `obj`.

    `hora/utils/reformat.py`'s `omegaconf_to_dict` only converts nested `DictConfig`
    values, so list-valued YAML fields (`randomizeScaleList`, `sampleProb`, `gravity`,
    ...) survive as `ListConfig` objects even after that pass. That was harmless under
    IsaacGym -- nothing ever deep-walked the config -- but IsaacLab's `configclass`
    machinery does exactly that (`DirectRLEnvCfg.validate()`), and a `ListConfig` isn't
    a plain `list`, so it recurses into OmegaConf's internal (self-referential via
    parent pointers) node structure instead of the list's elements -- a `RecursionError`.
    Every config dict that ends up stored on an IsaacLab configclass field (`hora_cfg`,
    `hora_sim_dict`) must be sanitized through this first.
    """
    if isinstance(obj, (DictConfig, ListConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, dict):
        return {k: to_plain_container(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_container(v) for v in obj]
    return obj


def build_simulation_cfg(sim_dict: dict, sim_device: str) -> sim_utils.SimulationCfg:
    """Build the top-level `SimulationCfg` from `config["sim"]`.

    Only scene-wide settings live in `physx`; asset properties are built below.
    `sim_device` selects CPU/GPU physics. All mapped fields must be present in
    the current schema; older saved configs must be migrated before loading.
    """
    physx_cfg = sim_dict["physx"]
    return sim_utils.SimulationCfg(
        device=sim_device,
        dt=sim_dict["dt"],
        gravity=tuple(sim_dict["gravity"]),
        physx=sim_utils.PhysxCfg(
            solver_type=physx_cfg["solver_type"],
            bounce_threshold_velocity=physx_cfg["bounce_threshold_velocity"],
            gpu_max_rigid_contact_count=physx_cfg["gpu_max_rigid_contact_count"],
            gpu_max_rigid_patch_count=physx_cfg["gpu_max_rigid_patch_count"],
        ),
    )


def build_articulation_root_props(sim_dict: dict) -> sim_utils.ArticulationRootPropertiesCfg:
    """Build hand articulation properties from the current schema."""
    props = sim_dict["articulation_props"]
    return sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=props["enabled_self_collisions"],
        solver_position_iteration_count=props["solver_position_iteration_count"],
        solver_velocity_iteration_count=props["solver_velocity_iteration_count"],
    )


def build_collision_props(sim_dict: dict) -> sim_utils.CollisionPropertiesCfg:
    props = sim_dict["collision_props"]
    return sim_utils.CollisionPropertiesCfg(
        contact_offset=props["contact_offset"],
        rest_offset=props["rest_offset"],
    )


def build_rigid_body_props(sim_dict: dict, disable_gravity: bool) -> sim_utils.RigidBodyPropertiesCfg:
    props = sim_dict["rigid_props"]
    return sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=disable_gravity,
        max_depenetration_velocity=props["max_depenetration_velocity"],
    )
