# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Modified by Wonik Robotics (2025)
# IsaacLab port of hora/tasks/allegro_hand_hora.py (originally against
# isaacgym.gymapi). Behavior (reward, observations, domain randomization,
# reset logic) is a direct port; only the simulator API underneath changed.
# --------------------------------------------------------

import hashlib
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable
from glob import glob

import numpy as np
import torch
from pxr import Usd

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.converters import UrdfConverter
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
from isaaclab.sim.spawners.materials import RigidBodyMaterialCfg
from isaaclab.sim.spawners.wrappers import MultiAssetSpawnerCfg
from isaaclab.sim.utils import bind_physics_material, clone, make_uninstanceable
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_conjugate, quat_mul, sample_uniform, saturate, scale_transform

# IsaacLab's naming is the inverse of IsaacGym's here: `scale_transform` normalizes a
# value from (lower, upper) into [-1, 1] -- what IsaacGym called `unscale` -- and
# `saturate` is IsaacGym's `tensor_clamp`. Aliased to avoid re-deriving this each read.
unscale = scale_transform
tensor_clamp = saturate

from . import sim_cfg as hora_sim_cfg
from .grasp_cache import load_grasp_cache_arrays, rollout_cache_scales
from hora.utils.rotation import validate_rotation_direction
from hora.utils.hand_asset import normalize_digit_hand_config, validate_digit_hand_config

# repo root, e.g. ".../allegro_inhand_rotation/" -- this file lives at
# hora/tasks/isaaclab/, three levels below the repo root.
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../"))

_OBJECT_ASSET_CFG = SceneEntityCfg("object")
_ROBOT_ASSET_CFG = SceneEntityCfg("robot")


def _stable_usd_cache_dir(source_path: str) -> str:
    """A fixed, content-hashed cache dir next to `source_path`.

    Passing this as `usd_dir` (instead of leaving it `None`, which defaults to a fresh
    `/tmp/IsaacLab/usd_<timestamp>_<random>` dir every call) is what makes
    `AssetConverterBase`'s lazy-conversion check actually able to hit: it compares an
    MD5 of the source file + converter options against `usd_dir/.asset_hash` and skips
    reconversion when they match, both within one run and across reruns.
    """
    stem = os.path.splitext(os.path.basename(source_path))[0]
    return os.path.join(os.path.dirname(source_path), "usd_cache", stem)


def _make_mesh_materials_opaque(converter: sim_utils.MeshConverter) -> None:
    """Repair YCB's Meshlab `Tr 1` materials without replacing their textures.

    The importer maps these materials to OmniPBR_Opacity with opacity_constant=0.
    Edit the geometry layer itself because materials beneath an instanceable
    reference cannot be overridden on the instance. Run on cache hits too so
    previously converted, invisible assets are repaired without reconversion.
    """
    usd_path = (
        os.path.join(converter.usd_dir, converter.usd_instanceable_meshes_path)
        if converter.cfg.make_instanceable
        else converter.usd_path
    )
    stage = Usd.Stage.Open(usd_path)
    changed = False
    # Exported geometry layers can have an `over` ancestor, so include undefined prims.
    for prim in stage.TraverseAll():
        if prim.GetTypeName() != "Shader":
            continue
        for name, value in (("inputs:opacity_constant", 1.0), ("inputs:enable_opacity", False)):
            attr = prim.GetAttribute(name)
            if attr and attr.Get() != value:
                attr.Set(value)
                changed = True
    if changed:
        stage.GetRootLayer().Save()


# Placeholder tuning values -- matches the numbers `inhand_rotation`'s own `ALLEGRO_HAND_DIGIT_CFG`
# uses for the same elastomer bodies (see that repo's `assets/allegro_hand_digit_cfg.py`, itself
# borrowed from isaaclab_contrib's TacSL quick-start example): "tune once real DIGIT gel material
# properties are available."
_ELASTOMER_COMPLIANT_CONTACT_STIFFNESS = 100.0
_ELASTOMER_COMPLIANT_CONTACT_DAMPING = 10.0
# _ELASTOMER_COMPLIANT_CONTACT_STIFFNESS = 200.0
# _ELASTOMER_COMPLIANT_CONTACT_DAMPING = 0.1


@clone
def _spawn_urdf_with_compliant_contact_material(
    prim_path: str,
    cfg: "UrdfFileWithCompliantContactCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """`isaaclab.sim.spawners.from_files.spawn_from_urdf`, plus binding a compliant-contact
    physics material onto specific prims of the converted asset.

    A URDF-flavored port of `isaaclab.sim.spawners.from_files.from_files.
    spawn_from_usd_with_compliant_contact_material` (no URDF equivalent exists upstream -- only
    `UsdFileWithCompliantContactCfg`, for an asset that is already a USD file), plus one extra
    step `inhand_rotation`'s own `allegro_hand_digit_cfg.py` had to add on top of that same
    upstream helper: Isaac Sim's URDF importer always authors each body's collision geometry as an
    instanceable reference (independent of `UrdfConverterCfg.make_instanceable`), and
    `bind_physics_material`'s traversal refuses to descend into an instanced prim -- without the
    `make_uninstanceable` call below, the bind silently no-ops ("Could not perform
    'bind_physics_material' on any prims under: ...") instead of reaching the actual collider mesh.

    See `UrdfFileWithCompliantContactCfg`'s own docstring for why a URDF-imported DIGIT elastomer
    specifically needs this.
    """
    urdf_loader = UrdfConverter(cfg)
    prim = _spawn_from_usd_file(prim_path, urdf_loader.usd_path, cfg, translation, orientation)

    stiff = cfg.compliant_contact_stiffness
    damp = cfg.compliant_contact_damping
    if cfg.physics_material_prim_path is None or (stiff is None and damp is None):
        return prim

    prim_paths = (
        [cfg.physics_material_prim_path]
        if isinstance(cfg.physics_material_prim_path, str)
        else cfg.physics_material_prim_path
    )
    
    material_kwargs = {}
    if stiff is not None:
        material_kwargs["compliant_contact_stiffness"] = stiff
    if damp is not None:
        material_kwargs["compliant_contact_damping"] = damp
    material_cfg = RigidBodyMaterialCfg(**material_kwargs)

    # Keep the material outside the cloned Robot subtree. Four material prims
    # per hand exhaust PhysX's 64K material table at large environment counts.
    # Only the physical coefficients are shared: geometry, camera poses, and
    # tactile/contact buffers remain per environment. Key by compliance settings
    # so separately configured hands in one stage do not overwrite each other.
    material_key = hashlib.sha256(repr(sorted(material_kwargs.items())).encode()).hexdigest()[:16]
    material_path = f"/World/PhysicsMaterials/HoraDigitCompliant_{material_key}"
    if not prim.GetStage().GetPrimAtPath(material_path).IsValid():
        material_cfg.func(material_path, material_cfg)

    for path in prim_paths:
        rigid_body_prim_path = path if path.startswith("/") else f"{prim_path}/{path}"
        make_uninstanceable(rigid_body_prim_path)
        bind_physics_material(rigid_body_prim_path, material_path)

    return prim


@configclass
class UrdfFileWithCompliantContactCfg(sim_utils.UrdfFileCfg):
    """`UrdfFileCfg`, plus applying a compliant-contact physics material to specific prims of the
    converted asset -- the URDF-import equivalent of `isaaclab.sim.UsdFileWithCompliantContactCfg`.

    Needed for the DIGIT elastomer pads specifically: `VisuoTactileSensor`'s tactile depth image
    is a `distance_to_image_plane` render of the elastomer's own *rigid* collision mesh, so any
    "gel deformation" it ever reports comes entirely from how far that mesh is allowed to
    interpenetrate the contacting object. An ordinary rigid PhysX contact resolves interpenetration
    almost immediately at `rest_offset`, so without this, the pad registers near-zero indentation
    (and hence a near-flat/no-contact tactile RGB and depth image) regardless of contact force. A
    compliant contact material turns that resolution into a spring (stiffness/damping) instead,
    letting the rigid mesh visibly sink in under load, the way a real compliant gel pad would. This
    is exactly what `inhand_rotation`'s own `ALLEGRO_HAND_DIGIT_CFG` binds onto its elastomer
    bodies, and was the missing piece in this repo's own DIGIT hand asset (`build_hora_env_cfg`
    spawned every hand -- DIGIT or not -- through plain `UrdfFileCfg`) before this class existed.
    """

    func: Callable = _spawn_urdf_with_compliant_contact_material

    compliant_contact_stiffness: float | None = None
    """Same as `isaaclab.sim.spawners.materials.RigidBodyMaterialCfg.compliant_contact_stiffness`."""

    compliant_contact_damping: float | None = None
    """Same as `isaaclab.sim.spawners.materials.RigidBodyMaterialCfg.compliant_contact_damping`."""

    physics_material_prim_path: str | list[str] | None = None
    """Prim(s) (relative to this asset's own `prim_path`, e.g. a `link_*_tip_elastomer` body) to
    bind the compliant material onto. `None` (the default) skips binding entirely, leaving
    `UrdfFileCfg`'s ordinary rigid contact behavior untouched -- e.g. for hand assets with no
    elastomer body at all (the non-DIGIT tasks)."""


def _parse_primitive_geometry(urdf_path: str) -> dict:
    """Read the single `<box>`/`<cylinder>`/`<sphere>` collision geometry out of one
    of the `assets/{cuboid,cylinder,sphere}/*/*.urdf` object files.

    These objects are spawned as native IsaacLab shape prims (`CuboidCfg`/etc.)
    instead of being round-tripped through the URDF->USD converter -- see
    `AllegroHandHoraEnv._build_object_cfg` for why.
    """
    root = ET.parse(urdf_path).getroot()
    geom = root.find("./link/collision/geometry")
    box = geom.find("box")
    if box is not None:
        x, y, z = (float(v) for v in box.get("size").split())
        return {"kind": "cuboid", "size": (x, y, z)}
    cylinder = geom.find("cylinder")
    if cylinder is not None:
        return {"kind": "cylinder", "radius": float(cylinder.get("radius")), "height": float(cylinder.get("length"))}
    sphere = geom.find("sphere")
    if sphere is not None:
        return {"kind": "sphere", "radius": float(sphere.get("radius"))}
    raise ValueError(f"{urdf_path}: no <box>/<cylinder>/<sphere> collision geometry found")


def _parse_mesh_geometry(urdf_path: str) -> dict:
    """Read the single `<mesh>` visual geometry out of one of the flat
    `assets/{ycb,dextouch}/*.urdf` object files (e.g. `assets/ycb/006_mustard_bottle.urdf`,
    referencing `006_mustard_bottle/google_16k/textured.obj`).

    Unlike the primitive shapes, these have no simple analytic form -- they're spawned
    by pre-converting the referenced OBJ/STL mesh to USD via IsaacLab's `MeshConverter`
    (see `AllegroHandHoraEnv._get_mesh_usd_path`) rather than through the URDF->USD
    converter, for the same `RigidObject` composition-breakage reason documented on
    `_build_object_cfg`. The collision mesh referenced separately in the URDF (a VHACD
    decomposition) is not used; `MeshConverter` instead derives an approximate convex
    decomposition straight from the visual mesh, which is simpler and matches the
    `scripts/tools/convert_mesh.py` usage pattern IsaacLab itself documents.
    """
    root = ET.parse(urdf_path).getroot()
    mesh = root.find("./link/visual/geometry/mesh")
    mesh_path = os.path.normpath(os.path.join(os.path.dirname(urdf_path), mesh.get("filename")))
    scale = tuple(float(v) for v in mesh.get("scale", "1.0 1.0 1.0").split())
    return {"kind": "mesh", "mesh_path": mesh_path, "scale": scale}


@configclass
class EventCfg:
    """Domain randomization applied once at env creation (`mode="startup"`).

    The original only ever samples object mass/COM/friction once, in `_create_envs`;
    `reset_idx` never re-samples them (unlike the PD gains, which HORA does re-sample
    every episode -- ported directly in `AllegroHandHoraEnv._reset_idx` instead, since
    they drive a hand-rolled torque law rather than an IsaacLab actuator model).
    """

    object_mass: EventTerm | None = None
    object_com: EventTerm | None = None
    object_friction: EventTerm | None = None
    # the original samples ONE friction value shared by hand and object; IsaacLab's
    # per-asset material-randomization term samples each asset independently, so this
    # is a reasonable but not bit-exact stand-in (see EventCfg docstring above).
    hand_friction: EventTerm | None = None


@configclass
class AllegroHandHoraEnvCfg(DirectRLEnvCfg):
    # populated by `build_hora_env_cfg` below
    decimation: int = 6
    episode_length_s: float = 20.0
    action_space: int = 16
    observation_space: int = 96
    state_space: int = 0

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=0.25,
        # object geometry/scale varies per env (see `_build_object_cfg`); PhysX's fast
        # replicate-from-source-0 path assumes identical per-env assets, so it must
        # stay off for the whole scene (this also applies to the -- otherwise
        # identical -- hand articulations, at some perf cost).
        replicate_physics=False,
    )
    robot_cfg: ArticulationCfg = None
    events: EventCfg = EventCfg()

    # the raw `config["env"]` dict from configs/task/*.yaml -- everything HORA-specific
    # (reward scales, randomization ranges, priv-info toggles, object type list, grasp
    # cache name, controller gains) is read from here rather than re-modeled as typed
    # configclass fields one by one.
    hora_cfg: dict = None
    # the raw `config["sim"]` dict, needed for the per-asset PhysX property translation
    # in `sim_cfg.py` (solver iterations, contact offsets, depenetration velocity).
    hora_sim_dict: dict = None


def build_hora_env_cfg(
    config: dict, sim_device: str, headless: bool = True
) -> AllegroHandHoraEnvCfg:
    # AppLauncher owns rendering; headless does not change the physics config.
    # strip any leftover OmegaConf `ListConfig`/`DictConfig` nodes before this dict gets
    # attached to `AllegroHandHoraEnvCfg` -- see `to_plain_container`'s docstring.
    config = hora_sim_cfg.to_plain_container(config)
    env_cfg = config["env"]
    sim_dict = config["sim"]
    controller_cfg = env_cfg["controller"]
    decimation = controller_cfg["controlFrequencyInv"]
    dt = sim_dict["dt"]

    normalize_digit_hand_config(env_cfg)
    validate_digit_hand_config(env_cfg)
    hand_asset_file = os.path.join(REPO_ROOT, env_cfg["asset"]["handAsset"])
    hand_spawn_kwargs = dict(
        asset_path=hand_asset_file,
        usd_dir=_stable_usd_cache_dir(hand_asset_file),
        fix_base=True,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        # `target_type="none"` documents that it forces stiffness/damping to 0.0 at
        # conversion time, but `gains.stiffness` still has no default and fails
        # `cfg.validate()` if left unset -- so set it explicitly too.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        articulation_props=hora_sim_cfg.build_articulation_root_props(sim_dict),
        collision_props=hora_sim_cfg.build_collision_props(sim_dict),
        rigid_props=hora_sim_cfg.build_rigid_body_props(sim_dict, disable_gravity=True),
    )
    # Only the DIGIT tasks' `fingertipLinkNames` override points at `link_*_tip_elastomer`
    # bodies (see LeftAllegroHandDigitHora.yaml) -- other hand assets (allegro_hora.urdf,
    # allegro_left/right.urdf) have no elastomer body to bind a compliant material onto, so
    # they keep plain `UrdfFileCfg`'s ordinary rigid contact behavior unchanged.
    elastomer_links = [
        name for name in env_cfg["asset"].get("fingertipLinkNames", []) if name.endswith("_elastomer")
    ]
    if elastomer_links:
        hand_spawn_cfg = UrdfFileWithCompliantContactCfg(
            physics_material_prim_path=elastomer_links,
            compliant_contact_stiffness=_ELASTOMER_COMPLIANT_CONTACT_STIFFNESS,
            compliant_contact_damping=_ELASTOMER_COMPLIANT_CONTACT_DAMPING,
            **hand_spawn_kwargs,
        )
    else:
        hand_spawn_cfg = sim_utils.UrdfFileCfg(**hand_spawn_kwargs)

    robot_cfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=hand_spawn_cfg,
        init_state=ArticulationCfg.InitialStateCfg(
            # matches `_init_object_pose`'s `allegro_hand_start_pose`: pos (0, 0, 0.5),
            # rot = Quat.from_axis_angle((0,1,0), -pi/2) * Quat.from_axis_angle((1,0,0), pi/2)
            # re-expressed in IsaacLab's (w, x, y, z) quaternion convention.
            pos=(0.0, 0.0, 0.5),
            rot=(0.5, 0.5, -0.5, 0.5),
            # this spawn-time default is immediately overwritten by `_reset_idx`'s
            # grasp-cache (or canonical-pose, for the Grasp env) pose on the very first
            # reset -- but IsaacLab validates it against the joint's own limits at
            # articulation init regardless. `joint_12_0` (thumb base/CMC) is the only
            # one of the 16 joints whose range, [0.263, 1.396], excludes 0; reusing the
            # same value the repo's own `CANONICAL_POSE[4]` uses for it.
            # a wildcard alongside an exact-name key both matching the same joint is an
            # ambiguous "multiple matches" error in IsaacLab -- needs a negative
            # lookahead to exclude "joint_12_0" from the wildcard, not just a more
            # specific second entry (same trick `isaaclab_assets`' own `ALLEGRO_HAND_CFG`
            # uses for its equivalent "thumb_joint_0" special case).
            joint_pos={"^(?!joint_12_0$).*$": 0.0, "joint_12_0": 1.104},
        ),
        actuators={
            # torque_control=True: PhysX applies pure effort commands, the P/D law
            # itself runs in Python every physics sub-step (`_apply_action`), matching
            # the original's `DOF_MODE_EFFORT` branch in `_create_envs`. torque_control
            # =False: PhysX's own implicit PD drive does the work instead, matching the
            # original's `DOF_MODE_POS` branch -- `_apply_action` just forwards
            # `cur_targets` via `set_joint_position_target` every sub-step there.
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=0.5,
                stiffness=0.0 if controller_cfg["torque_control"] else controller_cfg["pgain"],
                damping=0.0 if controller_cfg["torque_control"] else controller_cfg["dgain"],
                friction=0.01,
                armature=0.001,
            ),
        },
    )

    return AllegroHandHoraEnvCfg(
        decimation=decimation,
        # ceil()'d by DirectRLEnv into `max_episode_length`; the tiny epsilon guards
        # against float rounding pushing the ceil up by one step.
        episode_length_s=env_cfg["episodeLength"] * dt * decimation - 1e-6,
        action_space=env_cfg["numActions"],
        observation_space=env_cfg["numObservations"],
        state_space=0,
        sim=hora_sim_cfg.build_simulation_cfg(sim_dict, sim_device),
        scene=InteractiveSceneCfg(num_envs=env_cfg["numEnvs"], env_spacing=env_cfg["envSpacing"], replicate_physics=False),
        robot_cfg=robot_cfg,
        events=_build_event_cfg(env_cfg["randomization"]),
        hora_cfg=env_cfg,
        hora_sim_dict=sim_dict,
    )


def _build_event_cfg(rand_cfg: dict) -> EventCfg:
    events = EventCfg()
    if rand_cfg["randomizeMass"]:
        events.object_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": _OBJECT_ASSET_CFG,
                "mass_distribution_params": (rand_cfg["randomizeMassLower"], rand_cfg["randomizeMassUpper"]),
                "operation": "abs",
            },
        )
    if rand_cfg["randomizeCOM"]:
        events.object_com = EventTerm(
            func=hora_sim_cfg.randomize_rigid_object_com,
            mode="startup",
            params={
                "asset_cfg": _OBJECT_ASSET_CFG,
                "com_range": {
                    "x": (rand_cfg["randomizeCOMLower"], rand_cfg["randomizeCOMUpper"]),
                    "y": (rand_cfg["randomizeCOMLower"], rand_cfg["randomizeCOMUpper"]),
                    "z": (rand_cfg["randomizeCOMLower"], rand_cfg["randomizeCOMUpper"]),
                },
            },
        )
    if rand_cfg["randomizeFriction"]:
        friction_range = (rand_cfg["randomizeFrictionLower"], rand_cfg["randomizeFrictionUpper"])
        events.object_friction = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": _OBJECT_ASSET_CFG,
                "static_friction_range": friction_range,
                "dynamic_friction_range": friction_range,
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )
        events.hand_friction = EventTerm(
            func=hora_sim_cfg.randomize_hand_friction_usd,
            mode="prestartup",
            params={
                "friction_range": friction_range,
                "num_buckets": 64,
            },
        )
    return events


class AllegroHandHoraEnv(DirectRLEnv):
    cfg: AllegroHandHoraEnvCfg

    def __init__(self, cfg: AllegroHandHoraEnvCfg, render_mode: str | None = None, **kwargs):
        # ---- everything `_setup_scene` needs must be ready before `super().__init__()`,
        # since that call is what triggers `_setup_scene()` -- mirrors the original's own
        # "before calling init in VecTask, need to do: 1) randomization, 2) priv info,
        # 3) object assets, 4) reward" ordering in `AllegroHandHora.__init__`.
        env_cfg = cfg.hora_cfg
        self.debug_viz = env_cfg["enableDebugVis"]
        self.reset_z_threshold = env_cfg["reset_height_threshold"]
        self.grasp_cache_name = env_cfg["grasp_cache_name"]
        self.base_obj_scale = env_cfg["baseObjScale"]
        self.save_init_pose = env_cfg["genGrasps"]
        self.evaluate = env_cfg.get("on_evaluation", False)
        self.torque_control = env_cfg["controller"]["torque_control"]
        self.control_freq_inv = env_cfg["controller"]["controlFrequencyInv"]
        self.p_gain_scalar = env_cfg["controller"]["pgain"]
        self.d_gain_scalar = env_cfg["controller"]["dgain"]
        self.priv_info_dict = {
            "obj_position": (0, 3),
            "obj_scale": (3, 4),
            "obj_mass": (4, 5),
            "obj_friction": (5, 6),
            "obj_com": (6, 9),
        }
        self._setup_priv_option_config(env_cfg["privInfo"])
        self._setup_domain_rand_config(env_cfg["randomization"])
        self._setup_reward_config(env_cfg["reward"])
        self._setup_object_info(env_cfg["object"])
        # Default to the configured object type (e.g. cuboid_default), not expanded
        # asset names. Override the cache type for evaluation on a different object.
        self.grasp_cache_dir = os.path.join(
            REPO_ROOT, "cache", env_cfg.get("grasp_cache_object_type", self.object_type)
        )
        self.prop_hist_len = env_cfg["hora"]["propHistoryLen"]
        self.num_env_factors = env_cfg["hora"]["privInfoDim"]
        self.force_scale = env_cfg.get("forceScale", 0.0)
        self.random_force_prob_scalar = env_cfg.get("randomForceProbScalar", 0.0)
        self.force_decay = env_cfg.get("forceDecay", 0.99)
        self.force_decay_interval = env_cfg.get("forceDecayInterval", 0.08)

        # Validate and load before constructing the simulation. Grasp generation
        # creates its own states; fixed-scale policy rollouts use one exact cache.
        self.grasp_cache_scales = [] if self.save_init_pose else rollout_cache_scales(
            self.randomize_scale, self.scale_list_init, self.randomize_scale_list, self.base_obj_scale
        )
        cached_grasps = load_grasp_cache_arrays(
            self.grasp_cache_dir, self.grasp_cache_name, self.grasp_cache_scales
        )

        super().__init__(cfg, render_mode, **kwargs)

        # ---- everything below needs `self.device`/`self.hand`/`self.object`, which only
        # exist once `super().__init__()` (and thus `_setup_scene()`) has returned.
        self.num_hand_dofs = self.hand.num_joints
        self.num_dofs = self.num_hand_dofs
        self.num_actions = env_cfg["numActions"]
        self.num_obs = env_cfg["numObservations"]
        # `max_episode_length` is a read-only property on `DirectRLEnv` itself, derived
        # from `episode_length_s`/`decimation`/`sim.dt` -- which `build_hora_env_cfg`
        # already set to reproduce `env_cfg["episodeLength"]` exactly, so no assignment
        # is needed (or possible) here.

        # `get_dof_limits()` is per-env batched, shape (num_envs, num_dofs, 2) -- unlike
        # the original's flat (num_dofs,) `allegro_hand_dof_lower/upper_limits` (built
        # once from the asset properties under IsaacGym, identical across envs). Every
        # env shares the same joint limits here too (one hand asset type), so take env
        # 0's slice: keeping these flat is what lets them broadcast correctly against
        # dof_pos tensors indexed down to an env *subset* elsewhere in this file (e.g.
        # `at_reset_env_ids` in `_get_observations`), rather than needing every such
        # indexing site to also subset-index the limits.
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.allegro_hand_dof_lower_limits = joint_pos_limits[0, :, 0]
        self.allegro_hand_dof_upper_limits = joint_pos_limits[0, :, 1]

        self.prev_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self.actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float, device=self.device)
        self.torques = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float, device=self.device)
        self.dof_vel_finite_diff = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self._previous_dof_pos = self.hand.data.joint_pos.clone()
        self.rb_forces = torch.zeros((self.num_envs, 1, 3), dtype=torch.float, device=self.device)

        assert isinstance(self.p_gain_scalar, (int, float)) and isinstance(self.d_gain_scalar, (int, float))
        self.p_gain = torch.full((self.num_envs, self.num_actions), float(self.p_gain_scalar), device=self.device)
        self.d_gain = torch.full((self.num_envs, self.num_actions), float(self.d_gain_scalar), device=self.device)

        self.priv_info_buf = torch.zeros((self.num_envs, self.num_env_factors), device=self.device, dtype=torch.float)
        self.proprio_hist_buf = torch.zeros((self.num_envs, self.prop_hist_len, 32), device=self.device, dtype=torch.float)
        self.obs_buf_lag_history = torch.zeros((self.num_envs, 80, self.num_obs // 3), device=self.device, dtype=torch.float)
        self.at_reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.rot_axis_buf = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.rot_axis_buf[:, 2] = self.rotation_direction
        self.init_pose_buf = torch.zeros((self.num_envs, self.num_dofs), device=self.device, dtype=torch.float)

        self.saved_grasping_states = {
            scale: torch.from_numpy(poses).float().to(self.device)
            for scale, poses in cached_grasps.items()
        }

        self._compute_intermediate_values()
        self.object_rot_prev = self.object_rot.clone()
        self.object_pos_prev = self.object_pos.clone()

        # Read back the values the startup randomization events (mass/COM/friction)
        # actually applied, and record them into priv_info -- this way priv_info is
        # guaranteed to match what physics is using rather than duplicating the
        # sampling. Matches the original's un-normalized raw storage (no lower/upper
        # passed to `_update_priv_buf` for these three fields in the base Hora task).
        all_envs = slice(None)
        self._update_priv_buf(all_envs, "obj_scale", self._object_scales)
        self._update_priv_buf(all_envs, "obj_mass", self.object.root_physx_view.get_masses()[:, 0].to(self.device))
        # `RigidObject.root_physx_view.get_coms()` is `(count, 7)` -- no per-body
        # dimension, unlike `Articulation`'s `(count, max_links, 7)`.
        self._update_priv_buf(all_envs, "obj_com", self.object.root_physx_view.get_coms()[:, :3].to(self.device))
        friction = self.object.root_physx_view.get_material_properties()[:, 0, 0].to(self.device)
        self._update_priv_buf(all_envs, "obj_friction", friction)

    # ------------------------------------------------------------------
    # scene / asset setup
    # ------------------------------------------------------------------
    def _setup_scene(self):
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self._build_object_cfg())

        sim_utils.spawn_ground_plane("/World/ground", sim_utils.GroundPlaneCfg())

        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _get_mesh_usd_path(
        self,
        mesh_path: str,
        rigid_props: sim_utils.RigidBodyPropertiesCfg,
        collision_props: sim_utils.CollisionPropertiesCfg,
        mass_props: sim_utils.MassPropertiesCfg,
        force_opaque: bool = False,
    ) -> str:
        """Lazily convert an OBJ/STL mesh (from a `assets/{ycb,dextouch}/*.urdf`
        object's `<visual><mesh>`) to USD via IsaacLab's `MeshConverter`, memoized per
        mesh file for the lifetime of this env instance -- multiple envs (and multiple
        scale buckets) spawning the same object all reference the one converted file.

        `MeshConverter` is run eagerly here (it does the conversion synchronously in
        its own `__init__`, not lazily like `UrdfConverter`), same as the one-off CLI
        usage in IsaacLab's own `scripts/tools/convert_mesh.py`. Caching is handled the
        same way as the hand's URDF conversion (`_stable_usd_cache_dir`): a fixed
        `usd_dir` next to the source file lets `AssetConverterBase`'s content-hash check
        skip reconversion on repeat runs.

        `rigid_props`/`collision_props`/`mass_props` are baked in at conversion time
        (applied to the converted file's top-level Xform) rather than left to the
        per-env `UsdFileCfg` spawn: unlike the URDF converter, `MeshConverter` never
        applies `RigidBodyAPI`/mass/collision schemas unless told to at conversion
        time, and `UsdFileCfg`'s own `rigid_props` etc. only *modify* an existing
        schema's attribute values at spawn time -- they don't apply it for the first
        time. Skipping this bake-in is what raised "Failed to find a rigid body...
        Please ensure that the prim has 'USD RigidBodyAPI' applied" the first time
        this was tried without it. Safe to share across envs/scale-buckets since
        these three configs don't vary per env (only `obj_scale`, applied separately
        via `UsdFileCfg.scale` per spawn, does).
        """
        if mesh_path not in self._mesh_usd_cache:
            converter = sim_utils.MeshConverter(
                sim_utils.MeshConverterCfg(
                    asset_path=mesh_path,
                    usd_dir=_stable_usd_cache_dir(mesh_path),
                    mesh_collision_props=sim_utils.ConvexDecompositionPropertiesCfg(),
                    rigid_props=rigid_props,
                    collision_props=collision_props,
                    mass_props=mass_props,
                )
            )
            if force_opaque:
                _make_mesh_materials_opaque(converter)
            self._mesh_usd_cache[mesh_path] = converter.usd_path
        return self._mesh_usd_cache[mesh_path]

    def _build_object_cfg(self) -> RigidObjectCfg:
        num_envs = self.cfg.scene.num_envs
        num_scales = len(self.randomize_scale_list) if self.randomize_scale else 1
        per_env_scale = np.zeros(num_envs, dtype=np.float32)
        per_env_asset_cfgs = []
        self._mesh_usd_cache = {}
        object_rigid_props = hora_sim_cfg.build_rigid_body_props(self.cfg.hora_sim_dict, disable_gravity=False)
        object_collision_props = hora_sim_cfg.build_collision_props(self.cfg.hora_sim_dict)
        # matches the URDFs' own `<mass value="0.05"/>` -- only a placeholder default
        # anyway, since the `object_mass` startup event overwrites it when enabled.
        object_mass_props = sim_utils.MassPropertiesCfg(mass=0.05)

        # Cuboid/cylinder/sphere objects are spawned as native IsaacLab shape prims
        # (not round-tripped through the URDF->USD converter): Isaac Sim 5.1's URDF
        # importer splits its output into a top usd that *payloads* a
        # `configuration/*_physics.usd` sublayer, whose own geometry-defining
        # `/visuals`/`/colliders` scopes only get pulled in via an internal
        # (same-layer, empty-assetPath) reference from within the payloaded subtree --
        # confirmed empty/invisible both via raw `Usd.Stage.Open` and by opening the
        # converted file directly in Kit on an empty stage. `Articulation` (the hand)
        # renders fine through this same pattern; `RigidObject` (the object) doesn't --
        # spawning shapes natively sidesteps the whole broken composition path. Mesh
        # objects (ycb/dextouch) can't be represented as a native shape prim, so those
        # go through `MeshConverter` instead (`_get_mesh_usd_path`) and are spawned as
        # a `UsdFileCfg` -- `MeshConverter`'s flat Xform/geometry USD output doesn't hit
        # the same broken payload composition, since it never goes through the URDF
        # importer at all.
        for i in range(num_envs):
            obj_scale = self.base_obj_scale
            if self.randomize_scale:
                bucket = self.randomize_scale_list[i % num_scales]
                obj_scale = float(np.random.uniform(bucket - 0.025, bucket + 0.025))
            per_env_scale[i] = obj_scale

            # object shape/size variety (approximates `sampleProb`'s per-type weighting
            # -- `MultiAssetSpawnerCfg` only supports a flat, order-preserving list, so
            # each env's chosen shape is resolved into its own spawn cfg up front).
            type_id = int(np.random.choice(len(self.object_type_list), p=self.object_type_prob))
            spec = self.object_shape_specs[self.object_type_list[type_id]]
            shape_kwargs = dict(rigid_props=object_rigid_props, collision_props=object_collision_props, mass_props=object_mass_props)
            if spec["kind"] == "cuboid":
                sx, sy, sz = spec["size"]
                shape_cfg = sim_utils.CuboidCfg(size=(sx * obj_scale, sy * obj_scale, sz * obj_scale), **shape_kwargs)
            elif spec["kind"] == "cylinder":
                shape_cfg = sim_utils.CylinderCfg(
                    radius=spec["radius"] * obj_scale, height=spec["height"] * obj_scale, **shape_kwargs
                )
            elif spec["kind"] == "sphere":
                shape_cfg = sim_utils.SphereCfg(radius=spec["radius"] * obj_scale, **shape_kwargs)
            else:
                mx, my, mz = spec["scale"]
                # rigid/collision/mass are baked into the converted USD itself here
                # (see `_get_mesh_usd_path`), not passed via `shape_kwargs` -- unlike
                # the native shape prims below, `UsdFileCfg`'s `rigid_props` etc. can
                # only modify an already-applied schema, not apply one for the first
                # time.
                shape_cfg = sim_utils.UsdFileCfg(
                    usd_path=self._get_mesh_usd_path(
                        spec["mesh_path"],
                        object_rigid_props,
                        object_collision_props,
                        object_mass_props,
                        force_opaque=spec.get("force_opaque", False),
                    ),
                    scale=(mx * obj_scale, my * obj_scale, mz * obj_scale),
                )
            per_env_asset_cfgs.append(shape_cfg)
        self._object_scales = torch.from_numpy(per_env_scale).to(self.device)

        _, _, obj_pos = self._init_object_pose()
        return RigidObjectCfg(
            prim_path="/World/envs/env_.*/Object",
            spawn=MultiAssetSpawnerCfg(assets_cfg=per_env_asset_cfgs, random_choice=False),
            init_state=RigidObjectCfg.InitialStateCfg(pos=obj_pos),
        )

    def _init_object_pose(self):
        # direct port of `_init_object_pose` in the original allegro_hand_hora.py
        hand_pos = (0.0, 0.0, 0.5)
        hand_rot = (0.5, 0.5, -0.5, 0.5)
        pose_dx = -0.01
        pose_dy = -0.01
        obj_x = hand_pos[0] + pose_dx
        obj_y = hand_pos[1] + pose_dy  # overrides the `+ pose_dy` computation, as in the original
        object_z = 0.66 if self.save_init_pose else 0.65
        if "internal" not in self.grasp_cache_name:
            object_z -= 0.02
        return hand_pos, hand_rot, (obj_x, obj_y, object_z)

    # ------------------------------------------------------------------
    # low-level control (runs once per physics sub-step, decimation times per env step)
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone().to(self.device)
        targets = self.prev_targets + (1.0 / 24.0) * self.actions
        self.cur_targets[:] = tensor_clamp(targets, self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits)
        self.prev_targets[:] = self.cur_targets.clone()

        self.object_rot_prev[:] = self.object_rot
        self.object_pos_prev[:] = self.object_pos

        if self.force_scale > 0.0:
            self.rb_forces *= self.force_decay ** (self.physics_dt / self.force_decay_interval)
            obj_mass = self.object.root_physx_view.get_masses()[:, 0].to(self.device)
            prob = self.random_force_prob_scalar
            force_env_ids = (torch.rand(self.num_envs, device=self.device) < prob).nonzero(as_tuple=False).squeeze(-1)
            self.rb_forces[force_env_ids, 0, :] = (
                torch.randn((len(force_env_ids), 3), device=self.device) * obj_mass[force_env_ids, None] * self.force_scale
            )
            # `forces`/`torques` must stay 3D -- (len(env_ids), len(body_ids), 3) -- even
            # for a single-body RigidObject; slicing off the body dim (`rb_forces[:, 0]`)
            # collapses it to 2D, which `wp.from_torch(..., dtype=wp.vec3f)` then turns
            # into a 1D array of vec3s instead of the 2D one the kernel expects.
            self.object.set_external_force_and_torque(self.rb_forces, torch.zeros_like(self.rb_forces))

    def _apply_action(self) -> None:
        if not self.torque_control:
            # PhysX's own implicit PD drive (configured via the `fingers` actuator's
            # stiffness/damping in `build_hora_env_cfg`) does the P/D law here, so
            # `self.torques`/`self.dof_vel_finite_diff` are never touched in this mode
            # -- matching the original, where they likewise stay at their zero-init
            # value for the lifetime of a `torque_control=False` run (only the
            # `if self.torque_control:` branch of `update_low_level_control` ever
            # wrote them), so `torque_penalty`/`work_penalty` are always zero here.
            self.hand.set_joint_position_target(self.cur_targets)
            return

        dof_pos = self.hand.data.joint_pos
        # IsaacLab refreshes joint_pos lazily: two reads in this call return the
        # same state. Keep the previous physics step's positions independently.
        dof_vel = (dof_pos - self._previous_dof_pos) / self.physics_dt
        self.dof_vel_finite_diff.copy_(dof_vel)
        self._previous_dof_pos.copy_(dof_pos)

        pos_error = self.cur_targets - dof_pos
        torques = self.p_gain * pos_error - self.d_gain * dof_vel
        self.torques = torch.clip(torques, -0.5, 0.5)
        self.hand.set_joint_effort_target(self.torques)

    # ------------------------------------------------------------------
    # observations / reward / termination
    # ------------------------------------------------------------------
    def _compute_intermediate_values(self):
        self.object_pos = self.object.data.root_pos_w - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w
        self.object_linvel = self.object.data.root_lin_vel_w
        self.object_angvel = self.object.data.root_ang_vel_w
        self.allegro_hand_dof_pos = self.hand.data.joint_pos
        self.allegro_hand_dof_vel = self.hand.data.joint_vel

    def _get_observations(self) -> dict:
        self._compute_intermediate_values()

        prev_obs_buf = self.obs_buf_lag_history[:, 1:].clone()
        joint_noise = (torch.rand_like(self.allegro_hand_dof_pos) * 2.0 - 1.0) * self.joint_noise_scale
        cur_dof_normalized = unscale(
            joint_noise + self.allegro_hand_dof_pos, self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits
        ).unsqueeze(1)
        cur_tar_buf = self.cur_targets[:, None]
        cur_obs_buf = torch.cat([cur_dof_normalized, cur_tar_buf], dim=-1)
        self.obs_buf_lag_history[:] = torch.cat([prev_obs_buf, cur_obs_buf], dim=1)

        at_reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.at_reset_buf[at_reset_env_ids] = 0
        # `at_reset_env_ids` is empty on essentially every step after the first --
        # indexing down to a zero-length tensor and feeding it into the TorchScript-
        # jitted `scale_transform` (`unscale`) trips "Global alloc not supported yet"
        # in that kernel. Nothing to update anyway when it's empty, so just skip.
        if len(at_reset_env_ids) > 0:
            self.obs_buf_lag_history[at_reset_env_ids, :, 0:16] = unscale(
                self.allegro_hand_dof_pos[at_reset_env_ids], self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits
            ).unsqueeze(1)
            self.obs_buf_lag_history[at_reset_env_ids, :, 16:32] = self.allegro_hand_dof_pos[at_reset_env_ids].unsqueeze(1)

        t_buf = self.obs_buf_lag_history[:, -3:].reshape(self.num_envs, -1).clone()
        obs = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float)
        obs[:, : t_buf.shape[1]] = t_buf
        self.proprio_hist_buf[:] = self.obs_buf_lag_history[:, -self.prop_hist_len :].clone()

        self._update_priv_buf(slice(None), "obj_position", self.object_pos.clone())

        return {"obs": obs, "policy": obs, "priv_info": self.priv_info_buf, "proprio_hist": self.proprio_hist_buf}

    def _get_rewards(self) -> torch.Tensor:
        pose_diff_penalty = ((self.allegro_hand_dof_pos - self.init_pose_buf) ** 2).sum(-1)
        torque_penalty = (self.torques**2).sum(-1)
        work_penalty = ((self.torques * self.dof_vel_finite_diff).sum(-1)) ** 2

        angdiff = quat_to_axis_angle(quat_mul(self.object_rot, quat_conjugate(self.object_rot_prev)))
        object_angvel = angdiff / (self.control_freq_inv * self.physics_dt)
        vec_dot = (object_angvel * self.rot_axis_buf).sum(-1)
        rotate_reward = torch.clip(vec_dot, max=self.angvel_clip_max, min=self.angvel_clip_min)

        object_linvel = (self.object_pos - self.object_pos_prev) / (self.control_freq_inv * self.physics_dt)
        object_linvel_penalty = torch.norm(object_linvel, p=1, dim=-1)

        reward = (
            self.rotate_reward_scale * rotate_reward
            + self.object_linvel_penalty_scale * object_linvel_penalty
            + self.pose_diff_penalty_scale * pose_diff_penalty
            + self.torque_penalty_scale * torque_penalty
            + self.work_penalty_scale * work_penalty
        )

        self.extras["rotation_reward"] = rotate_reward.mean()
        self.extras["object_linvel_penalty"] = object_linvel_penalty.mean()
        self.extras["pose_diff_penalty"] = pose_diff_penalty.mean()
        self.extras["work_done"] = work_penalty.mean()
        self.extras["torques"] = torque_penalty.mean()
        self.extras["roll"] = object_angvel[:, 0].mean()
        self.extras["pitch"] = object_angvel[:, 1].mean()
        self.extras["yaw"] = object_angvel[:, 2].mean()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        fell = self.object_pos[:, -1] < self.reset_z_threshold
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return fell, time_out

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        super()._reset_idx(env_ids)

        if self.randomize_pd_gains:
            self.p_gain[env_ids] = sample_uniform(
                self.randomize_p_gain_lower, self.randomize_p_gain_upper, (len(env_ids), self.num_actions), device=self.device
            )
            self.d_gain[env_ids] = sample_uniform(
                self.randomize_d_gain_lower, self.randomize_d_gain_upper, (len(env_ids), self.num_actions), device=self.device
            )
        self.rb_forces[env_ids] = 0.0

        num_scales = len(self.grasp_cache_scales)
        dof_pos = self.hand.data.joint_pos[env_ids].clone()
        object_pose = torch.cat([self.object.data.root_pos_w[env_ids] - self.scene.env_origins[env_ids], self.object.data.root_quat_w[env_ids]], dim=-1)
        for n_s in range(num_scales):
            scale_key = str(self.grasp_cache_scales[n_s])
            bucket_mask = (env_ids % num_scales) == n_s
            if not bucket_mask.any():
                continue
            n_ids = int(bucket_mask.sum().item())
            sampled_idx = np.random.randint(self.saved_grasping_states[scale_key].shape[0], size=n_ids)
            sampled_pose = self.saved_grasping_states[scale_key][sampled_idx].clone()
            dof_pos[bucket_mask] = sampled_pose[:, :16]
            object_pose[bucket_mask] = sampled_pose[:, 16:]
            self.init_pose_buf[env_ids[bucket_mask]] = sampled_pose[:, :16].clone()

        dof_vel = torch.zeros_like(dof_pos)
        world_pos = object_pose[:, :3] + self.scene.env_origins[env_ids]
        self.object.write_root_pose_to_sim(torch.cat([world_pos, object_pose[:, 3:7]], dim=-1), env_ids)
        self.object.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=self.device), env_ids)

        self.prev_targets[env_ids, : self.num_hand_dofs] = dof_pos
        self.cur_targets[env_ids, : self.num_hand_dofs] = dof_pos
        if not self.torque_control:
            self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self._previous_dof_pos[env_ids] = dof_pos
        self.dof_vel_finite_diff[env_ids] = 0.0

        self.obs_buf_lag_history[env_ids] = 0
        self.priv_info_buf[env_ids, 0:3] = 0
        self.proprio_hist_buf[env_ids] = 0
        self.at_reset_buf[env_ids] = 1
        self._compute_intermediate_values()

    # ------------------------------------------------------------------
    # config parsing (direct ports of the original's `_setup_*` helpers)
    # ------------------------------------------------------------------
    def _setup_priv_option_config(self, p_config):
        self.enable_priv_obj_position = p_config["enableObjPos"]
        self.enable_priv_obj_mass = p_config["enableObjMass"]
        self.enable_priv_obj_scale = p_config["enableObjScale"]
        self.enable_priv_obj_com = p_config["enableObjCOM"]
        self.enable_priv_obj_friction = p_config["enableObjFriction"]

    def _setup_domain_rand_config(self, rand_config):
        # mass/COM/friction are randomized once at env creation for this (base Hora)
        # task -- see `EventCfg` -- but `AllegroHandGraspEnv` re-randomizes mass on every
        # reset, so these bounds are kept here for both subclasses to share.
        self.randomize_mass = rand_config["randomizeMass"]
        self.randomize_mass_lower = rand_config["randomizeMassLower"]
        self.randomize_mass_upper = rand_config["randomizeMassUpper"]
        self.randomize_com = rand_config["randomizeCOM"]
        self.randomize_com_lower = rand_config["randomizeCOMLower"]
        self.randomize_com_upper = rand_config["randomizeCOMUpper"]
        self.randomize_friction = rand_config["randomizeFriction"]
        self.randomize_friction_lower = rand_config["randomizeFrictionLower"]
        self.randomize_friction_upper = rand_config["randomizeFrictionUpper"]
        self.randomize_scale = rand_config["randomizeScale"]
        self.scale_list_init = rand_config["scaleListInit"]
        self.randomize_scale_list = rand_config["randomizeScaleList"]
        self.randomize_pd_gains = rand_config["randomizePDGains"]
        self.randomize_p_gain_lower = rand_config["randomizePGainLower"]
        self.randomize_p_gain_upper = rand_config["randomizePGainUpper"]
        self.randomize_d_gain_lower = rand_config["randomizeDGainLower"]
        self.randomize_d_gain_upper = rand_config["randomizeDGainUpper"]
        self.joint_noise_scale = rand_config["jointNoiseScale"]

    def _setup_reward_config(self, r_config):
        # Snapshots predating this option were always trained about world -Z.
        self.rotation_direction = validate_rotation_direction(r_config.get("rotationDirection", -1))
        self.angvel_clip_min = r_config["angvelClipMin"]
        self.angvel_clip_max = r_config["angvelClipMax"]
        self.rotate_reward_scale = r_config["rotateRewardScale"]
        self.object_linvel_penalty_scale = r_config["objLinvelPenaltyScale"]
        self.pose_diff_penalty_scale = r_config["poseDiffPenaltyScale"]
        self.torque_penalty_scale = r_config["torquePenaltyScale"]
        self.work_penalty_scale = r_config["workPenaltyScale"]

    def _update_priv_buf(self, env_id, name, value, lower=None, upper=None):
        s, e = self.priv_info_dict[name]
        if getattr(self, f"enable_priv_{name}"):
            if isinstance(value, list):
                value = torch.tensor(value, dtype=torch.float, device=self.device)
            # a flat (N,) tensor (one scalar per env, e.g. obj_scale/obj_mass/
            # obj_friction) doesn't broadcast into a width-1 `priv_info_buf[:, s:e]`
            # slice on its own -- needs an explicit trailing dim to become (N, 1).
            if torch.is_tensor(value) and value.dim() == 1 and (e - s) == 1:
                value = value.unsqueeze(-1)
            if lower is not None and upper is not None:
                value = (2.0 * value - upper - lower) / (upper - lower)
            self.priv_info_buf[env_id, s:e] = value
        else:
            self.priv_info_buf[env_id, s:e] = 0

    def _setup_object_info(self, o_config):
        self.object_type = o_config["type"]
        raw_prob = o_config["sampleProb"]
        assert sum(raw_prob) == 1

        primitive_list = self.object_type.split("+")
        self.object_type_prob = []
        self.object_type_list = []
        self.object_shape_specs = {"simple_tennis_ball": {"kind": "sphere", "radius": 0.04}}

        for p_id, prim in enumerate(primitive_list):
            for shape in ("cuboid", "cylinder", "sphere"):
                if shape in prim:
                    subset_name = self.object_type.split("_")[-1]
                    files = sorted(glob(os.path.join(REPO_ROOT, f"assets/{shape}/{subset_name}/*.urdf")))
                    names = [f"{shape}_{i}" for i in range(len(files))]
                    self.object_type_list += names
                    for i, f in enumerate(files):
                        self.object_shape_specs[f"{shape}_{i}"] = _parse_primitive_geometry(f)
                    self.object_type_prob += [raw_prob[p_id] / len(names) for _ in names]
                    break
            else:
                # mesh-based object sets: flat `assets/{ycb,dextouch}/*.urdf`, one file
                # per object (no per-subset subdirectory like the primitives have).
                # `type: "ycb"` (or `"dextouch"`) pulls in the whole set; naming one
                # object by its urdf stem -- e.g. `type: "ycb_006_mustard_bottle"` or
                # `"dextouch_hourglass"` -- restricts to just that object. Either form
                # can be mixed with the other entries via "+", e.g.
                # `"ycb_006_mustard_bottle+dextouch_hourglass+cuboid_default"`.
                for mesh_set in ("ycb", "dextouch"):
                    prefix = f"{mesh_set}_"
                    if prim != mesh_set and not prim.startswith(prefix):
                        continue
                    if prim == mesh_set:
                        files = sorted(
                            f
                            for f in glob(os.path.join(REPO_ROOT, f"assets/{mesh_set}/*.urdf"))
                            if not os.path.basename(f).startswith("_")
                        )
                    else:
                        object_name = prim[len(prefix) :]
                        object_file = os.path.join(REPO_ROOT, f"assets/{mesh_set}/{object_name}.urdf")
                        if not os.path.isfile(object_file):
                            raise FileNotFoundError(
                                f"object.type entry {prim!r}: no such {mesh_set} object -- expected "
                                f"{object_file} to exist"
                            )
                        files = [object_file]
                    # keyed by urdf stem (not a running index) so multiple single-object
                    # entries from the same mesh_set don't collide with each other.
                    names = [f"{mesh_set}_{os.path.splitext(os.path.basename(f))[0]}" for f in files]
                    self.object_type_list += names
                    for name, f in zip(names, files):
                        self.object_shape_specs[name] = _parse_mesh_geometry(f)
                        self.object_shape_specs[name]["force_opaque"] = mesh_set == "ycb"
                    self.object_type_prob += [raw_prob[p_id] / len(names) for _ in names]
                    break
                else:
                    self.object_type_list += [prim]
                    self.object_type_prob += [raw_prob[p_id]]

        assert len(self.object_type_list) == len(self.object_type_prob)


def quat_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """Direct port of `quat_to_axis_angle` from the original allegro_hand_hora.py.

    That version indexed [..., :3] for the vector part and [..., 3:] for the real part,
    matching IsaacGym's (x, y, z, w) quaternion convention. IsaacLab's `quat_mul`/
    `quat_conjugate` return (w, x, y, z) instead, so the indexing here is [..., 1:4]
    (vector) / [..., 0:1] (real) -- same algebra, different component order.
    """
    norms = torch.norm(quaternions[..., 1:4], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., 0:1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    return quaternions[..., 1:4] / sin_half_angles_over_angles
