"""DIGIT rotation with privileged contact forces and camera-free pad coverage."""

import math
from pathlib import Path
import torch

from isaaclab.sensors import ContactSensor, ContactSensorCfg

from .allegro_hand_hora_env import AllegroHandHoraEnv, REPO_ROOT
from .contact_coverage import ContactCoverage, sample_pad_surface


class AllegroHandContactHoraEnv(AllegroHandHoraEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        env_cfg = cfg.hora_cfg
        self.fingertip_link_names = env_cfg["asset"]["fingertipLinkNames"]
        if len(self.fingertip_link_names) != 4 or not all(
            name.endswith("_elastomer") for name in self.fingertip_link_names
        ):
            raise ValueError("Contact Hora requires four fingertip elastomer links")
        if env_cfg["hora"]["privInfoDim"] != 25:
            raise ValueError("Contact Hora requires 9 object + 12 force + 4 coverage privileged observations")
        self.contact_force_threshold = float(env_cfg["contact"]["forceThreshold"])
        self.contact_reward_scale = float(env_cfg["reward"]["fingertipContactRewardScale"])
        if self.contact_force_threshold < 0 or self.contact_reward_scale < 0:
            raise ValueError("Contact threshold and reward scale must be non-negative")
        coverage_cfg = env_cfg["contact"]["coverage"]
        self.coverage_tolerance = float(coverage_cfg["distanceTolerance"])
        self.coverage_max_depth = float(coverage_cfg["maxPenetrationDepth"])
        self.coverage_reward_scale = float(env_cfg["reward"]["fingertipAreaRewardScale"])
        self.coverage_penalty_scale = float(env_cfg["reward"]["fingertipPenetrationPenaltyScale"])
        resolution = int(coverage_cfg["gridResolution"])
        margin = float(coverage_cfg["surfaceMargin"])
        values = (self.coverage_tolerance, self.coverage_max_depth, self.coverage_reward_scale,
                  self.coverage_penalty_scale, margin)
        if not all(math.isfinite(v) and v >= 0 for v in values) or self.coverage_max_depth == 0 or resolution < 2:
            raise ValueError("Coverage settings must be finite/non-negative, with positive max depth and grid >= 2")
        super().__init__(cfg, render_mode, **kwargs)
        self._coverage_body_ids, _ = self.hand.find_bodies(self.fingertip_link_names, preserve_order=True)
        points, weights = sample_pad_surface(
            Path(REPO_ROOT) / env_cfg["asset"]["handAsset"], self.fingertip_link_names, resolution, margin,
        )
        self._coverage = ContactCoverage(
            points, weights, self.object_shape_specs, self._object_shape_names, self._object_scales, self.device,
            mesh_grid_resolution=int(coverage_cfg["meshSdfResolution"]),
        )

    def _setup_scene(self):
        super()._setup_scene()
        # Filtering supports one sensor body to many targets: use one per pad.
        self.fingertip_contact_sensors = []
        for i, link_name in enumerate(self.fingertip_link_names):
            sensor = ContactSensor(ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/Robot/{link_name}",
                filter_prim_paths_expr=["/World/envs/env_.*/Object"],
                update_period=0.0,
            ))
            self.scene.sensors[f"fingertip_contact_{i}"] = sensor
            self.fingertip_contact_sensors.append(sensor)

    def _fingertip_object_forces(self):
        """(env, fingertip, xyz) normal force vectors in world frame, in N.

        Object filtering excludes contacts with the hand and ground. IsaacLab's
        force_matrix_w reports normal forces, excluding tangential friction.
        """
        return torch.stack([
            sensor.data.force_matrix_w[:, 0].sum(dim=1)
            for sensor in self.fingertip_contact_sensors
        ], dim=1)

    def _get_observations(self):
        obs = super()._get_observations()
        # Keep policy observations and proprioceptive history unchanged. Stage 2
        # uses these contact features only for its privileged teacher's adaptation target.
        self.priv_info_buf[:, 9:21] = self._fingertip_object_forces().flatten(start_dim=1)
        self.priv_info_buf[:, 21:25] = self._fingertip_object_coverage()[0]
        return obs

    def _fingertip_object_coverage(self):
        return self._coverage.compute(
            self.hand.data.body_link_pose_w[:, self._coverage_body_ids],
            self.object.data.root_link_pose_w,
            self.coverage_tolerance, self.coverage_max_depth,
        )

    def _get_rewards(self):
        reward = super()._get_rewards()
        forces = self._fingertip_object_forces()
        contact_count = (forces.norm(dim=-1) > self.contact_force_threshold).sum(dim=-1).float()
        contact_reward = self.contact_reward_scale * contact_count
        self.extras["fingertip_contact_count"] = contact_count.mean()
        self.extras["fingertip_contact_reward"] = contact_reward.mean()
        coverage, excess = self._fingertip_object_coverage()
        area_reward = self.coverage_reward_scale * coverage.sum(-1)
        penetration_penalty = self.coverage_penalty_scale * excess.sum(-1)
        self.extras["fingertip_coverage"] = coverage.mean()
        for i, name in enumerate(("index", "middle", "ring", "thumb")):
            self.extras[f"fingertip_coverage_{name}"] = coverage[:, i].mean()
        self.extras["fingertip_area_reward"] = area_reward.mean()
        self.extras["fingertip_penetration_penalty"] = penetration_penalty.mean()
        return reward + contact_reward + area_reward - penetration_penalty
