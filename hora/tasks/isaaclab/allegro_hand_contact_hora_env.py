"""DIGIT rotation with privileged normal and tangential contact forces."""

import math
import torch

from isaaclab.sensors import ContactSensor, ContactSensorCfg

from .allegro_hand_hora_env import AllegroHandHoraEnv, quat_to_axis_angle
from .antipodal_grasp import antipodal_grasp_penalty
from .grasp_com import grasp_com_penalty
from .grasp_quality import grasp_quality, shape_grasp_quality
from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul


class AllegroHandContactHoraEnv(AllegroHandHoraEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        env_cfg = cfg.hora_cfg
        self.fingertip_link_names = env_cfg["asset"]["fingertipLinkNames"]
        if len(self.fingertip_link_names) != 4 or not all(
            name.endswith("_elastomer") for name in self.fingertip_link_names
        ):
            raise ValueError("Contact Hora requires four fingertip elastomer links")
        self.contact_force_max = float(env_cfg["contact"]["forceMax"])
        self.min_contact_force = float(env_cfg["contact"].get("minContactForce", 0.01))
        self._setup_contact_priv_info(env_cfg)
        self.contact_reward_scale = float(env_cfg["reward"]["fingertipContactRewardScale"])
        self.friction_force_max = float(env_cfg["contact"]["frictionForceMax"])
        self.friction_reward_scale = float(env_cfg["reward"]["fingertipFrictionRewardScale"])
        self.grasp_quality_reward_scale = float(env_cfg["reward"].get("graspQualityRewardScale", 0.0))
        self.antipodal_penalty_scale = float(env_cfg["reward"].get("antipodalPenaltyScale", 0.0))
        if not math.isfinite(self.antipodal_penalty_scale) or self.antipodal_penalty_scale > 0:
            raise ValueError("antipodalPenaltyScale must be finite/non-positive")
        antipodal_cfg = env_cfg.get("antipodal", {})
        angle_tolerance = float(antipodal_cfg.get("angleToleranceDeg", 10.0))
        self.antipodal_min_contact_force = float(antipodal_cfg.get("minContactForce", 0.01))
        if not math.isfinite(angle_tolerance) or not 0 < angle_tolerance < 90:
            raise ValueError("antipodal angleToleranceDeg must be finite and in (0, 90)")
        if not math.isfinite(self.antipodal_min_contact_force) or self.antipodal_min_contact_force < 0:
            raise ValueError("antipodal minContactForce must be finite/non-negative")
        self.antipodal_cos_tolerance = math.cos(math.radians(angle_tolerance))
        self.grasp_com_penalty_scale = float(env_cfg["reward"].get("graspComPenaltyScale", 0.0))
        if not math.isfinite(self.grasp_com_penalty_scale) or self.grasp_com_penalty_scale > 0:
            raise ValueError("graspComPenaltyScale must be finite/non-positive")
        grasp_com_cfg = env_cfg.get("graspCom", {})
        self.grasp_com_projected = grasp_com_cfg.get("projected", True)
        self.grasp_com_object_radius = float(grasp_com_cfg.get("objectRadius", 0.04))
        if not isinstance(self.grasp_com_projected, bool):
            raise ValueError("graspCom projected must be a boolean")
        if not math.isfinite(self.grasp_com_object_radius) or self.grasp_com_object_radius <= 0:
            raise ValueError("graspCom objectRadius must be finite/positive")
        self.fall_penalty_scale = float(env_cfg["reward"].get("fallPenaltyScale", 0.0))
        if not math.isfinite(self.fall_penalty_scale) or self.fall_penalty_scale > 0:
            raise ValueError("fallPenaltyScale must be finite/non-positive")
        gq_cfg = env_cfg.get("graspQuality", {})
        self.grasp_quality_epsilon = float(gq_cfg.get("epsilon", 1e-4))
        self.grasp_quality_reward_max = float(gq_cfg.get("rewardMax", 0.5))
        self.grasp_quality_target_magnitude = float(gq_cfg.get("targetMagnitude", 0.1))
        self.grasp_quality_ema_decay = float(gq_cfg.get("emaDecay", 0.97))
        gq_values = (self.grasp_quality_reward_scale, self.grasp_quality_epsilon,
                     self.grasp_quality_reward_max, self.grasp_quality_target_magnitude)
        if not all(math.isfinite(v) and v >= 0 for v in gq_values):
            raise ValueError("Grasp-quality settings must be finite/non-negative")
        if self.grasp_quality_reward_max == 0 or self.grasp_quality_target_magnitude == 0:
            raise ValueError("Grasp-quality rewardMax and targetMagnitude must be positive")
        if not 0 <= self.grasp_quality_ema_decay < 1:
            raise ValueError("Grasp-quality emaDecay must be in [0, 1)")
        self.finger_weights = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float32)
        values = (self.contact_force_max, self.min_contact_force,
                  self.contact_reward_scale, self.friction_reward_scale)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Contact settings must be finite/non-negative")
        if self.contact_force_max == 0:
            raise ValueError("Contact forceMax must be positive")
        super().__init__(cfg, render_mode, **kwargs)
        self.fingertip_body_ids = [self.hand.body_names.index(name) for name in self.fingertip_link_names]
        self.grasp_quality_magnitude_ema = torch.zeros((), device=self.device)
        if self.grasp_com_penalty_scale < 0:
            # Scale randomization happens at startup and is fixed across resets.
            self.grasp_com_object_radii = self.grasp_com_object_radius * self._object_scales

    def _setup_scene(self):
        super()._setup_scene()
        self.track_contact_points = (
            self.grasp_quality_reward_scale > 0
            or self.antipodal_penalty_scale < 0
            or self.grasp_com_penalty_scale < 0
        )
        # Filtering supports one sensor body to many targets: use one per pad.
        self.fingertip_contact_sensors = []
        for i, link_name in enumerate(self.fingertip_link_names):
            sensor = ContactSensor(ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/Robot/{link_name}",
                filter_prim_paths_expr=["/World/envs/env_.*/Object"],
                update_period=0.0,
                track_friction_forces=True,
                track_contact_points=self.track_contact_points,
                max_contact_data_count_per_prim=16,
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

    def _setup_contact_priv_info(self, env_cfg):
        """Select the layouts defined in outputs/evaluation/analysis/obs_variants.md."""
        # (dimension, binary threshold or None for raw forces, distance source)
        variants = {
            "obs0_17": (17, 0.01, "body_pos_w"),
            "obs1_17": (17, None, "body_com_pos_w"),
            "obs2_17": (17, 0.1, "body_com_pos_w"),
            "obs3_17": (17, None, "body_pos_w"),
            "obs4_17": (17, 0.1, "body_pos_w"),
            "obs_21": (21, None, None),
        }
        variant = env_cfg.get("privInfo", {}).get("contactVariant")
        self.priv_contact_threshold = self.min_contact_force
        self.priv_distance_source = "body_pos_w"
        if variant is None:
            # Older configs select their layout solely through privInfoDim.
            return
        if not isinstance(variant, str) or variant not in variants:
            raise ValueError(
                "privInfo.contactVariant must be null or one of: " + ", ".join(variants)
            )
        dimension, threshold, distance_source = variants[variant]
        if env_cfg["hora"]["privInfoDim"] != dimension:
            raise ValueError(
                f"privInfo.contactVariant={variant} requires hora.privInfoDim={dimension}"
            )
        self.priv_contact_threshold = threshold
        self.priv_distance_source = distance_source

    def _get_observations(self):
        obs = super()._get_observations()
        # Keep policy observations and proprioceptive history unchanged. Stage 2
        # uses these contact features only for its privileged teacher's adaptation target.
        # Populate only the configured features: object-only (9), distances (13),
        # contact features and distances (17), normal forces (21), or normal
        # forces plus friction (25).
        if self.priv_info_buf.shape[1] == 13:
            # Distances in meters from the object root to the elastomer centers.
            fingertip_pos_w = self.hand.data.body_com_pos_w[:, self.fingertip_body_ids]
            self.priv_info_buf[:, 9:13] = (
                fingertip_pos_w - self.object.data.root_pos_w[:, None]
            ).norm(dim=-1)
        if self.priv_info_buf.shape[1] == 17:
            contact = self._fingertip_object_forces().norm(dim=-1)
            if self.priv_contact_threshold is not None:
                contact = contact > self.priv_contact_threshold
            self.priv_info_buf[:, 9:13] = contact.to(self.priv_info_buf.dtype)
            # Distances remain available even for pads without contact.
            fingertip_pos_w = getattr(self.hand.data, self.priv_distance_source)[:, self.fingertip_body_ids]
            self.priv_info_buf[:, 13:17] = (
                fingertip_pos_w - self.object.data.root_pos_w[:, None]
            ).norm(dim=-1)
        if self.priv_info_buf.shape[1] >= 21:
            self.priv_info_buf[:, 9:21] = self._fingertip_object_forces().flatten(start_dim=1)
        if self.priv_info_buf.shape[1] >= 25:
            self.priv_info_buf[:, 21:25] = self._fingertip_object_friction_forces().norm(dim=-1)
        return obs

    def _fingertip_object_friction_forces(self):
        """(env, fingertip, xyz) object-filtered tangential force vectors in N."""
        # Some IsaacLab versions report NaN for pairs without contact.
        return torch.stack([
            sensor.data.friction_forces_w[:, 0].nan_to_num(nan=0.0).sum(dim=1)
            for sensor in self.fingertip_contact_sensors
        ], dim=1)

    def _get_rewards(self):
        reward = super()._get_rewards()

        # compute rotation direction
        angdiff = quat_to_axis_angle(quat_mul(self.object_rot, quat_conjugate(self.object_rot_prev)))
        object_angvel = angdiff / (self.control_freq_inv * self.physics_dt)
        vec_dot = (object_angvel * self.rot_axis_buf).sum(-1)
        rot_mask = torch.clip(vec_dot, max=self.angvel_clip_max, min=self.angvel_clip_min)

        contact_forces = self._fingertip_object_forces()
        # Each pad contributes continuously from zero to one, saturating at forceMax.
        contact_score = contact_forces.norm(dim=-1).clamp(0.0, self.contact_force_max) * self.finger_weights.to(contact_forces.device)
        contact_reward = self.contact_reward_scale * rot_mask * contact_score.sum(dim=-1)
        self.extras["fingertip_contact_score"] = contact_score.mean()
        self.extras["fingertip_contact_reward"] = contact_reward.mean()
        friction_forces = self._fingertip_object_friction_forces()
        friction_score = friction_forces.norm(dim=-1).clamp(0.0, self.friction_force_max) * self.finger_weights.to(friction_forces.device)
        friction_reward = self.friction_reward_scale * rot_mask * friction_score.sum(dim=-1)
        self.extras["fingertip_friction_force"] = friction_score.mean()
        for i, name in enumerate(("index", "middle", "ring", "thumb")):
            self.extras[f"fingertip_friction_force_{name}"] = friction_score[:, i].mean()
        self.extras["fingertip_friction_reward"] = friction_reward.mean()

        reward = reward + contact_reward + friction_reward
        if self.track_contact_points:
            # One average per pad/object pair, NaN when the pad has no contact.
            positions_w = torch.stack([
                sensor.data.contact_pos_w[:, 0, 0]
                for sensor in self.fingertip_contact_sensors
            ], dim=1)
            if self.grasp_quality_reward_scale > 0:
                reward = reward + self._grasp_quality_reward(positions_w)
            if self.antipodal_penalty_scale < 0:
                reward = reward + self._antipodal_penalty(positions_w, contact_forces)
            if self.grasp_com_penalty_scale < 0:
                reward = reward + self._grasp_com_penalty(positions_w)
        # Match the base environment's fall termination; timeouts alone incur no penalty.
        fell = self.object_pos[:, -1] < self.reset_z_threshold
        self.extras["object_fell"] = fell.float().mean()
        fall_penalty = self.fall_penalty_scale * fell.to(dtype=reward.dtype)
        self.extras["fall_penalty"] = fall_penalty.mean()
        reward = reward + fall_penalty
        return reward

    def _antipodal_penalty(self, positions_w, contact_forces):
        cost, pairs_satisfied = antipodal_grasp_penalty(
            positions_w, contact_forces, self.antipodal_cos_tolerance,
            self.antipodal_min_contact_force,
        )
        penalty = self.antipodal_penalty_scale * cost
        self.extras["antipodal_penalty"] = penalty.mean()
        self.extras["antipodal_satisfied"] = pairs_satisfied.any(dim=-1).float().mean()
        for i, pair_name in enumerate(("thumb_middle", "index_ring")):
            self.extras[f"antipodal_satisfied_{pair_name}"] = pairs_satisfied[:, i].float().mean()
        return penalty

    def _grasp_com_penalty(self, positions_w):
        cost, valid = grasp_com_penalty(
            positions_w, self.object.data.root_com_pos_w,
            self.grasp_com_object_radii, projected=self.grasp_com_projected,
        )
        penalty = self.grasp_com_penalty_scale * cost
        self.extras["grasp_com_penalty"] = penalty.mean()
        self.extras["grasp_com_valid"] = valid.float().mean()
        self.extras["grasp_com_satisfied"] = (valid & (cost == 0.0)).float().mean()
        return penalty

    def _grasp_quality_reward(self, positions_w):
        active = torch.isfinite(positions_w).all(dim=-1)
        relative_w = torch.where(
            active.unsqueeze(-1), positions_w - self.object.data.root_com_pos_w[:, None], 0.0
        )
        hand_quat = self.hand.data.root_quat_w[:, None].expand(-1, 4, -1)
        relative_h = quat_apply_inverse(hand_quat, relative_w)
        quality = grasp_quality(relative_h, active)
        shaped, self.grasp_quality_magnitude_ema, scale = shape_grasp_quality(
            quality, self.grasp_quality_magnitude_ema,
            self.grasp_quality_epsilon, self.grasp_quality_reward_max,
            self.grasp_quality_target_magnitude, self.grasp_quality_ema_decay,
        )
        reward = self.grasp_quality_reward_scale * shaped
        self.extras["grasp_quality"] = quality.mean()
        self.extras["grasp_quality_reward"] = reward.mean()
        self.extras["grasp_quality_scale"] = scale
        self.extras["grasp_quality_magnitude_ema"] = self.grasp_quality_magnitude_ema
        self.extras["grasp_quality_contact_count"] = active.float().sum(dim=-1).mean()
        return reward
