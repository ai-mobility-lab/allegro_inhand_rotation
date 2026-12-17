#!/usr/bin/env python3
# Copyright (c) 2025 Wonik Robotics
#
# This software is licensed under the MIT License.
# See the LICENSE file in the project root for full license text.

import time

import numpy as np
import torch

# Single hand, with joint mapping selected from the configured hand asset.
from hora.algo.deploy.robots.allegro_ros2 import start_allegro_io, stop_allegro_io

from hora.algo.models.models import ActorCritic
from hora.algo.models.running_mean_std import RunningMeanStd
from hora.algo.deploy.grasp_pose import GraspPoseSource
from hora.algo.deploy.interactive import DeploymentHand, InteractiveDeployment


# =========================================================
# Conversion/rearrangement utility
# =========================================================

def _action_hora2allegro(actions, side="right"):
    # Finger-major simulation order: joint_0..3, joint_12..15, joint_4..7, joint_8..11.
    # On the LEFT hand, joint_0..3 are the physical ring finger and joint_8..11
    # are the physical index finger (confirmed by their URDF origins and axes).
    # Output is physical index, middle, ring, thumb for either hand.
    fingers = {"right": (0, 2, 3, 1), "left": (3, 2, 0, 1)}[side]
    indices = [4 * finger + joint for finger in fingers for joint in range(4)]
    values = actions.reshape(-1) if isinstance(actions, torch.Tensor) else np.asarray(actions).reshape(-1)
    return values[indices]


def _obs_allegro2hora(o, side="right"):
    # allegro: index - middle - ring - thumb
    # simulation finger-major: index/thumb/middle/ring (right), ring/thumb/middle/index (left)
    fingers = {"right": (0, 3, 1, 2), "left": (2, 3, 1, 0)}[side]
    return np.concatenate([o[4 * finger:4 * finger + 4] for finger in fingers]).astype(np.float64)


def _configured_hand_side(config):
    side = config.get("deployment", {}).get("hand_side")
    if side is None:
        task = config["task"]
        asset = task["env"].get("asset", {}).get("handAsset", "")
        side = "left" if "left" in str(asset).lower() or str(task.get("name", "")).startswith("Left") else "right"
    if side not in ("left", "right"):
        raise ValueError("deployment.hand_side must be left, right, or null (infer from task)")
    return side


def _reorder_imrt2timr(imrt):
    # [ROS1] index-middle-ring-thumb → [ROS2] thumb-index-middle-ring
    return np.concatenate([imrt[12:16], imrt[0:12]]).astype(np.float64)


def _reorder_timr2imrt(timr):
    # [ROS2] thumb-index-middle-ring → [ROS1] index-middle-ring-thumb
    return np.concatenate([timr[4:16], timr[0:4]]).astype(np.float64)


# The policy (trained via hora/tasks/isaaclab/allegro_hand_hora_env.py) acts and
# observes in IsaacLab's DOF order, not the "hora order" (index, thumb, middle, ring
# blocks of 4) used everywhere else in this file -- IsaacLab's URDF->USD import
# reorders the Allegro asset's DOF layout to joint-rank-major (each finger's Nth joint
# grouped together) instead of IsaacGym's finger-major layout. See
# hora/tasks/isaaclab/allegro_hand_grasp_env.py's CANONICAL_POSE comment for the
# joint-name derivation of this permutation. It's a 4x4 transpose, hence self-inverse:
# the same index array converts sim-order<->hora-order in either direction.
_HORA_SIM_PERM = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]


def _hora_sim_swap(x):
    return x[..., _HORA_SIM_PERM]


# =========================================================
# Control agent (Timer-based)
# =========================================================

class HardwarePlayer:
    def __init__(self, hz: float = 20.0, device: str = "cuda", config=None):
        self.config = config
        self.pose_source = GraspPoseSource(config)
        self.side = _configured_hand_side(config)
        torch.set_grad_enabled(False)
        self.hz = float(hz)
        self.device = device

        # Match the saved training architecture, including the teacher encoder
        # retained in full stage-2 checkpoints (unused during policy inference).
        env = config["task"]["env"]
        train = config.get("train", {})
        network, ppo = train.get("network", {}), train.get("ppo", {})
        dimensions = (env.get("numObservations", 96), env.get("numActions", 16),
                      env.get("hora", {}).get("propHistoryLen", 30))
        if dimensions != (96, 16, 30):
            raise ValueError("Hardware deployment requires numObservations=96, numActions=16, "
                             f"and propHistoryLen=30; snapshot specifies {dimensions}")
        if ppo.get("priv_info", True) and network.get("priv_mlp", {}).get("units", [256, 128, 8])[-1] != 8:
            raise ValueError("Stage-2 adaptation requires an 8-dimensional privileged embedding")

        # model / rms
        obs_shape = (96,)
        net_config = {
            "actions_num": 16,
            "input_shape": obs_shape,
            "actor_units": list(network.get("mlp", {}).get("units", [512, 256, 128])),
            "priv_mlp_units": list(network.get("priv_mlp", {}).get("units", [256, 128, 8])),
            "priv_info": ppo.get("priv_info", True),
            "proprio_adapt": True,
            "priv_info_dim": ppo.get("priv_info_dim", 9),
        }
        self.model = ActorCritic(net_config).to(self.device).eval()
        self.running_mean_std = RunningMeanStd(obs_shape).to(self.device).eval()
        self.sa_mean_std = RunningMeanStd((30, 32)).to(self.device).eval()

        # buffers
        self.obs_buf = torch.zeros((1, 96), dtype=torch.float32, device=self.device)
        self.proprio_hist_buf = torch.zeros((1, 30, 32), dtype=torch.float32, device=self.device)

        # limits
        self.allegro_dof_lower = torch.tensor([
            -0.4700, -0.1960, -0.1740, -0.2270,   # Index
             0.2630, -0.1050, -0.1890, -0.1620,   # Thumb
            -0.4700, -0.1960, -0.1740, -0.2270,   # Middle
            -0.4700, -0.1960, -0.1740, -0.2270,   # Ring
        ], dtype=torch.float32, device=self.device)
        self.allegro_dof_upper = torch.tensor([
             0.4700, 1.6100, 1.7090, 1.6180,      # Index
             1.3960, 1.1630, 1.6440, 1.7190,      # Thumb
             0.4700, 1.6100, 1.7090, 1.6180,      # Middle
             0.4700, 1.6100, 1.7090, 1.6180,      # Ring
        ], dtype=torch.float32, device=self.device)

        # state
        self.action_scale = 1.0 / 24.0
        self.prev_target = torch.zeros((1, 16), dtype=torch.float32, device=self.device)
        self.cur_target  = torch.zeros((1, 16), dtype=torch.float32, device=self.device)
        self._last_obs_q = None
        self._skipped = 0
        self._last_step_t = None

        # ros
        self.timer = None
        self.allegro = None

    # ---------- utils ----------
    @staticmethod
    def _unscale(x, lower, upper):
        return (2.0 * x - upper - lower) / (upper - lower)

    def _pre_physics_step(self, action):
        target = self.prev_target + self.action_scale * action
        self.cur_target = torch.clamp(target, min=self.allegro_dof_lower, max=self.allegro_dof_upper)
        self.prev_target = self.cur_target

    def _post_physics_step(self, obses):
        # 1) Normalize current observation (obses: (16,) or (1,16) tensor on self.device)
        #    Ensure the result is (1,16)
        cur_obs = self._unscale(
            obses.view(-1), self.allegro_dof_lower, self.allegro_dof_upper
        ).view(1, 16)

        # Buffers below feed the model directly, so they must be in sim order.
        cur_obs_sim = _hora_sim_swap(cur_obs)
        cur_target_sim = _hora_sim_swap(self.cur_target)

        # 2) Roll obs_buf (96 = 32*3)
        #    [0:64] <- [32:96],  [64:80] <- cur_obs,  [80:96] <- cur_target
        #    ⚠️ To prevent overlap: first clone() the source part to store it temporarily
        src64 = self.obs_buf[:, 32:96].clone()     # (1,64)
        self.obs_buf[:, 0:64] = src64              # Pull to the front 64 cells
        self.obs_buf[:, 64:80] = cur_obs_sim       # Current observation (normalized)
        self.obs_buf[:, 80:96] = cur_target_sim    # Latest target (rad)

        # 3) Roll proprio_hist_buf (T=30)
        #    [:, 0:-1, :] <- [:, 1:, :];  at the last step [cur_obs | cur_target]
        #    ⚠️ To prevent overlap within the same tensor: clone() the source
        src_hist = self.proprio_hist_buf[:, 1:, :].clone()  # (1,29,32)
        self.proprio_hist_buf[:, 0:-1, :] = src_hist
        self.proprio_hist_buf[:, -1, :16] = cur_obs_sim
        self.proprio_hist_buf[:, -1, 16:32] = cur_target_sim

    # ---------- timer callback ----------
    @torch.inference_mode()
    def _control_step(self):
        t0 = time.perf_counter()

        # 1) norm
        obs_norm = self.running_mean_std(self.obs_buf)

        # 2) inference
        input_dict = {
            "obs": obs_norm,
            "proprio_hist": self.sa_mean_std(self.proprio_hist_buf),
        }
        action = torch.clamp(self.model.act_inference(input_dict), -1.0, 1.0)

        # 3) update target (model outputs sim order; the rest of this class works in
        #    hora order, same as `allegro_dof_lower/upper` and the sampled initial pose)
        action_hora = _hora_sim_swap(action)
        self._pre_physics_step(action_hora)

        # 4) publish command (convert when sending to CPU only)
        cmd = self.cur_target.detach().to("cpu").numpy()[0]
        ros1 = _action_hora2allegro(cmd, self.side)
        ros2 = _reorder_imrt2timr(ros1)
        self.allegro.command_joint_position(ros2)

        # 5) non-blocking obs update (use last valid observation on drop)
        q_pos = self.allegro.poll_joint_position(wait=False, timeout=0.0)
        if q_pos is not None:
            ros1_q = _reorder_timr2imrt(q_pos)
            hora_q = _obs_allegro2hora(ros1_q, self.side)
            obs_q = torch.from_numpy(hora_q.astype(np.float32)).to(self.device)
            self._last_obs_q = obs_q
        else:
            obs_q = self._last_obs_q
            self._skipped += 1

        if obs_q is not None:
            self._post_physics_step(obs_q)

        # 6) light jitter log
        if self._last_step_t is None:
            self._last_step_t = t0
        else:
            dt = t0 - self._last_step_t
            self._last_step_t = t0
            # Print only once every 5 seconds
            if int(time.time()) % 5 == 0:
                hz_est = 1.0 / max(dt, 1e-6)
                print(f"[timer] {hz_est:.2f} Hz, skipped={self._skipped}")

    # ---------- deploy ----------
    def deploy(self):
        print(f"Single-hand deployment: {self.side} hand joint mapping.")
        self.allegro = start_allegro_io(side=self.side)
        try:
            hand = DeploymentHand(
                self, self.allegro, self.pose_source,
                lambda q: _obs_allegro2hora(_reorder_timr2imrt(q), self.side),
                lambda q: _reorder_imrt2timr(_action_hora2allegro(q, self.side)),
                lambda q: _obs_allegro2hora(q, self.side),
            )
            InteractiveDeployment(
                self, [hand], self.config.get("deployment", {}).get("reset_seconds", 4.0),
            ).run()
        finally:
            stop_allegro_io(self.allegro)
            print("Deployment stopped.")

    # ---------- checkpoint ----------
    def restore(self, fn):
        ckpt = torch.load(fn, map_location=self.device)
        self.running_mean_std.load_state_dict(ckpt["running_mean_std"])
        self.model.load_state_dict(ckpt["model"])
        self.sa_mean_std.load_state_dict(ckpt["sa_mean_std"])


# =========================================================
# Execution example
# =========================================================
if __name__ == "__main__":
    raise SystemExit("Launch with python run.py task=<task> checkpoint=<checkpoint.pth>")
