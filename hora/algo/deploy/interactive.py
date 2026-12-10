"""Terminal controls shared by single- and two-hand deployment."""

import math
import os
import select
import sys
import threading
import time

import numpy as np
import torch

from hora.algo.deploy.grasp_pose import HORA_SIM_PERM


class DeploymentHand:
    """Bind one player's policy buffers to its ROS I/O and joint conversions."""

    def __init__(self, player, io, source, from_ros, to_ros, from_allegro, suffix=""):
        self.player, self.io, self.source = player, io, source
        self.from_ros, self.to_ros, self.from_allegro = from_ros, to_ros, from_allegro
        self.suffix = suffix

    def get(self, name):
        return getattr(self.player, name + self.suffix)

    def set(self, name, value):
        setattr(self.player, name + self.suffix, value)

    def observe(self):
        q = self.io.poll_joint_position(wait=False, timeout=0.0)
        if q is None:
            return None
        q = np.asarray(q)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Expected 16 finite joint positions from ROS")
        obs = torch.as_tensor(self.from_ros(q), dtype=torch.float32, device=self.player.device)
        self.set("_last_obs_q", obs)
        return obs

    def target(self, pose):
        target = torch.as_tensor(pose, dtype=torch.float32, device=self.player.device).view(1, 16)
        target = torch.clamp(target, self.player.allegro_dof_lower, self.player.allegro_dof_upper)
        self.set("prev_target", target.clone())
        self.set("cur_target", target.clone())

    def hold(self):
        self.io.command_joint_position(self.to_ros(self.get("cur_target").detach().cpu().numpy()[0]))

    def initialize_history(self):
        obs = self.observe()
        if obs is None:
            raise RuntimeError("Cannot initialize policy history without a joint state")
        normalized = self.player._unscale(
            obs, self.player.allegro_dof_lower, self.player.allegro_dof_upper
        )[HORA_SIM_PERM]
        target = self.get("cur_target")[:, HORA_SIM_PERM]
        frame = torch.cat((normalized.view(1, 16), target), dim=1)
        self.get("obs_buf")[:] = frame.repeat(1, 3)
        self.get("proprio_hist_buf")[:] = frame.unsqueeze(1)
        self.set("_skipped", 0)


class InteractiveDeployment:
    HELP = "Enter/start/resume: rotate | stop/pause: hold | reset: new grasp | quit: exit (then Enter)"

    def __init__(self, player, hands, reset_seconds=4.0):
        self.player, self.hands = player, hands
        if not math.isfinite(player.hz) or player.hz <= 0:
            raise ValueError("Deployment frequency must be finite and positive")
        if not math.isfinite(reset_seconds) or reset_seconds <= 0:
            raise ValueError("deployment.reset_seconds must be finite and positive")
        self.reset_steps = max(1, math.ceil(reset_seconds * player.hz))
        self.lock = threading.RLock()
        self.state = "paused"
        self.reset_pending = False
        self.error = None

    def reset(self):
        # Caller owns the lock: no policy callback can publish while targets change.
        self.state = "paused"
        poses = [hand.source.sample(hand.from_allegro) for hand in self.hands]
        observations = [hand.observe() for hand in self.hands]
        if any(obs is None for obs in observations):
            raise RuntimeError("Cannot reset: missing joint state")
        lower = self.player.allegro_dof_lower.cpu().numpy()
        upper = self.player.allegro_dof_upper.cpu().numpy()
        goals = [np.clip(pose, lower, upper) for pose in poses]
        if any(not np.allclose(pose, goal) for pose, goal in zip(poses, goals)):
            print("Initial grasp clipped to deployment joint limits.")
        # Command the full pose from the first setup tick, as in the original deployment.
        for hand, goal in zip(self.hands, goals):
            hand.target(goal)
        self.reset_step = 0
        self.reset_pending = True
        self.state = "resetting"
        print("Holding initial grasp for setup; rotation will wait for Enter/start/resume.")

    def command(self, command):
        command = command.strip().lower()
        with self.lock:
            if self.state == "closed":
                return False
            if command in ("quit", "exit", "q"):
                self.state = "closed"
                return False
            if command in ("stop", "pause", "s", "p"):
                self.state = "paused"
                self.player._last_step_t = None
                print("Stopped. Holding joint targets; resume to continue, reset for a new grasp.")
            elif command in ("", "start", "resume"):
                if self.state == "resetting":
                    print("Grasp is still initializing. Start rotation after the ready prompt.")
                elif self.state == "paused":
                    for hand in self.hands:
                        hand.initialize_history()
                    self.player._last_step_t = None
                    self.state = "resetting" if self.reset_pending else "running"
                    print("Resuming grasp initialization." if self.reset_pending else "Rotating.")
            elif command in ("reset", "r"):
                self.reset()
            else:
                print(self.HELP)
        return True

    @torch.inference_mode()
    def tick(self):
        with self.lock:
            if self.state == "closed":
                return
            try:
                if self.state == "running":
                    self.player._control_step()
                    return
                if self.state == "resetting":
                    self.reset_step += 1
                for hand in self.hands:
                    hand.hold()
                    hand.observe()
                if self.state == "resetting" and self.reset_step >= self.reset_steps:
                    for hand in self.hands:
                        hand.initialize_history()
                    self.reset_pending = False
                    self.state = "paused"
                    print("Initial grasp ready. Press Enter or type start/resume to rotate.")
            except Exception as exc:
                self.error = exc
                self.state = "closed"

    def run(self):
        try:
            # The background executor receives joint states; do not spin it from here.
            deadline = time.monotonic() + 5.0
            while True:
                observations = [hand.observe() for hand in self.hands]
                if all(obs is not None for obs in observations):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Failed to read initial joint state within 5 seconds")
                time.sleep(0.05)
            with self.lock:
                self.reset()
            self.player.timer = self.hands[0].io.create_timer(1.0 / self.player.hz, self.tick)
            print(self.HELP)
            pending = ""
            while self.state != "closed":
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not readable:
                    continue
                data = os.read(sys.stdin.fileno(), 4096)
                if not data:
                    print("Terminal input closed; exiting deployment.")
                    break
                pending += data.decode()
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if not self.command(line):
                        break
            if self.error is not None:
                raise RuntimeError("Deployment control failed") from self.error
        except KeyboardInterrupt:
            print("\nExiting deployment.")
        finally:
            self.close()

    def close(self):
        with self.lock:
            self.state = "closed"
            if self.player.timer is not None:
                try:
                    self.player.timer.cancel()
                except Exception as exc:
                    print(f"Failed to cancel deployment timer: {exc}")
            for hand in self.hands:
                try:
                    hand.io.go_safe()
                except Exception as exc:
                    print(f"Failed to command safe pose: {exc}")
