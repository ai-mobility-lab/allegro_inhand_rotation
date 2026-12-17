"""Optional DIGIT, RealSense and ROS adapters for the deployment GUI."""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from .conventions import FINGER_NAMES
from .realsense_process import RealSenseWorker
from .camera_settings import parse_resolution


class SensorWorker(threading.Thread):
    def __init__(self, bus, name, serial, resolution="QVGA"):
        super().__init__(daemon=True, name=f"capture-{name}")
        self.bus, self.source, self.serial = bus, name, serial
        self.stop_event = threading.Event()
        self.resolution = resolution

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.digit()
            except Exception as exc:
                self.bus.unavailable(self.source, f"not connected: {exc}")
            self.stop_event.wait(2.0)

    def digit(self):
        from digit_interface.digit import Digit
        sensor = Digit(self.serial, self.source)
        try:
            sensor.connect()
            sensor.set_resolution(Digit.STREAMS[self.resolution])
            sensor.set_fps(Digit.STREAMS[self.resolution]["fps"]["30fps"])
            while not self.stop_event.is_set():
                # digit-interface's default portrait transform matches its live viewer.
                bgr = sensor.get_frame()
                receipt = time.monotonic()
                if bgr is None:
                    raise RuntimeError("empty DIGIT frame")
                self.bus.publish(self.source, {"rgb": bgr[..., ::-1].copy()}, receipt,
                                 {"serial": self.serial})
        finally:
            sensor.disconnect()


class SensorHub:
    def __init__(self, bus):
        self.bus = bus
        self.workers = []

    def close(self):
        for worker in self.workers:
            worker.stop_event.set()
        for worker in self.workers:
            worker.join(timeout=3*getattr(worker, "shutdown_timeout", 1)+1)
        alive = [w.source for w in self.workers if w.is_alive() or
                 (getattr(w, "process", None) is not None and w.process.is_alive())]
        if alive:
            raise RuntimeError(f"Camera reads have not stopped: {alive}; reconnect after they finish")
        self.workers.clear()

    def configure(self, settings):
        self.close()
        for finger in FINGER_NAMES:
            self.bus.unavailable(finger, "not connected (serial not configured)")
            if settings["digits"][finger]:
                self.workers.append(SensorWorker(self.bus, finger, settings["digits"][finger],
                                                settings.get("digit_resolution", "QVGA")))
        self.bus.unavailable("realsense", "not connected" if settings["realsense_enabled"] else "disabled")
        if settings["realsense_enabled"]:
            self.workers.append(RealSenseWorker(self.bus, settings["realsense_serial"],
                frame_timeout=settings.get("realsense_frame_timeout_s", 10.0),
                color_size=parse_resolution(settings.get("realsense_rgb_resolution", "640x480")),
                depth_size=parse_resolution(settings.get("realsense_depth_resolution", "640x480"))))
        for worker in self.workers:
            worker.start()


class PolicyWorker(threading.Thread):
    """Own policy state on one thread; ROS callbacks only supply observations.

No automatic grasp or motion on startup/checkpoint load. Reset explicitly commands
the configured initial grasp. Pause holds the last target, as terminal deployment does.
"""
    def __init__(self, config, device, hz, bus, events, max_age=0.25):
        super().__init__(daemon=True, name="deployment-policy")
        self.config, self.device, self.hz = config, device, hz
        self.bus, self.events, self.max_age = bus, events, max_age
        self.commands = queue.Queue()
        self.session = None
        self.io = None
        self.executor = None
        self.ros_thread = None
        self.owns_ros = False
        self.quit = False
        self.status = "Loading deployment…"
        self.checkpoint = ""
        self.config_path = ""
        self.loading = False
        self.ready = False
        self.late_ticks = 0
        self.feedback_pauses = 0
        self.last_tick_interval = 0.0
        self._feedback_stale = False
        self._last_timing_warning = float("-inf")

    def submit(self, command, value=None):
        if command == "load":
            if self.loading:
                return
            self.loading = True
        self.commands.put((command, value))

    def connect(self, config=None):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from hora.algo.deploy.robots.allegro_ros2 import AllegroHandIO
        from hora.algo.deploy.deploy_ros2 import _configured_hand_side
        bus = self.bus

        class TimestampedIO(AllegroHandIO):
            def __init__(self, **kwargs):
                self.capture_lock = threading.RLock()
                self.target_time = None
                super().__init__(**kwargs)

            def command_joint_position(self, positions):
                with self.capture_lock:
                    result = super().command_joint_position(positions)
                    if result:
                        self.target_time = time.monotonic()
                    return result

            def _on_js(self, msg):
                receipt = time.monotonic()
                with self.capture_lock:
                    # Match names strictly: unrelated or incomplete /joint_states cannot
                    # masquerade as fresh Allegro observations through the base fallback.
                    by_name = {name.lower(): i for i, name in enumerate(msg.name)}
                    if any(name not in by_name for name in self._desired_names):
                        bus.unavailable("joint", "not connected: expected ah_joint00…ah_joint33")
                        return
                    indices = [by_name[name] for name in self._desired_names]
                    if max(indices) >= len(msg.position):
                        bus.unavailable("joint", "incomplete joint positions")
                        return
                    q = np.array([msg.position[i] for i in indices], dtype=float)
                    if not np.isfinite(q).all():
                        bus.unavailable("joint", "nonfinite joint positions")
                        return
                    self._index_map, self._index_map_attempted = indices, True
                    super()._on_js(msg)
                    target = self._last_cmd.copy() if self._last_cmd is not None else np.full(16, np.nan)
                    # ROS controller: thumb/index/middle/ring -> saved physical IMRT.
                    order = [*range(4, 16), *range(4)]
                    bus.publish("joint", dict(q=q[order], target=target[order], target_timestamp=self.target_time),
                                receipt, dict(ros_stamp_sec=msg.header.stamp.sec,
                                              ros_stamp_nanosec=msg.header.stamp.nanosec))

        if not rclpy.ok():
            rclpy.init()
            self.owns_ros = True
        self.io = TimestampedIO(side=_configured_hand_side(self.config if config is None else config), use_side_prefix=False)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.io)
        self.ros_thread = threading.Thread(target=self.executor.spin, daemon=True, name="allegro-ros")
        self.ros_thread.start()

    def fresh(self):
        sample = self.bus.latest("joint")
        return sample is not None and time.monotonic()-sample.timestamp <= self.max_age

    def load(self, path, config=None, config_path=""):
        from pathlib import Path
        from hora.algo.deploy.deploy_ros2 import (
            HardwarePlayer, _obs_allegro2hora, _reorder_timr2imrt,
            _reorder_imrt2timr, _action_hora2allegro, _configured_hand_side,
        )
        from hora.algo.deploy.interactive import DeploymentHand, InteractiveDeployment
        if self.session is not None:
            self.session.command("pause")
        if not Path(path).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        config = self.config if config is None else config
        if self.io is not None and _configured_hand_side(config) != _configured_hand_side(self.config):
            raise ValueError("Changing hand side requires restarting the GUI with the new checkpoint")
        # Build a candidate so a failed load cannot corrupt the current policy.
        device = config.get("rl_device", self.device)
        player = HardwarePlayer(hz=self.hz, device=device, config=config)
        player.restore(path)
        if self.io is None:
            self.connect(config)
        player.allegro = self.io
        side = player.side
        hand = DeploymentHand(player, self.io, player.pose_source,
            lambda q: _obs_allegro2hora(_reorder_timr2imrt(q), side),
            lambda q: _reorder_imrt2timr(_action_hora2allegro(q, side)),
            lambda q: _obs_allegro2hora(q, side))
        session = InteractiveDeployment(player, [hand], config.deployment.reset_seconds)
        self.session = session
        self.config, self.config_path, self.device = config, str(config_path), device
        self.ready = False
        self.checkpoint = str(Path(path).resolve())
        self.status = "Checkpoint loaded — Reset to initialize the grasp"
        self.events.put(("info", f"{self.status} · Config: {self.config_path}" if self.config_path else self.status))

    def handle(self, command, value):
        if command == "close":
            self.quit = True
        elif command == "load":
            try:
                if isinstance(value, dict):
                    self.load(**value)
                else:
                    self.load(value)
            finally:
                self.loading = False
        elif command == "pause":
            if self.session is not None:
                self.session.command("pause")
        else:
            if self.session is None:
                raise RuntimeError("Load a policy checkpoint first")
            if not self.fresh():
                raise RuntimeError("No fresh Allegro joint states")
            if command == "reset":
                self.session.command("reset")
                self.ready = True
            elif command == "start":
                if not self.ready:
                    raise RuntimeError("Reset the grasp before starting this checkpoint")
                self.session.command("start")

    def run(self):
        next_tick = time.monotonic()
        previous_tick = None
        try:
            while not self.quit:
                try:
                    try:
                        command, value = self.commands.get(timeout=max(0, min(0.05, next_tick-time.monotonic())))
                        self.handle(command, value)
                    except queue.Empty:
                        pass
                    if self.quit:
                        break
                    if time.monotonic() >= next_tick:
                        now = time.monotonic()
                        if previous_tick is not None:
                            self.last_tick_interval = now - previous_tick
                            if self.session is not None and self.ready and self.last_tick_interval > max(3/self.hz, .15):
                                self.late_ticks += 1
                                if now-self._last_timing_warning >= 5:
                                    message = f"Policy scheduling gap: {self.last_tick_interval*1000:.0f} ms (late ticks: {self.late_ticks})"
                                    logging.getLogger(__name__).warning(message)
                                    self.events.put(("warning", message))
                                    self._last_timing_warning = now
                        previous_tick = now
                        next_tick = now + 1/self.hz
                        if self.session is not None and self.ready:
                            if not self.fresh():
                                if not self._feedback_stale:
                                    self.feedback_pauses += 1
                                    self.events.put(("warning", "Policy paused because Allegro joint feedback became stale"))
                                self._feedback_stale = True
                                self.session.state = "paused"
                                self.status = "Paused — joint feedback stale; Start to resume after reconnection"
                            else:
                                self._feedback_stale = False
                                self.session.tick()
                                if self.session.error:
                                    raise RuntimeError(str(self.session.error))
                                self.status = self.session.state
                except Exception as exc:
                    if self.session is not None:
                        self.session.state = "paused"
                        self.session.error = None
                    self.status = f"Policy error: {exc}"
                    self.events.put(("error", self.status))
        finally:
            # Leave the existing target held on GUI exit; do not open a loaded hand.
            if self.executor is not None:
                self.executor.shutdown(timeout_sec=2)
            if self.ros_thread is not None:
                self.ros_thread.join(timeout=2)
            if self.io is not None:
                self.io.destroy_node()
            if self.owns_ros:
                import rclpy
                rclpy.shutdown()
