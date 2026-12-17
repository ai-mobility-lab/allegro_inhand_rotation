"""Hardware-independent buffering, kinematics and streaming Feelsight recording.

Times are host monotonic receipt times, not synchronized device exposure times.
Hardware adapters publish immutable arrays; readers never modify them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import pickle
import queue
import shutil
import threading
import time
import zipfile

import numpy as np
from PIL import Image

from .conventions import FINGER_NAMES
from .neuralfeels_compat import NeuralFeelsAllegro


@dataclass(frozen=True)
class Sample:
    timestamp: float
    value: dict
    device: dict = field(default_factory=dict)


class SampleBus:
    def __init__(self, capacity=90):
        self.capacity = capacity
        self.lock = threading.RLock()
        self.buffers = {}
        self.status = {}

    def publish(self, name, value, timestamp=None, device=None):
        sample = Sample(time.monotonic() if timestamp is None else timestamp, value, device or {})
        with self.lock:
            self.buffers.setdefault(name, deque(maxlen=self.capacity)).append(sample)
            self.status[name] = "connected"

    def unavailable(self, name, message):
        with self.lock:
            self.buffers.pop(name, None)
            self.status[name] = message

    def latest(self, name):
        with self.lock:
            buffer = self.buffers.get(name)
            return buffer[-1] if buffer else None

    def description(self, name):
        with self.lock:
            return self.status.get(name, "not connected")


class Synchronizer:
    """Nearest receipt-time match with no reused samples and bounded total skew."""
    def __init__(self, bus, sources, tolerance, max_age, start=None):
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("Synchronization needs distinct sources")
        if not (0 < tolerance <= max_age) or not np.isfinite(max_age):
            raise ValueError("Require 0 < sync tolerance <= maximum age")
        self.bus, self.sources = bus, tuple(sources)
        self.tolerance, self.max_age = tolerance, max_age
        self.reason = "waiting for samples"
        self.reset(time.monotonic() if start is None else start)

    def reset(self, timestamp):
        self.used = dict.fromkeys(self.sources, timestamp)

    def match(self, now=None):
        now = time.monotonic() if now is None else now
        with self.bus.lock:
            buffers = {}
            for name in self.sources:
                buffers[name] = [s for s in self.bus.buffers.get(name, ())
                                 if s.timestamp > self.used[name] and 0 <= now-s.timestamp <= self.max_age]
                if not buffers[name]:
                    self.reason = f"waiting for fresh {name}"
                    return None
            # The slowest source is the watermark; faster sources may bracket it.
            anchor = min(samples[-1].timestamp for samples in buffers.values())
            selected = {name: min(samples, key=lambda s: abs(s.timestamp-anchor))
                        for name, samples in buffers.items()}
            timestamps = [s.timestamp for s in selected.values()]
            if max(timestamps)-min(timestamps) > self.tolerance:
                self.reason = f"skew {(max(timestamps)-min(timestamps))*1000:.1f} ms exceeds limit"
                return None
            self.used.update({name: sample.timestamp for name, sample in selected.items()})
            self.reason = "synchronized"
            return selected


class HandKinematics:
    """Use the deployment task URDF, with physical index/middle/ring/thumb input."""
    def __init__(self, urdf, side):
        self.model = NeuralFeelsAllegro(urdf)
        self.side = side
        self.permutation = list(range(16)) if side == "left" else [*range(8, 12), *range(4, 8), *range(4), *range(12, 16)]
        self.finger_order = list(range(4)) if side == "left" else [2, 1, 0, 3]

    def evaluate(self, q):
        from scipy.spatial.transform import Rotation
        q = np.asarray(q)[self.permutation]
        poses, _ = self.model.poses(q, np.eye(4))
        lines = []
        for finger in self.finger_order:
            transform = np.eye(4)
            points = []
            for origin, axis, index in self.model.chains[finger]:
                motion = np.eye(4)
                if index is not None:
                    motion[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                transform = transform @ origin @ motion
                points.append(transform[:3, 3].copy())
            lines.append(np.array(points))
        return poses[self.finger_order], lines


class HardwareEpisodeWriter:
    """Incremental raw capture in Feelsight layout; never invent unavailable labels.

The final data.pkl is the commit marker. Before then .inprogress and per-frame
JSON/depth files retain recoverable data. Cancel removes only this new episode.
"""
    def __init__(self, root, object_name, settings, kinematics, calibration=None):
        if not object_name or object_name in (".", "..") or Path(object_name).name != object_name:
            raise ValueError("Object name must be a single nonempty folder name")
        parent = Path(root).expanduser().resolve() / object_name
        parent.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            self.dir = parent / f"{index:02d}"
            try:
                self.dir.mkdir()
                break
            except FileExistsError:
                index += 1
        self.object_name, self.settings = object_name, settings.copy()
        self.kinematics = kinematics
        self.calibration = calibration or {}
        self.rows = []
        self.started = time.monotonic()
        self.wall_started = time.time()
        self.metadata = dict(format="feelsight-hardware-raw-v1", settings=settings,
                             calibration=self.calibration, started_unix=self.wall_started,
                             started_monotonic=self.started)
        try:
            (self.dir / ".inprogress").write_text(json.dumps(self.metadata, indent=2))
            (self.dir / "samples").mkdir()
        except Exception:
            shutil.rmtree(self.dir)
            raise

    def add(self, samples):
        if "realsense" in samples and "camera_calibration" in self.calibration:
            from .aruco_calibration import check_calibration_context
            check_calibration_context(self.calibration, samples["realsense"].value["info"])
        i = len(self.rows)
        joint = samples["joint"].value
        if not np.isfinite(joint["target"]).all():
            raise ValueError("No valid commanded joint target yet; initialize the policy first")
        row = dict(time=samples["joint"].timestamp-self.started,
                   joint_state=np.asarray(joint["q"]).tolist(),
                   target_joint_state=np.asarray(joint["target"]).tolist(),
                   target_timestamp=joint.get("target_timestamp"),
                   timestamps={k: v.timestamp for k, v in samples.items()},
                   device={k: v.device for k, v in samples.items()})
        written = []
        try:
            for source, sample in samples.items():
                if source == "joint":
                    continue
                directory = (self.dir / "realsense" / "front" if source == "realsense"
                             else self.dir / "allegro" / source)
                (directory / "image").mkdir(parents=True, exist_ok=True)
                written.append(directory / "image" / f"{i}.jpg")
                Image.fromarray(sample.value["rgb"]).save(written[-1], quality=95)
                if source == "realsense":
                    (directory / "depth_frames").mkdir(exist_ok=True)
                    written.append(directory / "depth_frames" / f"{i}.npy")
                    np.save(written[-1], sample.value["depth"], allow_pickle=False)
            written.append(self.dir / "samples" / f"{i}.json")
            written[-1].write_text(json.dumps(row))
        except Exception:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        if "realsense" in samples:
            self.metadata["realsense"] = samples["realsense"].value["info"]
        self.rows.append(row)

    def _pack_depth(self):
        directory = self.dir / "realsense" / "front"
        frame_dir = directory / "depth_frames"
        first = np.load(frame_dir / "0.npy", allow_pickle=False)
        stack_path = directory / "depth.npy"
        stack = np.lib.format.open_memmap(stack_path, mode="w+", dtype=np.float32,
                                         shape=(len(self.rows), *first.shape))
        try:
            for i in range(len(self.rows)):
                stack[i] = np.load(frame_dir / f"{i}.npy", allow_pickle=False)
            stack.flush()
        finally:
            del stack
        np.save(directory / "depth_scale.npy", np.float32(1.0))
        with zipfile.ZipFile(directory / "depth.npz.tmp", "w", compression=zipfile.ZIP_STORED) as archive:
            archive.write(stack_path, "depth.npy")
            archive.write(directory / "depth_scale.npy", "depth_scale.npy")
        (directory / "depth.npz.tmp").replace(directory / "depth.npz")
        stack_path.unlink()
        (directory / "depth_scale.npy").unlink()

    def finalize(self):
        if not self.rows:
            raise ValueError("No synchronized frames recorded; cancel this empty episode")
        q = np.array([r["joint_state"] for r in self.rows], dtype=np.float32)
        tips = np.array([self.kinematics.evaluate(joints)[0] for joints in q])
        n = len(q)
        data = dict(
            object=dict(name=self.object_name, mesh=None, pose=np.full((n, 4, 4), np.nan)),
            allegro=dict(joint_state=q, target_joint_state=np.array([r["target_joint_state"] for r in self.rows], dtype=np.float32),
                         joint_names=[f"joint_{i}.0" for i in range(16)],
                         joint_order="physical index, middle, ring, thumb; four joints each",
                         finger_poses=tips, base_pose=np.eye(4), hand_side=self.kinematics.side),
            digit_info=self.calibration.get("digit_info", dict(intrinsics=None, depth_scale=None, cam_dist=None)),
            realsense={}, time=np.array([r["time"] for r in self.rows], dtype=np.float64),
        )
        if "realsense" in self.metadata:
            self._pack_depth()
            info = self.metadata["realsense"]
            pose = np.asarray(self.calibration.get("realsense_pose", np.full((4, 4), np.nan)))
            data["realsense"]["front"] = dict(depth_scale=1.0, intrinsics=info["intrinsics"],
                pose=np.repeat(pose[None], n, axis=0), serial=info["serial"],
                distortion=info.get("distortion"))
        data["capture"] = dict(**self.metadata, timestamps=[r["timestamps"] for r in self.rows],
            device_timestamps=[r["device"] for r in self.rows],
            target_timestamps=[r["target_timestamp"] for r in self.rows],
            synchronization="host monotonic receipt time; software nearest match; no sample reuse",
            coordinate_frame="hand base; camera poses OpenGL; depth negative meters, zero invalid",
            unavailable=["object.pose", "object.mesh", "tactile.depth", "tactile.mask", "realsense.seg"] +
                        ([] if "realsense_pose" in self.calibration else ["realsense.pose"]) +
                        ([] if "digit_info" in self.calibration else ["digit_info.calibration"]))
        with (self.dir / "data.pkl.tmp").open("wb") as stream:
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        (self.dir / "data.pkl.tmp").replace(self.dir / "data.pkl")
        (self.dir / ".inprogress").unlink()
        # Keep the small sample journal; remove redundant individual depth arrays.
        depth_frames = self.dir / "realsense" / "front" / "depth_frames"
        if depth_frames.exists():
            shutil.rmtree(depth_frames)
        return self.dir

    def cancel(self):
        if (self.dir / "data.pkl").exists():
            raise RuntimeError("Cannot cancel an already saved episode")
        shutil.rmtree(self.dir)


class Recorder(threading.Thread):
    """All episode mutations and disk I/O occur on this worker, never the UI."""
    def __init__(self, bus, events):
        super().__init__(daemon=True, name="feelsight-recorder")
        self.bus, self.events = bus, events
        self.commands = queue.Queue()
        self.writer = None
        self.state = "idle"
        self.status = "No active episode"
        self.count = 0
        self.quit = False
        self.next_frame = 0.0

    def submit(self, command, **kwargs):
        self.commands.put((command, kwargs))

    def handle(self, command, args):
        if command == "start":
            if self.writer is None:
                settings = args["settings"]
                sources = ["joint"] + [f for f in FINGER_NAMES if settings["digits"][f]]
                if settings["realsense_enabled"]:
                    sources.append("realsense")
                self.sync = Synchronizer(self.bus, sources, settings["sync_tolerance_ms"]/1000,
                                         settings["max_age_ms"]/1000)
                self.writer = HardwareEpisodeWriter(args["root"], args["object_name"], settings,
                                                    args["kinematics"], args.get("calibration"))
                self.period = 1/settings["record_hz"]
                self.count = 0
            self.sync.reset(time.monotonic())
            self.next_frame = 0.0
            self.state = "recording"
        elif command == "pause" and self.writer is not None:
            self.state = "paused"
            self.status = f"Paused — {self.count} frames"
        elif command == "save" and self.writer is not None:
            self.state, self.status = "saving", "Saving depth archive…"
            path = self.writer.finalize()
            self.writer = None
            self.state, self.status = "idle", f"Saved {path}"
            self.events.put(("info", self.status))
        elif command == "cancel" and self.writer is not None:
            self.writer.cancel()
            self.writer = None
            self.state, self.status, self.count = "idle", "Episode cancelled", 0
        elif command == "close":
            # The GUI requires save/cancel before closing. Unexpected shutdown keeps recovery files.
            self.quit = True

    def run(self):
        while not self.quit:
            try:
                try:
                    command, args = self.commands.get(timeout=0.01)
                    self.handle(command, args)
                except queue.Empty:
                    pass
                if self.state == "recording" and time.monotonic() >= self.next_frame:
                    samples = self.sync.match()
                    self.status = f"{self.count} frames — {self.sync.reason}"
                    if samples is not None:
                        self.writer.add(samples)
                        self.count += 1
                        self.next_frame = time.monotonic() + self.period
            except Exception as exc:
                self.state = "paused" if self.writer is not None else "idle"
                self.status = f"Recording error: {exc}"
                self.events.put(("error", self.status))
