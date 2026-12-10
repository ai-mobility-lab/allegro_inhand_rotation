"""RealSense capture isolated from ROS, policy inference and the GUI interpreter."""
from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time

import numpy as np


def stream_realsense(sink, serial, stop_event, color_size=(640, 480), depth_size=(640, 480),
                     report_wait=None):
    """Run SDK calls only in the camera child process (or a mocked unit test)."""
    import pyrealsense2 as rs
    context = rs.context()
    serials = [d.get_info(rs.camera_info.serial_number) for d in context.query_devices()]
    if not serial:
        if len(serials) != 1:
            raise RuntimeError(f"select a RealSense serial in Settings; detected {serials}")
        serial = serials[0]
    if serial not in serials:
        raise RuntimeError(f"RealSense {serial} missing; detected {serials}")
    pipeline = rs.pipeline(context)
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, *color_size, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, 30)
    started = False
    try:
        try:
            profile = pipeline.start(config)
        except Exception as exc:
            raise RuntimeError(f"Cannot start RGB {color_size[0]}x{color_size[1]} + depth "
                               f"{depth_size[0]}x{depth_size[1]} at 30 fps: {exc}. "
                               "Enter resolutions supported by this camera in Settings") from exc
        started = True
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        last_frame = last_notice = time.monotonic()
        while not stop_event.is_set():
            frames = aligned = color = depth = None
            try:
                # False means no frame yet, not a disconnected camera. Short waits
                # also let a cooperative shutdown reach pipeline.stop promptly.
                available, frames = pipeline.try_wait_for_frames(timeout_ms=100)
                receipt = time.monotonic()
                if not available:
                    if report_wait and receipt-last_notice >= 1:
                        report_wait(f"Waiting for RealSense frames ({receipt-last_frame:.1f} s since last frame)")
                        last_notice = receipt
                    continue
                aligned = align.process(frames)
                color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
                if not color or not depth:
                    continue
                intr = color.profile.as_video_stream_profile().get_intrinsics()
                info = dict(serial=serial, raw_depth_scale=scale,
                            requested_color_size=list(color_size), requested_depth_size=list(depth_size),
                            intrinsics=dict(w=intr.width, h=intr.height, fx=intr.fx, fy=intr.fy,
                                            cx=intr.ppx, cy=intr.ppy),
                            distortion=dict(model=str(intr.model), coeffs=list(intr.coeffs)))
                # Feelsight depth is negative camera z in meters; invalid raw zero stays zero.
                metric = -np.asanyarray(depth.get_data()).astype(np.float32) * scale
                sink.publish("realsense", dict(rgb=np.asanyarray(color.get_data()).copy(), depth=metric, info=info),
                                 receipt, dict(serial=serial, color_ms=color.get_timestamp(),
                                               depth_ms=depth.get_timestamp(),
                                               color_domain=str(color.get_frame_timestamp_domain()),
                                               depth_domain=str(depth.get_frame_timestamp_domain()),
                                               color_frame=color.get_frame_number(), depth_frame=depth.get_frame_number()))
                last_frame = last_notice = receipt
            finally:
                # No SDK frame handles survive into the next wait or pipeline.stop.
                frames = aligned = color = depth = None
    finally:
        if started:
            pipeline.stop()


class FrameMailbox:
    """One bounded shared-memory frame; the parent never waits on the child lock.

    Unlike a multiprocessing Queue, killing a stuck producer cannot leave the
    reader waiting on a partially written pipe payload. A dead lock holder simply
    yields no update until the supervisor expires its deadline.
    """
    def __init__(self, context, color_size=(640, 480)):
        self.lock = context.Lock()
        self.pixels = context.RawArray("B", color_size[0] * color_size[1] * 7)  # Both frames use the color grid.
        self.metadata = context.RawArray("B", 16384)
        self.length = context.RawValue("I", 0)
        self.sequence = context.RawValue("Q", 0)

    def publish(self, name, value, timestamp, device):
        rgb = np.ascontiguousarray(value["rgb"], dtype=np.uint8)
        depth = np.ascontiguousarray(value["depth"], dtype=np.float32)
        if rgb.nbytes + depth.nbytes > len(self.pixels):
            raise ValueError("RealSense frame exceeds the configured RGB resolution mailbox")
        metadata = dict(kind="frame", timestamp=timestamp, device=device, info=value["info"],
                        rgb_shape=rgb.shape, depth_shape=depth.shape, rgb_bytes=rgb.nbytes,
                        depth_bytes=depth.nbytes)
        self._write(metadata, rgb, depth)

    def unavailable(self, name, message):
        self._write(dict(kind="error", message=str(message)[:2000]))

    def waiting(self, message):
        self._write(dict(kind="waiting", message=str(message)[:2000]))

    def _write(self, metadata, rgb=None, depth=None):
        encoded = json.dumps(metadata).encode("utf-8")
        if len(encoded) > len(self.metadata):
            raise ValueError("RealSense metadata exceeds mailbox capacity")
        with self.lock:
            if rgb is not None:
                pixels = np.frombuffer(self.pixels, dtype=np.uint8)
                pixels[:rgb.nbytes] = rgb.reshape(-1)
                pixels[rgb.nbytes:rgb.nbytes+depth.nbytes] = depth.view(np.uint8).reshape(-1)
            np.frombuffer(self.metadata, dtype=np.uint8)[:len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
            self.length.value = len(encoded)
            self.sequence.value += 1

    def read(self, previous_sequence):
        if not self.lock.acquire(False):
            return None
        try:
            sequence = self.sequence.value
            if sequence == previous_sequence:
                return None
            metadata = json.loads(bytes(self.metadata[:self.length.value]))
            value = None
            if metadata["kind"] == "frame":
                rgb_size, depth_size = metadata["rgb_bytes"], metadata["depth_bytes"]
                rgb = np.frombuffer(self.pixels, dtype=np.uint8, count=rgb_size).copy()
                depth = np.frombuffer(self.pixels, dtype=np.float32,
                                      count=depth_size//4, offset=rgb_size).copy()
                value = dict(rgb=rgb.reshape(metadata["rgb_shape"]),
                             depth=depth.reshape(metadata["depth_shape"]), info=metadata["info"])
            return sequence, metadata, value
        finally:
            self.lock.release()


def capture_process(mailbox, serial, stop_event, stream_settings):
    """Spawn target: do not initialize ROS, CUDA or UI objects here."""
    try:
        stream_realsense(mailbox, serial, stop_event, report_wait=mailbox.waiting, **stream_settings)
    except Exception as exc:
        mailbox.unavailable("realsense", f"not connected: {exc}")


class RealSenseWorker(threading.Thread):
    """Supervise one SDK process; a failure requires explicit Settings reconnect.

    Deadlines cover import/discovery/start, frame acquisition, alignment and stop.
    No SDK function is invoked in the process that owns the policy interpreter.
    """
    def __init__(self, bus, serial, *, startup_timeout=15.0, frame_timeout=10.0,
                 shutdown_timeout=5.0, target=capture_process, color_size=(640, 480), depth_size=(640, 480)):
        super().__init__(daemon=True, name="realsense-supervisor")
        self.bus, self.serial = bus, serial
        self.source = "realsense"
        self.stop_event = threading.Event()
        self.startup_timeout, self.frame_timeout = startup_timeout, frame_timeout
        self.shutdown_timeout, self.target = shutdown_timeout, target
        self.process = None
        self.stream_settings = dict(color_size=tuple(color_size), depth_size=tuple(depth_size))

    def run(self):
        # Forking after ROS/CUDA threads have started can deadlock native libraries.
        context = mp.get_context("spawn")
        mailbox = FrameMailbox(context, self.stream_settings["color_size"])
        child_stop = context.Event()
        self.process = context.Process(target=self.target, args=(mailbox, self.serial, child_stop, self.stream_settings),
                                       name="feelsight-realsense", daemon=True)
        started = False
        failure = None
        try:
            self.bus.unavailable(self.source, "Connecting RealSense in separate process…")
            self.process.start()
            started = True
            deadline = time.monotonic() + self.startup_timeout
            sequence = 0
            while not self.stop_event.is_set():
                update = mailbox.read(sequence)
                if update is not None:
                    sequence, metadata, value = update
                    if metadata["kind"] == "error":
                        failure = metadata["message"]
                        break
                    if metadata["kind"] == "waiting":
                        # Diagnostic updates must not extend the no-frame deadline.
                        self.bus.unavailable(self.source, metadata["message"])
                    else:
                        # Preserve capture time across IPC; never timestamp an old frame as new.
                        deadline = metadata["timestamp"] + self.frame_timeout
                        if time.monotonic() < deadline:
                            self.bus.publish(self.source, value, metadata["timestamp"], metadata["device"])
                if time.monotonic() >= deadline:
                    failure = "RealSense stalled: no complete RGB-D frames before the capture deadline"
                    break
                if not self.process.is_alive():
                    failure = f"RealSense process exited (code {self.process.exitcode})"
                    break
                self.stop_event.wait(0.005)
        except Exception as exc:
            failure = f"RealSense worker failed: {exc}"
        finally:
            self.bus.unavailable(self.source, (failure + "; stopping camera…")
                                 if failure else "Stopping RealSense…")
            child_stop.set()
            forced = False
            if started:
                self.process.join(self.shutdown_timeout)
                if self.process.is_alive():
                    forced = True
                    self.process.terminate()
                    self.process.join(self.shutdown_timeout)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(self.shutdown_timeout)
                if self.process.is_alive():
                    self.bus.unavailable(self.source, "RealSense process stuck in kernel I/O; reconnect blocked")
                    return
            if forced:
                message = ((failure + "; ") if failure else "") + (
                    "RealSense shutdown hung and its process was terminated. "
                    "Apply Settings to reconnect; if it still fails, unplug/replug the camera")
            else:
                message = (failure + "; camera released; Apply Settings to reconnect") if failure else "RealSense stopped"
            self.bus.unavailable(self.source, message)
