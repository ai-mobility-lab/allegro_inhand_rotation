"""Exercise actual spawned processes without accessing cameras or commanding ROS."""
import ctypes
import multiprocessing as mp
import queue
import threading
import time
import unittest

import numpy as np

from scripts.dataset_collection.deployment_capture import SampleBus, Synchronizer
from scripts.dataset_collection.deployment_devices import PolicyWorker
from scripts.dataset_collection.realsense_process import FrameMailbox, RealSenseWorker


def hang_with_gil(mailbox, serial, stop, stream_settings):
    # PyDLL keeps the interpreter lock during this native call, just like SDK
    # lifecycle bindings without gil_scoped_release. Only the child may stall.
    mailbox.publish("realsense", dict(rgb=np.zeros((2, 2, 3), np.uint8),
                    depth=np.zeros((2, 2), np.float32), info={}), time.monotonic(), {})
    library = ctypes.PyDLL(None)
    library.sleep.argtypes = [ctypes.c_uint]
    library.sleep.restype = ctypes.c_uint
    library.sleep(60)


def hang_holding_mailbox(mailbox, serial, stop, stream_settings):
    mailbox.lock.acquire()
    ctypes.PyDLL(None).sleep(60)


def publish_until_stopped(mailbox, serial, stop, stream_settings):
    while not stop.is_set():
        timestamp = time.monotonic()
        mailbox.publish("realsense", dict(rgb=np.full((6, 8, 3), 75, np.uint8),
                        depth=np.full((6, 8), -.4, np.float32), info={"serial": serial}),
                        timestamp, {"serial": serial})
        stop.wait(.03)


def fail_capture(mailbox, serial, stop, stream_settings):
    mailbox.unavailable("realsense", "not connected: mock camera missing")


def publish_selected_resolution(mailbox, serial, stop, stream_settings):
    width, height = stream_settings["color_size"]
    mailbox.publish("realsense", dict(rgb=np.full((height, width, 3), 91, np.uint8),
                    depth=np.full((height, width), -.8, np.float32), info=stream_settings),
                    time.monotonic(), {})
    stop.wait(10)


def report_waiting_forever(mailbox, serial, stop, stream_settings):
    mailbox.publish("realsense", dict(rgb=np.zeros((2, 2, 3), np.uint8),
                    depth=np.zeros((2, 2), np.float32), info={}), time.monotonic(), {})
    while not stop.wait(.02):
        mailbox.waiting("Waiting for RealSense frames")


def recover_after_gap(mailbox, serial, stop, stream_settings):
    value = dict(rgb=np.zeros((2, 2, 3), np.uint8), depth=np.zeros((2, 2), np.float32), info={})
    mailbox.publish("realsense", value, time.monotonic(), {"frame": 1})
    stop.wait(.1)
    mailbox.waiting("Waiting for RealSense frames")
    stop.wait(.2)
    mailbox.publish("realsense", value, time.monotonic(), {"frame": 2})
    stop.wait(10)


def finish_slowly(mailbox, serial, stop, stream_settings):
    mailbox.publish("realsense", dict(rgb=np.zeros((2, 2, 3), np.uint8),
                    depth=np.zeros((2, 2), np.float32), info={}), time.monotonic(), {})
    stop.wait(10)
    time.sleep(1.2)  # A clean SDK stop may take longer than the old one-second grace.


class RealSenseProcessTests(unittest.TestCase):
    def worker(self, target, **options):
        bus = SampleBus()
        options.setdefault("shutdown_timeout", .1)
        worker = RealSenseWorker(bus, "TEST", target=target, **options)
        def cleanup():
            worker.stop_event.set()
            worker.join(5)
            if worker.process is not None and worker.process.is_alive():
                worker.process.kill()
                worker.process.join(2)
        self.addCleanup(cleanup)
        worker.start()
        return bus, worker

    def wait_for(self, predicate, timeout=5):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.01)
        self.fail("worker condition not reached before deadline")

    def test_frame_transport_preserves_capture_timestamp_and_arrays(self):
        bus, worker = self.worker(publish_until_stopped)
        self.wait_for(lambda: bus.latest("realsense") is not None)
        sample = bus.latest("realsense")
        self.assertLess(abs(time.monotonic()-sample.timestamp), .5)
        np.testing.assert_array_equal(sample.value["rgb"], np.full((6, 8, 3), 75))
        np.testing.assert_allclose(sample.value["depth"], -.4)
        self.assertEqual(sample.device["serial"], "TEST")
        worker.stop_event.set()
        worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(worker.process.is_alive())
        self.assertIsNone(bus.latest("realsense"))

    def test_large_aligned_frames_use_rgb_size_and_pass_profiles_to_child(self):
        bus, worker = self.worker(publish_selected_resolution, color_size=(1280, 720), depth_size=(424, 240))
        self.wait_for(lambda: bus.latest("realsense") is not None)
        sample = bus.latest("realsense")
        self.assertEqual(sample.value["rgb"].shape, (720, 1280, 3))
        self.assertEqual(sample.value["depth"].shape, (720, 1280))
        np.testing.assert_allclose(sample.value["depth"], -.8)
        self.assertEqual(sample.value["info"]["depth_size"], [424, 240])

    def test_blocked_sdk_does_not_block_policy_or_shutdown(self):
        # Use the actual policy worker scheduler with a fake session and fresh
        # feedback. Nothing in this test imports ROS or sends hardware commands.
        bus = SampleBus()
        policy = PolicyWorker({}, "cpu", 40, bus, queue.Queue(), max_age=.5)
        ticks = []
        class Session:
            state = "running"
            error = None
            def tick(self):
                ticks.append(time.monotonic())
        policy.session, policy.ready = Session(), True
        feed_stop = threading.Event()
        def feed():
            while not feed_stop.is_set():
                bus.publish("joint", {})
                feed_stop.wait(.01)
        feeder = threading.Thread(target=feed)
        feeder.start()
        policy.start()
        try:
            _, worker = self.worker(hang_with_gil, frame_timeout=.6)
            worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertFalse(worker.process.is_alive())
            self.assertGreater(len(ticks), 5)
            self.assertLess(max(np.diff(ticks)), .3)
            self.assertEqual(policy.feedback_pauses, 0)
        finally:
            policy.submit("close")
            policy.join(2)
            feed_stop.set()
            feeder.join(2)

    def test_child_holding_mailbox_cannot_block_parent_deadline(self):
        _, worker = self.worker(hang_holding_mailbox, startup_timeout=1)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(worker.process.is_alive())

    def test_failure_is_reported_without_repeated_reconnects(self):
        bus, worker = self.worker(fail_capture)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertIn("mock camera missing", bus.description("realsense"))
        self.assertIn("Apply Settings", bus.description("realsense"))
        self.assertIsNone(bus.latest("realsense"))

    def test_waiting_messages_do_not_extend_stall_deadline(self):
        bus, worker = self.worker(report_waiting_forever, frame_timeout=.3)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertIn("no complete RGB-D frames", bus.description("realsense"))

    def test_waiting_messages_allow_recovery_without_restarting(self):
        bus, worker = self.worker(recover_after_gap, frame_timeout=2)
        self.wait_for(lambda: "Waiting" in bus.description("realsense"))
        self.assertIsNone(bus.latest("realsense"))
        self.wait_for(lambda: bus.latest("realsense") is not None)
        self.assertEqual(bus.latest("realsense").device["frame"], 2)
        self.assertTrue(worker.process.is_alive())

    def test_slow_cooperative_shutdown_is_not_terminated(self):
        bus, worker = self.worker(finish_slowly, shutdown_timeout=2)
        self.wait_for(lambda: bus.latest("realsense") is not None)
        worker.stop_event.set()
        worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(worker.process.exitcode, 0)
        self.assertEqual(bus.description("realsense"), "RealSense stopped")

    def test_joint_feedback_watchdog_still_pauses_policy(self):
        bus = SampleBus()
        policy = PolicyWorker({}, "cpu", 40, bus, queue.Queue(), max_age=.2)
        class Session:
            state = "running"
            error = None
            ticks = 0
            def tick(self):
                self.ticks += 1
        session = Session()
        policy.session, policy.ready = session, True
        bus.publish("joint", {})
        policy.start()
        try:
            self.wait_for(lambda: session.ticks >= 2)
            # No camera samples are present, yet policy ticks continue.
            self.assertEqual(session.state, "running")
            bus.unavailable("joint", "disconnected")
            self.wait_for(lambda: policy.feedback_pauses == 1)
            self.assertEqual(session.state, "paused")
            bus.publish("joint", {})
            before = session.ticks
            self.wait_for(lambda: session.ticks > before)
            self.assertEqual(session.state, "paused")  # Reconnection never auto-starts motion.
            self.assertEqual(policy.feedback_pauses, 1)
        finally:
            policy.submit("close")
            policy.join(2)

    def test_mailbox_nonblocking_and_no_stale_timestamp_relabeling(self):
        mailbox = FrameMailbox(mp.get_context("spawn"))
        value = dict(rgb=np.zeros((2, 2, 3), np.uint8), depth=np.zeros((2, 2), np.float32), info={})
        mailbox.publish("realsense", value, 1.0, {})
        sequence, metadata, transported = mailbox.read(0)
        self.assertIsNone(mailbox.read(sequence))
        bus = SampleBus()
        bus.publish("realsense", transported, metadata["timestamp"], metadata["device"])
        sync = Synchronizer(bus, ["realsense"], .05, .25, start=0)
        self.assertIsNone(sync.match(now=2))
        mailbox.lock.acquire()
        try:
            self.assertIsNone(mailbox.read(0))
        finally:
            mailbox.lock.release()


if __name__ == "__main__":
    unittest.main()
