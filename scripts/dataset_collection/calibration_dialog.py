"""Tk workflow for a palm-aligned ArUco reference on the hand base."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .aruco_calibration import (
    DEFAULT_DICTIONARY, DEFAULT_MARKER_ID, DEFAULT_LENGTH_M, MarkerDetector,
    camera_signature, check_calibration_context, draw_overlay, hand_signature,
    marker_reference, rigid_transform, save_calibration, solve_calibration,
)
from .palm_marker import PALM_PRESET_LABEL, palm_reference

CUSTOM_REFERENCE = "Custom fixture reference (advanced)"


class CalibrationDialog:
    def __init__(self, app):
        from tkinter import filedialog
        self.app, self.filedialog = app, filedialog
        self.hand = hand_signature(app.urdf, app.kinematics.side)
        try:
            self.palm_reference = palm_reference(app.urdf, app.kinematics.side)
            self.preset_error = ""
        except ValueError as exc:
            self.palm_reference, self.preset_error = None, str(exc)
        tk, ttk = app.tk, app.ttk
        self.window = tk.Toplevel(app.root)
        self.window.title("RealSense → Allegro base · ArUco calibration")
        self.window.transient(app.root)
        self.window.grab_set()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.geometry("1000x860")
        self.closed = self.capturing = False
        self.future = None
        self.last_stamp = None
        self.observations = []
        self.result = None
        self.detector = None
        self.info = None
        self.config_key = None
        self.reference_pose = None
        if app.policy:
            app.policy.submit("pause")

        outer = ttk.Frame(self.window, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="1. Print the placement sheet at 100%.  2. Cut and align it to the palm cover.\n"
                  "3. Check the placement.  4. Capture while the camera and hand base stay still.",
                  wraplength=950).pack(anchor="w")
        marker = ttk.Frame(outer, padding=(0, 8))
        marker.pack(fill="x")
        self.dictionary = tk.StringVar(value=DEFAULT_DICTIONARY)
        self.marker_id = tk.StringVar(value=str(DEFAULT_MARKER_ID))
        self.length = tk.StringVar(value=str(DEFAULT_LENGTH_M*1000))
        self.inputs = []
        self.marker_inputs = []
        for label, variable, width in (("Dictionary", self.dictionary, 22), ("ID", self.marker_id, 5),
                                       ("Black-square side (mm)", self.length, 8)):
            ttk.Label(marker, text=label).pack(side="left", padx=(0, 5))
            widget = ttk.Entry(marker, textvariable=variable, width=width)
            widget.pack(side="left", padx=(0, 12))
            self.inputs.append(widget)
            self.marker_inputs.append(widget)
        export = ttk.Button(marker, text="Export print files…", command=self.export_marker)
        export.pack(side="left")
        self.inputs.append(export)

        reference = ttk.LabelFrame(outer, text="Marker placement", padding=8)
        reference.pack(fill="x")
        self.reference_mode = tk.StringVar(value=PALM_PRESET_LABEL if self.palm_reference else CUSTOM_REFERENCE)
        choices = [PALM_PRESET_LABEL, CUSTOM_REFERENCE] if self.palm_reference else [CUSTOM_REFERENCE]
        self.placement_combo = ttk.Combobox(reference, textvariable=self.reference_mode, values=choices,
                                           state="readonly", width=60)
        self.placement_combo.grid(row=0, column=0, sticky="w")
        self.inputs.append(self.placement_combo)
        self.placement_help = tk.StringVar()
        ttk.Label(reference, textvariable=self.placement_help, wraplength=940).grid(row=1, column=0, sticky="w", pady=5)
        self.manual_reference = ttk.Frame(reference)
        self.manual_reference.grid(row=2, column=0, sticky="w")
        self.pose_fields = []
        for i, label in enumerate(("X (mm)", "Y (mm)", "Z (mm)", "Roll (deg)", "Pitch (deg)", "Yaw (deg)")):
            ttk.Label(self.manual_reference, text=label).grid(row=0, column=i, padx=5)
            variable = tk.StringVar()
            self.pose_fields.append(variable)
            entry = ttk.Entry(self.manual_reference, textvariable=variable, width=12)
            entry.grid(row=1, column=i, padx=5, pady=4)
            self.inputs.append(entry)
        ttk.Label(self.manual_reference, text="Origin: black-square center. Marker +X: printed right; +Y: printed up; +Z: out of the face.\n"
                  "RPY uses Rz(yaw) @ Ry(pitch) @ Rx(roll). Supply an existing fixture reference in base_link.",
                  wraplength=940).grid(row=2, columnspan=6, sticky="w", pady=5)
        load = ttk.Button(self.manual_reference, text="Load fixture reference JSON…", command=self.load_reference)
        load.grid(row=3, columnspan=3, sticky="w")
        self.inputs.append(load)
        self.verified = tk.BooleanVar(value=False)
        self.confirmation_text = tk.StringVar()
        confirmation = ttk.Checkbutton(reference, textvariable=self.confirmation_text, variable=self.verified)
        confirmation.grid(row=3, column=0, sticky="w", pady=5)
        self.inputs.append(confirmation)

        self.preview = ttk.Label(outer, text="Waiting for fresh RealSense RGB…", anchor="center")
        self.preview.pack(fill="both", expand=True, pady=8)
        self.status = tk.StringVar(value="Policy pause requested. Place the marker; calibration never commands a grasp.")
        ttk.Label(outer, textvariable=self.status, wraplength=950).pack(fill="x")
        self.quality = tk.StringVar(value="No calibration captured")
        ttk.Label(outer, textvariable=self.quality, wraplength=950).pack(fill="x", pady=5)
        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        self.capture_button = ttk.Button(controls, text="Capture 30 frames", command=self.capture)
        self.capture_button.pack(side="left", padx=(0, 8))
        self.save_button = ttk.Button(controls, text="Save & use calibration…", command=self.save, state="disabled")
        self.save_button.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Close", command=self.close).pack(side="right")
        for variable in [self.dictionary, self.marker_id, self.length, self.verified, *self.pose_fields]:
            variable.trace_add("write", self.invalidate)
        self.reference_mode.trace_add("write", self.apply_reference_mode)
        self.apply_reference_mode()
        self.window.after(100, self.refresh)

    def apply_reference_mode(self, *_):
        self.verified.set(False)
        if self.reference_mode.get() == PALM_PRESET_LABEL and self.palm_reference:
            self.manual_reference.grid_remove()
            self.dictionary.set(self.palm_reference["dictionary"])
            self.marker_id.set(str(self.palm_reference["marker_id"]))
            self.length.set(f"{self.palm_reference['length_m']*1000:g}")
            self.placement_help.set("Use the full-size V4 LEFT palm sheet (30 mm marker). Cut the entire outline, including the thumb cutout.\n"
                "A: align the straight central top edge below the middle finger. B: align the straight wrist edge.\n"
                "C: match the thumb cutout. Place the paper directly on the flat cover; tape across the perimeter only.\n"
                "A / FINGERS points toward the fingers; printed face points toward the camera. The marker pose is supplied automatically.")
            self.confirmation_text.set("Printed at 100%; A/B/C match the stock cover and the paper lies flat (no backing/spacer)")
        else:
            self.manual_reference.grid()
            self.placement_help.set((self.preset_error + ".\n" if self.preset_error else "")
                + "Advanced: use a fixture with an existing marker-to-base reference. See docs/feelsight_camera_calibration.md.")
            self.confirmation_text.set("The fixture and its supplied reference match this placement")
        self.update_input_states()

    def update_input_states(self):
        for widget in self.inputs:
            widget.configure(state="disabled" if self.capturing else "normal")
        if not self.capturing:
            self.placement_combo.configure(state="readonly")
            if self.reference_mode.get() == PALM_PRESET_LABEL:
                for widget in self.marker_inputs:
                    widget.configure(state="readonly")

    def invalidate(self, *_):
        self.result = None
        self.save_button.configure(state="disabled")
        self.quality.set("Reference or marker settings changed; capture again")

    def marker_settings(self):
        return self.dictionary.get().strip(), int(self.marker_id.get()), float(self.length.get())/1000

    def pose(self):
        if not self.verified.get():
            raise ValueError("Follow the placement instructions and check the placement box first")
        if self.reference_mode.get() == PALM_PRESET_LABEL:
            if self.palm_reference is None:
                raise ValueError(self.preset_error)
            expected = (self.palm_reference["dictionary"], self.palm_reference["marker_id"], self.palm_reference["length_m"])
            if self.marker_settings() != expected:
                raise ValueError("The palm preset requires its unscaled 30 mm ID 0 placement sheet")
            return rigid_transform(self.palm_reference["marker_to_hand"], "palm marker preset")
        values = np.array([float(v.get()) for v in self.pose_fields])
        if not np.isfinite(values).all():
            raise ValueError("Marker pose must contain six finite numbers")
        transform = np.eye(4)
        transform[:3, 3] = values[:3]/1000
        transform[:3, :3] = Rotation.from_euler("xyz", values[3:], degrees=True).as_matrix()
        return rigid_transform(transform, "marker_to_hand")

    def load_reference(self):
        path = self.filedialog.askopenfilename(parent=self.window, title="Fixture marker reference",
                                              filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            transform = marker_reference(json.loads(Path(path).read_text()), self.marker_settings()[2])
            angles = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)
            for variable, value in zip(self.pose_fields, [*transform[:3, 3]*1000, *angles]):
                variable.set(f"{value:.9g}")
            self.verified.set(False)
            self.status.set("Fixture reference loaded. Check the fixture placement and confirm the reference box.")
        except Exception as exc:
            self.status.set(str(exc))

    def export_marker(self):
        from scripts.generate_feelsight_aruco import generate_marker_assets
        try:
            dictionary, marker_id, length = self.marker_settings()
            directory = self.filedialog.askdirectory(parent=self.window, title="Folder for printable marker files")
            if directory:
                placement = "palm" if self.reference_mode.get() == PALM_PRESET_LABEL else "custom"
                paths = generate_marker_assets(directory, dictionary, marker_id, length, placement=placement)
                self.status.set(f"Print {paths['pdf']} at Actual size / 100%. Check print scale, then follow the placement sheet.")
        except Exception as exc:
            self.status.set(str(exc))

    def capture(self):
        try:
            if self.app.policy:
                policy = self.app.policy
                if policy.loading or not policy.commands.empty() or (policy.session is not None and policy.session.state != "paused"):
                    raise ValueError("Wait for the policy to finish pausing before calibration")
            self.reference_pose = self.pose()
            detector = MarkerDetector(*self.marker_settings())
            sample = self.app.bus.latest("realsense")
            if sample is None or time.monotonic()-sample.timestamp > self.app.settings["max_age_ms"]/1000:
                raise ValueError("Enable/connect RealSense in Settings and wait for fresh frames")
            self.detector, self.config_key = detector, self.marker_settings()
            self.info = sample.value["info"]
            self.observations, self.result = [], None
            self.started = time.monotonic()
            self.capturing = True
            self.save_button.configure(state="disabled")
            self.capture_button.configure(state="disabled")
            for widget in self.inputs:
                widget.configure(state="disabled")
            self.quality.set("Collecting 30 distinct frames; keep the marker, hand base and camera fixed")
        except Exception as exc:
            self.status.set(str(exc))

    def stop_capture(self):
        self.capturing = False
        self.capture_button.configure(state="normal")
        self.update_input_states()

    def save(self):
        try:
            if self.result is None:
                raise ValueError("Capture a valid calibration first")
            sample = self.app.bus.latest("realsense")
            if sample is None or time.monotonic()-sample.timestamp > self.app.settings["max_age_ms"]/1000:
                raise ValueError("RealSense is stale; reconnect and recapture before saving")
            check_calibration_context(self.result, sample.value["info"], self.hand)
            from scripts.collect_deployment_feelsight_gui import calibration_from
            existing = calibration_from(self.app.settings)
            path = self.filedialog.asksaveasfilename(parent=self.window, title="Save camera-to-hand calibration",
                defaultextension=".json", initialfile="feelsight_camera_calibration.json",
                filetypes=[("JSON", "*.json")])
            if not path:
                return
            # Also preserve calibration fields already stored in the destination.
            destination = json.loads(Path(path).read_text()) if Path(path).exists() else {}
            merged = {**existing, **destination}
            save_calibration(path, self.result, merged)
            self.app.settings["calibration_file"] = str(Path(path).resolve())
            self.app.persist()
            self.app.message.set(f"Calibration saved and selected: {path}. Remove the marker/support before collection; keep the camera/base fixed.")
            self.close()
        except Exception as exc:
            self.status.set(str(exc))

    def process_frame(self, sample, detector, pose, lines):
        observation = None
        error = ""
        try:
            observation = detector.detect(sample.value["rgb"], sample.value["info"])
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
        try:
            image = draw_overlay(sample.value["rgb"], observation, sample.value["info"], detector.length, pose, lines)
        except (ValueError, RuntimeError):
            image = sample.value["rgb"]
        return observation, image, error

    def refresh(self):
        if self.closed:
            return
        from PIL import Image, ImageTk
        try:
            if self.future is not None and self.future.done():
                future, self.future = self.future, None
                observation, image, error = future.result()
                if time.monotonic()-self.pending_sample.timestamp <= self.app.settings["max_age_ms"]/1000:
                    picture = Image.fromarray(image)
                    picture.thumbnail((max(200, self.preview.winfo_width()-4), max(180, self.preview.winfo_height()-4)))
                    photo = ImageTk.PhotoImage(picture)
                    self.preview.configure(image=photo, text="")
                    self.preview.image = photo
                    if error:
                        self.status.set(error)
                    else:
                        self.status.set(f"Marker detected · reprojection RMS {observation.reprojection_px:.3f} px · "
                                        "axes: X red, Y green, Z blue; cyan: projected hand joints")
                    if self.capturing and self.pending_sample.timestamp > self.started:
                        if camera_signature(self.pending_sample.value["info"]) != camera_signature(self.info):
                            raise ValueError("Camera/profile changed during capture; recapture")
                        if observation is not None:
                            self.observations.append(observation)
                            self.quality.set(f"Accepted {len(self.observations)} / 30 distinct frames")
                            if len(self.observations) == 30:
                                self.stop_capture()
                                self.result = solve_calibration(self.observations, self.reference_pose, self.info, self.detector, self.hand)
                                if self.reference_mode.get() == PALM_PRESET_LABEL:
                                    self.result["camera_calibration"]["marker"]["placement"] = self.palm_reference.copy()
                                quality = self.result["camera_calibration"]["quality"]
                                self.quality.set(f"{quality['inliers']}/30 inliers · RMS: {quality['reprojection_rms_px']:.3f} px, "
                                    f"{quality['translation_rms_m']*1000:.2f} mm, {quality['rotation_rms_deg']:.2f} deg. "
                                    "Inspect the cyan hand projection before saving; joint chains are inside the hand surfaces.")
                                self.save_button.configure(state="normal")
            if self.capturing and time.monotonic()-self.started > 20:
                self.stop_capture()
                self.quality.set("Capture timed out. Correct the detection message and capture again.")
            if self.future is None:
                sample = self.app.bus.latest("realsense")
                if sample is None or time.monotonic()-sample.timestamp > self.app.settings["max_age_ms"]/1000:
                    self.preview.configure(image="", text="RealSense is disconnected or stale")
                    self.preview.image = None
                elif sample.timestamp != self.last_stamp:
                    key = self.marker_settings()
                    if key != self.config_key:
                        self.detector, self.config_key = MarkerDetector(*key), key
                    self.last_stamp = sample.timestamp
                    lines = []
                    joint = self.app.bus.latest("joint")
                    if joint and abs(joint.timestamp-sample.timestamp) <= self.app.settings["sync_tolerance_ms"]/1000:
                        _, lines = self.app.kinematics.evaluate(joint.value["q"])
                    pose = None if self.result is None else self.result["realsense_pose"]
                    self.pending_sample = sample
                    self.future = self.app.jobs.submit(self.process_frame, sample, self.detector, pose, lines)
        except Exception as exc:
            self.status.set(str(exc))
            if self.capturing:
                self.stop_capture()
            self.quality.set("Capture again after correcting the error")
        self.window.after(100, self.refresh)

    def close(self):
        self.closed = True
        if self.future is not None:
            self.future.cancel()
        self.app.calibration_dialog = None
        self.window.destroy()
