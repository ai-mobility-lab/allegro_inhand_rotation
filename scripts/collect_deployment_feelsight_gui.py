#!/usr/bin/env python3
"""Deploy an Allegro rotation policy and collect synchronized raw Feelsight episodes.

Run from the ROS deployment environment, for example:
  python scripts/collect_deployment_feelsight_gui.py --checkpoint outputs/.../best.pth
See docs/deployment_feelsight_gui.md for dependencies and dataset conventions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import queue
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np

from scripts.dataset_collection.deployment_capture import HandKinematics, Recorder, SampleBus
from scripts.dataset_collection.deployment_devices import PolicyWorker, SensorHub
from scripts.dataset_collection.conventions import FINGER_NAMES
from scripts.dataset_collection.camera_settings import DEFAULT_CAMERA_SETTINGS, DIGIT_RESOLUTIONS, parse_resolution
from scripts.dataset_collection.aruco_calibration import check_calibration_context, hand_signature, rigid_transform

DEFAULTS = dict(
    checkpoint="outputs/LeftAllegroHandDigitContactHora/cylinder_gq_10_1/stage2_nn/best.pth",
    output_dir="data/feelsight_real", object_name="object",
    digits=dict.fromkeys(FINGER_NAMES, ""), realsense_enabled=True, realsense_serial="",
    record_hz=20.0, sync_tolerance_ms=50.0, max_age_ms=250.0, calibration_file="",
    realsense_frame_timeout_s=10.0,
    require_camera_calibration=True,
    **DEFAULT_CAMERA_SETTINGS,
)


def absolute(path):
    result = Path(path).expanduser()
    return result if result.is_absolute() else REPO / result


def validate_settings(settings):
    timeout = settings.get("realsense_frame_timeout_s", 10.0)
    if not np.isfinite(timeout) or timeout < 1:
        raise ValueError("RealSense frame stall timeout must be finite and at least 1 second")
    if settings.get("digit_resolution", "QVGA") not in DIGIT_RESOLUTIONS:
        raise ValueError("DIGIT resolution must be QVGA or VGA")
    for key in ("realsense_rgb_resolution", "realsense_depth_resolution"):
        parse_resolution(settings.get(key, "640x480"))
    for key in ("record_hz", "sync_tolerance_ms", "max_age_ms"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if settings["sync_tolerance_ms"] > settings["max_age_ms"]:
        raise ValueError("Synchronization tolerance must not exceed maximum sample age")
    serials = [settings["digits"][f] for f in FINGER_NAMES if settings["digits"][f]]
    if len(serials) != len(set(serials)):
        raise ValueError("Each DIGIT serial must belong to exactly one finger")


def calibration_from(settings):
    path = settings["calibration_file"]
    if not path:
        return {}
    calibration = json.loads(absolute(path).read_text())
    if "realsense_pose" in calibration:
        rigid_transform(calibration["realsense_pose"], "realsense_pose (OpenGL camera-to-hand-base)")
    if "digit_info" in calibration:
        digit = calibration["digit_info"]
        intr = digit["intrinsics"]
        values = [intr[k] for k in ("w", "h", "fx", "fy", "cx", "cy")]
        if not np.isfinite(values).all() or min(values[:4]) <= 0:
            raise ValueError("Invalid DIGIT camera intrinsics")
        native_width, native_height = DIGIT_RESOLUTIONS[settings.get("digit_resolution", "QVGA")]
        if (intr["w"], intr["h"]) != (native_height, native_width):
            raise ValueError(f"DIGIT calibration must match the saved portrait resolution {native_height}x{native_width}")
        if not np.isfinite(digit["depth_scale"]) or digit["depth_scale"] <= 0 or not np.isfinite(digit["cam_dist"]):
            raise ValueError("Invalid DIGIT depth calibration")
    return calibration


def compose_config(task, overrides):
    from hydra import compose, initialize_config_dir
    from scripts.dataset_collection.deployment_config import register_resolvers
    register_resolvers()
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose(config_name="config", overrides=[f"task={task}", *overrides])


def configured_kinematics(config):
    side = config.deployment.hand_side
    if side is None:
        side = "left" if ("left" in config.task.env.asset.handAsset.lower()
                          or config.task.name.startswith("Left")) else "right"
    urdf = str(absolute(config.task.env.asset.handAsset))
    return urdf, HandKinematics(urdf, side)


class CollectionGUI:
    def __init__(self, root, args, config, settings):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from omegaconf import OmegaConf

        self.root, self.args, self.config, self.settings = root, args, config, settings
        self.tk, self.ttk = tk, ttk
        self.events = queue.Queue()
        self.bus = SampleBus()
        self.sensors = SensorHub(self.bus)
        self.jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gui-settings")
        self.recorder = Recorder(self.bus, self.events)
        self.recorder.start()
        self.urdf, self.kinematics = configured_kinematics(config)
        self.config_snapshot = OmegaConf.to_container(config, resolve=True)
        self.policy = None if args.preview_only else PolicyWorker(
            config, args.device or config.rl_device, args.policy_hz, self.bus, self.events,
            max_age=settings["max_age_ms"]/1000)
        if self.policy:
            self.policy.start()
        self.busy = False
        self.closing = False
        self.calibration_dialog = None
        self.last_images = {}
        self.last_joint = None
        root.title("Allegro deployment · Feelsight collection")
        root.geometry("1320x920")
        root.minsize(1100, 800)
        root.protocol("WM_DELETE_WINDOW", self.close)

        outer = ttk.Frame(root, padding=10)
        outer.pack(fill="both", expand=True)
        toolbar = ttk.Frame(outer)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Policy checkpoint").pack(side="left")
        self.checkpoint = tk.StringVar(value=settings["checkpoint"])
        self.checkpoint_entry = ttk.Entry(toolbar, textvariable=self.checkpoint)
        self.checkpoint_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.load_button = ttk.Button(toolbar, text="Browse & load…", command=self.browse_checkpoint)
        self.load_button.pack(side="left")
        self.reload_button = ttk.Button(toolbar, text="Load path", command=self.load_checkpoint)
        self.reload_button.pack(side="left", padx=5)
        self.settings_button = ttk.Button(toolbar, text="Settings…", command=self.show_settings)
        self.settings_button.pack(side="left")
        self.calibration_button = ttk.Button(toolbar, text="Calibrate camera…", command=self.calibrate_camera)
        self.calibration_button.pack(side="left", padx=(5, 0))

        policy_bar = ttk.Frame(outer, padding=(0, 8))
        policy_bar.pack(fill="x")
        self.policy_buttons = []
        for label, command in (("Reset grasp", "reset"), ("Start rotation", "start"), ("Pause rotation", "pause")):
            button = ttk.Button(policy_bar, text=label, command=lambda c=command: self.policy_command(c))
            button.pack(side="left", padx=(0, 6))
            self.policy_buttons.append(button)
        self.policy_status = tk.StringVar(value="Preview only" if not self.policy else "Loading…")
        ttk.Label(policy_bar, textvariable=self.policy_status).pack(side="left", padx=10)

        destination = ttk.Frame(outer)
        destination.pack(fill="x")
        ttk.Label(destination, text="Save folder").pack(side="left")
        self.output = tk.StringVar(value=settings["output_dir"])
        self.output_entry = ttk.Entry(destination, textvariable=self.output)
        self.output_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.folder_button = ttk.Button(destination, text="Choose…", command=self.choose_output)
        self.folder_button.pack(side="left")
        ttk.Label(destination, text="Object").pack(side="left", padx=(12, 4))
        self.object_name = tk.StringVar(value=settings["object_name"])
        self.object_entry = ttk.Entry(destination, textvariable=self.object_name, width=22)
        self.object_entry.pack(side="left")
        record_bar = ttk.Frame(outer, padding=(0, 8))
        record_bar.pack(fill="x")
        self.record_buttons = {}
        for label, command in (("Start / resume collection", "start"), ("Pause collection", "pause"),
                               ("Save episode", "save"), ("Cancel episode", "cancel")):
            button = ttk.Button(record_bar, text=label, command=lambda c=command: self.record(c))
            button.pack(side="left", padx=(0, 6))
            self.record_buttons[command] = button
        self.record_status = tk.StringVar(value="No active episode")
        ttk.Label(outer, textvariable=self.record_status).pack(anchor="w")
        self.calibration_status = tk.StringVar()
        ttk.Label(outer, textvariable=self.calibration_status).pack(anchor="w")

        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True, pady=8)
        hand_frame = ttk.LabelFrame(content, text=f"{self.kinematics.side.title()} Allegro · URDF forward kinematics")
        hand_frame.pack(side="left", fill="both", expand=True)
        figure = Figure(figsize=(5.4, 6.0), dpi=95)
        self.hand_ax = figure.add_subplot(211, projection="3d")
        self.angle_ax = figure.add_subplot(212)
        self.canvas = FigureCanvasTkAgg(figure, master=hand_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.hand_ax.set(xlim=(-.10, .15), ylim=(-.12, .12), zlim=(-.05, .22),
                         xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        self.hand_ax.view_init(elev=25, azim=-125)
        self.hand_ax.set_title("Waiting for Allegro feedback")
        self.current_lines = [self.hand_ax.plot([], [], [], "o-", color="#2586cf", lw=3,
                              label="Measured" if i == 0 else None)[0] for i in range(4)]
        self.target_lines = [self.hand_ax.plot([], [], [], "o--", color="#e89a31", lw=2,
                             label="Target" if i == 0 else None)[0] for i in range(4)]
        self.hand_ax.legend(loc="upper left")
        self.q_line, = self.angle_ax.plot(range(16), np.full(16, np.nan), "o-", color="#2586cf", label="Measured")
        self.t_line, = self.angle_ax.plot(range(16), np.full(16, np.nan), "o--", color="#e89a31", label="Target")
        self.angle_ax.set(ylim=(-.6, 1.9), xticks=range(16), ylabel="Joint angle (rad)",
                          xlabel="Index 0–3 · Middle 4–7 · Ring 8–11 · Thumb 12–15")
        self.angle_ax.grid(alpha=.2)
        figure.tight_layout()

        cameras = ttk.Frame(content, padding=(10, 0, 0, 0))
        cameras.pack(side="left", fill="both", expand=True)
        self.image_labels = {}
        self.image_status = {}
        for i, name in enumerate([*FINGER_NAMES, "realsense", "depth"]):
            frame = ttk.LabelFrame(cameras, text=(f"DIGIT · {name}" if i < 4 else "RealSense · " + ("RGB" if name == "realsense" else "depth")))
            frame.grid(row=i//2, column=i%2, sticky="nsew", padx=3, pady=3)
            self.image_labels[name] = ttk.Label(frame, text="not connected", anchor="center")
            self.image_labels[name].pack(fill="both", expand=True)
            self.image_status[name] = tk.StringVar(value="")
            ttk.Label(frame, textvariable=self.image_status[name], wraplength=240).pack(fill="x")
        for i in range(3):
            cameras.rowconfigure(i, weight=1, minsize=170)
        for i in range(2):
            cameras.columnconfigure(i, weight=1, minsize=240)
        self.message = tk.StringVar(value="Configure DIGIT serials in Settings. Blank serials are excluded from recording.")
        ttk.Label(outer, textvariable=self.message, wraplength=1250).pack(fill="x")
        self.apply_settings(settings)
        if self.policy:
            self.load_checkpoint()
        root.after(100, self.refresh)

    def persist(self):
        self.settings.update(checkpoint=self.checkpoint.get(), output_dir=self.output.get(), object_name=self.object_name.get())
        self.args.settings.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.args.settings.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.settings, indent=2))
        temporary.replace(self.args.settings)

    def apply_settings(self, settings):
        self.busy = True
        self.message.set("Connecting camera streams…")
        def apply():
            try:
                self.sensors.configure(settings)
                self.events.put(("settings", settings))
            except Exception as exc:
                self.events.put(("settings_error", str(exc)))
        self.jobs.submit(apply)

    def policy_command(self, command):
        if self.calibration_dialog is not None and command != "pause":
            self.message.set("Close camera calibration before commanding hand motion")
            return
        if self.policy:
            self.policy.submit(command)

    def calibrate_camera(self):
        try:
            if self.calibration_dialog is not None:
                self.calibration_dialog.window.lift()
                return
            if self.busy or self.recorder.writer is not None or not self.recorder.commands.empty():
                raise RuntimeError("Finish sensor setup and save/cancel the episode before calibrating")
            if self.policy and self.policy.loading:
                raise RuntimeError("Wait for checkpoint loading to finish before calibrating")
            self.sync_policy_config()
            if not self.settings["realsense_enabled"]:
                raise RuntimeError("Enable RealSense in Settings before calibrating")
            from scripts.dataset_collection.calibration_dialog import CalibrationDialog
            self.calibration_dialog = CalibrationDialog(self)
        except Exception as exc:
            self.message.set(str(exc))

    def browse_checkpoint(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(title="Policy checkpoint", filetypes=[("PyTorch checkpoint", "*.pth *.pt"), ("All files", "*")])
        if path:
            self.checkpoint.set(path)
            self.load_checkpoint()

    def load_checkpoint(self):
        if self.recorder.writer is not None or not self.recorder.commands.empty():
            self.message.set("Save or cancel the current episode before changing checkpoints")
            return
        if self.policy:
            try:
                self.policy.submit("pause")
                from scripts.dataset_collection.deployment_config import load_deployment_config
                path = absolute(self.checkpoint.get())
                if not path.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {path}")
                config, source = load_deployment_config(
                    path, self.args.overrides, explicit=self.args.training_config,
                    task=self.args.task, device=self.args.device)
                configured_kinematics(config)  # Validate the asset before replacing the policy.
                self.persist()
                self.policy.submit("load", dict(path=str(path), config=config, config_path=str(source)))
            except Exception as exc:
                self.message.set(str(exc))

    def sync_policy_config(self):
        """Commit GUI geometry/metadata only after the worker successfully loads."""
        if self.policy and not self.policy.loading and self.config is not self.policy.config:
            from omegaconf import OmegaConf
            self.urdf, self.kinematics = configured_kinematics(self.policy.config)
            self.config_snapshot = OmegaConf.to_container(self.policy.config, resolve=True)
            self.config = self.policy.config
            self.last_joint = None

    def choose_output(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(title="Dataset root", initialdir=str(absolute(self.output.get())))
        if path:
            self.output.set(path)

    def record(self, command):
        from tkinter import messagebox
        try:
            if command == "cancel" and not messagebox.askyesno("Cancel episode", "Delete all frames in the active, unsaved episode?"):
                return
            if command == "start":
                self.sync_policy_config()
                if self.calibration_dialog is not None:
                    raise RuntimeError("Finish camera calibration before collecting")
                if self.busy:
                    raise RuntimeError("Wait for sensor settings to finish")
                if self.policy is None or not self.policy.checkpoint or self.policy.loading or not self.policy.ready:
                    raise RuntimeError("Load and reset the policy before collecting")
                joint = self.bus.latest("joint")
                if joint is None or not np.isfinite(joint.value["target"]).all():
                    raise RuntimeError("Reset the policy to establish a commanded joint target")
                self.persist()
                settings = copy.deepcopy(self.settings)
                settings.update(policy_checkpoint=self.policy.checkpoint, urdf=self.urdf,
                                policy_training_config=self.policy.config_path,
                                deployment_config=self.config_snapshot, policy_hz=self.args.policy_hz)
                calibration = calibration_from(settings)
                if settings["realsense_enabled"] and (settings.get("require_camera_calibration", True)
                                                       or "realsense_pose" in calibration):
                    camera = self.bus.latest("realsense")
                    if camera is None or time.monotonic()-camera.timestamp > settings["max_age_ms"]/1000:
                        raise RuntimeError("Wait for fresh RealSense frames before checking calibration")
                    check_calibration_context(calibration, camera.value["info"], hand_signature(self.urdf, self.kinematics.side))
                self.recorder.submit(command, settings=settings, root=str(absolute(self.output.get())),
                    object_name=self.object_name.get().strip(), kinematics=self.kinematics,
                    calibration=calibration)
            else:
                self.recorder.submit(command)
        except Exception as exc:
            self.message.set(str(exc))

    def show_settings(self):
        tk, ttk = self.tk, self.ttk
        dialog = tk.Toplevel(self.root)
        dialog.title("Capture settings")
        dialog.transient(self.root)
        dialog.grab_set()
        fields = {}
        resolution_fields = {}
        labels = [(f"digits.{f}", f"DIGIT {f} serial (blank = disabled)") for f in FINGER_NAMES]
        labels += [("realsense_serial", "RealSense serial (blank = detect single camera)"),
                   ("digit_resolution", "DIGIT resolution (all fingers, 30 fps)"),
                   ("realsense_rgb_resolution", "RealSense RGB resolution (width x height, 30 fps)"),
                   ("realsense_depth_resolution", "RealSense native depth resolution (30 fps)"),
                   ("realsense_frame_timeout_s", "RealSense frame stall timeout (seconds)"),
                   ("record_hz", "Maximum recording rate (Hz)"),
                   ("sync_tolerance_ms", "Maximum inter-source skew (ms)"),
                   ("max_age_ms", "Maximum sample age / feedback timeout (ms)"),
                   ("calibration_file", "Camera / DIGIT calibration JSON path")]
        for row, (key, label) in enumerate(labels):
            value = self.settings["digits"][key.split(".")[1]] if key.startswith("digits.") else self.settings[key]
            ttk.Label(dialog, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=5)
            if key in ("realsense_rgb_resolution", "realsense_depth_resolution"):
                width, height = parse_resolution(value)
                dimensions = (tk.StringVar(value=str(width)), tk.StringVar(value=str(height)))
                resolution_fields[key] = dimensions
                widget = ttk.Frame(dialog)
                for name, variable in zip(("Width", "Height"), dimensions):
                    ttk.Label(widget, text=name).pack(side="left", padx=(0, 5))
                    ttk.Entry(widget, textvariable=variable, width=10).pack(side="left", padx=(0, 15))
            else:
                fields[key] = tk.StringVar(value=str(value))
                if key == "digit_resolution":
                    widget = ttk.Combobox(dialog, textvariable=fields[key], values=("QVGA", "VGA"),
                                          width=46, state="readonly")
                else:
                    widget = ttk.Entry(dialog, textvariable=fields[key], width=48)
            widget.grid(row=row, column=1, padx=10, pady=5)
        enabled = tk.BooleanVar(value=self.settings["realsense_enabled"])
        ttk.Checkbutton(dialog, text="Enable RealSense (required for recording when enabled)", variable=enabled).grid(row=len(labels), columnspan=2, sticky="w", padx=10)
        require_calibration = tk.BooleanVar(value=self.settings.get("require_camera_calibration", True))
        ttk.Checkbutton(dialog, text="Require camera calibration for RGB-D collection (uncheck only for uncalibrated raw capture)",
                        variable=require_calibration).grid(row=len(labels)+1, columnspan=2, sticky="w", padx=10)
        error = tk.StringVar()
        ttk.Label(dialog, text="Enter RealSense width and height in pixels. The camera must support the mode at 30 fps.\n"
                  "Depth is aligned and saved at the RGB resolution.\n"
                  "DIGIT: QVGA = 320x240, VGA = 640x480; saved images use portrait orientation.",
                  wraplength=750).grid(row=len(labels)+2, columnspan=2, padx=10, pady=5)
        ttk.Label(dialog, textvariable=error, wraplength=650).grid(row=len(labels)+3, columnspan=2, padx=10)
        def apply():
            try:
                if self.recorder.writer is not None or not self.recorder.commands.empty():
                    raise RuntimeError("Save or cancel the episode before changing settings")
                settings = copy.deepcopy(self.settings)
                for key, variable in fields.items():
                    value = variable.get().strip()
                    if key.startswith("digits."):
                        settings["digits"][key.split(".")[1]] = value
                    else:
                        settings[key] = float(value) if key in ("record_hz", "sync_tolerance_ms", "max_age_ms", "realsense_frame_timeout_s") else value
                for key, (width, height) in resolution_fields.items():
                    settings[key] = f"{width.get().strip()}x{height.get().strip()}"
                settings["realsense_enabled"] = enabled.get()
                settings["require_camera_calibration"] = require_calibration.get()
                validate_settings(settings)
                calibration_from(settings)
                self.apply_settings(settings)
                dialog.destroy()
            except Exception as exc:
                error.set(str(exc))
        ttk.Button(dialog, text="Apply and reconnect", command=apply).grid(row=len(labels)+4, columnspan=2, pady=12)

    def refresh_images(self):
        from PIL import Image, ImageTk
        from matplotlib import colormaps
        now = time.monotonic()
        for name, label in self.image_labels.items():
            source = "realsense" if name == "depth" else name
            sample = self.bus.latest(source)
            if sample is None or now-sample.timestamp > self.settings["max_age_ms"]/1000:
                description = self.bus.description(source)
                text = "waiting for frames" if description.startswith("Waiting for RealSense") else "not connected"
                label.configure(image="", text=text if sample is None else "stale stream")
                label.image = None
                self.last_images.pop(name, None)
                self.image_status[name].set(self.bus.description(source) if sample is None else "No fresh frames")
                continue
            if self.last_images.get(name) == sample.timestamp:
                continue
            self.last_images[name] = sample.timestamp
            if name == "depth":
                depth = -sample.value["depth"]
                rgb = (colormaps["turbo"](np.clip(depth/1.5, 0, 1))[..., :3]*255).astype(np.uint8)
                rgb[depth <= 0] = 0
            else:
                rgb = sample.value["rgb"]
            picture = Image.fromarray(rgb)
            picture.thumbnail((max(100, label.winfo_width()-4), max(100, label.winfo_height()-4)))
            photo = ImageTk.PhotoImage(picture)
            label.configure(image=photo, text="")
            label.image = photo
            serial = sample.device.get("serial", "")
            self.image_status[name].set(f"{serial} · {rgb.shape[1]}x{rgb.shape[0]} · {'0–1.5 m' if name == 'depth' else 'connected'}")

    def refresh_hand(self):
        sample = self.bus.latest("joint")
        if sample is None or time.monotonic()-sample.timestamp > self.settings["max_age_ms"]/1000:
            title = "Allegro not connected / feedback stale"
            if self.hand_ax.get_title() != title:
                self.hand_ax.set_title(title)
                self.canvas.draw_idle()
            return
        if sample.timestamp == self.last_joint:
            return
        self.last_joint = sample.timestamp
        q, target = sample.value["q"], sample.value["target"]
        _, lines = self.kinematics.evaluate(q)
        for artist, points in zip(self.current_lines, lines):
            artist.set_data_3d(points[:, 0], points[:, 1], points[:, 2])
        if np.isfinite(target).all():
            _, lines = self.kinematics.evaluate(target)
            for artist, points in zip(self.target_lines, lines):
                artist.set_data_3d(points[:, 0], points[:, 1], points[:, 2])
        self.q_line.set_ydata(q)
        self.t_line.set_ydata(target)
        self.hand_ax.set_title("Measured and commanded hand configurations")
        self.canvas.draw_idle()

    def refresh(self):
        if self.closing:
            return
        try:
            self.sync_policy_config()
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "settings":
                    self.settings, self.busy = payload, False
                    if self.policy:
                        self.policy.max_age = payload["max_age_ms"]/1000
                    self.persist()
                    self.message.set("Settings saved. Configured sensors must all be fresh to record.")
                elif kind == "settings_error":
                    self.busy = False
                    self.message.set(payload)
                else:
                    self.message.set(payload)
        except queue.Empty:
            pass
        except Exception as exc:
            self.message.set(str(exc))
        active = self.recorder.writer is not None or not self.recorder.commands.empty()
        calibrating = self.calibration_dialog is not None
        disabled = active or self.busy or calibrating
        for widget in (self.settings_button, self.output_entry, self.folder_button, self.object_entry, self.calibration_button):
            widget.configure(state="disabled" if disabled else "normal")
        for widget in (self.load_button, self.reload_button, self.checkpoint_entry):
            widget.configure(state="disabled" if active or calibrating or not self.policy or self.policy.loading else "normal")
        for button in self.policy_buttons:
            button.configure(state="normal" if self.policy and not calibrating else "disabled")
        self.record_buttons["start"].configure(state="disabled" if self.busy or calibrating or not self.policy or self.policy.loading or self.recorder.state in ("recording", "saving") else "normal")
        for name in ("pause", "save", "cancel"):
            self.record_buttons[name].configure(state="normal" if active and self.recorder.state != "saving" else "disabled")
        self.policy_status.set(
            f"{self.policy.status} · late ticks {self.policy.late_ticks} · feedback pauses {self.policy.feedback_pauses}"
            if self.policy else "Preview only — policy disconnected")
        self.record_status.set(f"Collection: {self.recorder.state} · {self.recorder.status}")
        calibration_path = self.settings.get("calibration_file", "")
        self.calibration_status.set(f"Calibration file: {calibration_path}" if calibration_path else
            ("Camera calibration required before RGB-D collection · Calibrate camera…" if self.settings.get("require_camera_calibration", True)
             else "Uncalibrated raw capture enabled · camera pose will be unavailable"))
        try:
            self.refresh_images()
            self.refresh_hand()
        except Exception as exc:
            self.message.set(f"Preview error: {exc}")
        self.root.after(100, self.refresh)

    def close(self):
        from tkinter import messagebox
        if self.recorder.writer is not None or not self.recorder.commands.empty():
            self.recorder.submit("pause")
            messagebox.showinfo("Active episode", "Collection paused. Save or cancel the episode before closing.")
            return
        self.closing = True
        if self.calibration_dialog is not None:
            self.calibration_dialog.close()
        if self.policy:
            self.policy.submit("close")
        self.recorder.submit("close")
        self.message.set("Stopping workers…")
        def shutdown():
            try:
                self.sensors.close()
            finally:
                if self.policy:
                    self.policy.join()
                self.recorder.join()
        future = self.jobs.submit(shutdown)
        def finish():
            if future.done():
                self.jobs.shutdown(wait=False)
                self.root.destroy()
            else:
                self.root.after(100, finish)
        self.root.after(100, finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", type=Path, default=REPO / "configs/feelsight_deployment.local.json")
    parser.add_argument("--checkpoint", help="Override the saved/default checkpoint; loaded on startup")
    parser.add_argument("--training-config", "--training_config", type=Path,
                        help="Training snapshot YAML; otherwise discover it beside the checkpoint or in its run folder")
    parser.add_argument("--task", default=None,
                        help="Optional check against the saved training task; preview default: LeftAllegroHandDigitContactHora")
    parser.add_argument("--device", help="Policy device, e.g. cpu or cuda:0; defaults to rl_device")
    parser.add_argument("--policy-hz", type=float, default=20.0)
    parser.add_argument("--preview-only", action="store_true", help="Camera previews/settings without loading ROS or policy")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. deployment.grasp_cache_name=allegro_left")
    args = parser.parse_args()
    args.settings = args.settings.expanduser().resolve()
    if not np.isfinite(args.policy_hz) or args.policy_hz <= 0:
        parser.error("--policy-hz must be finite and positive")
    settings = copy.deepcopy(DEFAULTS)
    if args.settings.exists():
        saved = json.loads(args.settings.read_text())
        settings.update(saved)
        settings["digits"] = {**DEFAULTS["digits"], **saved.get("digits", {})}
    if args.checkpoint:
        settings["checkpoint"] = args.checkpoint
    validate_settings(settings)
    calibration_from(settings)
    # Bootstrap previews even if the saved checkpoint is missing. Each policy
    # load independently reads its own training snapshot and applies overrides.
    config = compose_config(args.task or "LeftAllegroHandDigitContactHora",
                            args.overrides if args.preview_only else [])
    import tkinter as tk
    root = tk.Tk()
    app = CollectionGUI(root, args, config, settings)
    try:
        root.mainloop()
    finally:
        if not app.closing:
            if app.policy:
                app.policy.submit("close")
            app.recorder.submit("close")
            app.sensors.close()
            app.jobs.shutdown(wait=True)


if __name__ == "__main__":
    main()
