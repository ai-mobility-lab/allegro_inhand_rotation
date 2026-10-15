# --------------------------------------------------------
# Writes one rollout episode to disk in the same layout as NeuralFeels'
# `feelsight` dataset (see e.g. neuralfeels/data/feelsight/015_peach/00/):
#
#   <object_name>/<episode_idx>/
#     data.pkl                                    -- object/allegro/digit_info/realsense/time
#     allegro/<finger>/{image,depth,mask}/<i>.jpg  -- per-finger DIGIT tactile frames
#     realsense/<camera_name>/image/<i>.jpg        -- external RGB frames, one <camera_name>
#     realsense/<camera_name>/seg/<i>.jpg          -- subtree per requested scene-camera view
#     realsense/<camera_name>/depth.npz            -- (see `sensors.SCENE_CAMERA_VIEW_NAMES`)
#
# Camera poses use OpenGL axes and metric depth is negative camera z.
# Tactile camera frames match NeuralFeels directly; RGB is saved without reprojection.
# --------------------------------------------------------

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from .conventions import FINGER_NAMES
from .legacy_tactile import projection_intrinsics, depth_encoding, rasterize, encode_depth


# (label substring to match in `idToLabels`, pixel value to paint) -- painted in order, so a
# later entry wins on an (impossible, in practice) id collision. Matches the real feelsight
# `realsense/seg` convention of 3 bands: 0=background, ~127=hand, ~255=object (see
# `neuralfeels/datasets/dataset.py`'s `round to nearest of {0, 127.5, 255}`).
DEFAULT_SEG_CLASSES = (("robot", 127), ("object", 255))


def scene_segmentation_image(seg_ids: np.ndarray, seg_info: dict | None, class_values=DEFAULT_SEG_CLASSES) -> np.ndarray:
    """Labeled uint8 segmentation image from a `TiledCamera`'s raw `instance_segmentation_fast` output.

    `seg_ids`: (H, W) or (H, W, 1) raw integer instance ids for one frame.
    `seg_info`: the corresponding `camera.data.info["instance_segmentation_fast"]` entry --
    a dict carrying an `idToLabels` mapping (Omniverse Replicator's instance-segmentation
    schema: `{"<id>": "<label>", ...}`).

    Unlabeled prims (no USD Semantics schema authored) all collapse into one shared id
    whose label is the literal string `"UNLABELLED"` -- a raw prim-path substring match
    against that never matches. Fixed by having `DatasetAllegroHandHoraEnv._build_object_cfg`
    tag the object's spawn cfg with `semantic_tags=[("class", "object")]` (and the main
    script tag `env_cfg.robot_cfg` with `[("class", "robot")]`), so their ids get real
    `"object"`/`"robot"` labels here to match against.

    Falls back to an all-background image (each distinct failure mode warned once) if the
    expected `idToLabels` key is missing, or if no id's label matches any `class_values`
    entry -- the latter dumps the raw `idToLabels` content so a mismatch on a different
    Isaac Sim/Replicator version is diagnosable from one run instead of guessing blind.
    """
    seg_ids = np.asarray(seg_ids)
    if seg_ids.ndim == 3:
        seg_ids = seg_ids[..., 0]
    out = np.zeros(seg_ids.shape, dtype=np.uint8)
    if not seg_info:
        return out
    id_to_labels = seg_info.get("idToLabels") if isinstance(seg_info, dict) else None
    if not id_to_labels:
        if not scene_segmentation_image._warned_missing:
            print(f"[dataset_collection] WARNING: no 'idToLabels' in segmentation info {list(seg_info.keys()) if isinstance(seg_info, dict) else seg_info!r} -- seg frames will be all-background.")
            scene_segmentation_image._warned_missing = True
        return out
    any_match = False
    for label_substr, pixel_value in class_values:
        ids = [int(k) for k, v in id_to_labels.items() if label_substr.lower() in str(v).lower()]
        if ids:
            any_match = True
            out[np.isin(seg_ids, ids)] = pixel_value
    if not any_match and not scene_segmentation_image._warned_no_match:
        print(f"[dataset_collection] WARNING: no id in idToLabels matched any of {class_values} -- idToLabels={id_to_labels!r} -- seg frames will be all-background.")
        scene_segmentation_image._warned_no_match = True
    return out


scene_segmentation_image._warned_missing = False
scene_segmentation_image._warned_no_match = False


class EpisodeWriter:
    """Accumulates one episode's frames/poses and writes them out in feelsight layout."""

    def __init__(self, object_root: Path, episode_idx: int, camera_names=("front",), jpg_quality: int = 92, joint_names=None):
        self.dir = Path(object_root) / f"{episode_idx:02d}"
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f"Refusing to mix frames with an existing episode: {self.dir}")
        self.camera_names = tuple(camera_names)
        self.jpg_quality = jpg_quality
        self.joint_names = joint_names

        for finger in FINGER_NAMES:
            for sub in ("image", "depth", "mask"):
                (self.dir / "allegro" / finger / sub).mkdir(parents=True, exist_ok=True)
        for camera_name in self.camera_names:
            (self.dir / "realsense" / camera_name / "image").mkdir(parents=True, exist_ok=True)
            (self.dir / "realsense" / camera_name / "seg").mkdir(parents=True, exist_ok=True)

        self.frame_idx = 0
        self.times: list[float] = []
        self.object_poses: list[np.ndarray] = []
        self.finger_poses: list[np.ndarray] = []
        self.joint_states: list[np.ndarray] = []
        self.base_pose: np.ndarray | None = None
        self.tactile_frames = []
        self.realsense_poses: dict[str, list[np.ndarray]] = {name: [] for name in self.camera_names}
        self.realsense_depth_frames: dict[str, list[np.ndarray]] = {name: [] for name in self.camera_names}

    @staticmethod
    def _save_gray(arr_uint8: np.ndarray, path: Path, quality: int = 95, rotate=False):
        if rotate:
            Image.fromarray(arr_uint8, mode="L").rotate(90, expand=True).save(path, quality=quality)
        else:
            Image.fromarray(arr_uint8, mode="L").save(path, quality=quality)

    @staticmethod
    def _save_rgb(arr_uint8: np.ndarray, path: Path, quality: int, rotate=False):
        if rotate:
            Image.fromarray(arr_uint8, mode="RGB").rotate(90, expand=True).save(path, quality=quality)
        else:
            Image.fromarray(arr_uint8, mode="RGB").save(path, quality=quality)

    def add_step(
        self,
        t: float,
        object_pose: np.ndarray,
        finger_poses: np.ndarray,
        joint_state: np.ndarray,
        base_pose: np.ndarray,
        tactile: dict,
        scene_frames: dict,
    ):
        """`scene_frames`: one `{"rgb", "depth", "seg", "cam_pose"}` dict per camera name in
        `self.camera_names` (see `dataset_collection.sensors.build_scene_camera_cfgs`)."""
        i = self.frame_idx
        self.times.append(t)
        self.object_poses.append(object_pose)
        self.finger_poses.append(finger_poses)
        self.joint_states.append(joint_state)
        self.tactile_frames.append(tactile)
        if self.base_pose is None:
            self.base_pose = base_pose

        for camera_name in self.camera_names:
            frame = scene_frames[camera_name]
            self._save_rgb(frame["rgb"], self.dir / "realsense" / camera_name / "image" / f"{i}.jpg", self.jpg_quality)
            self._save_gray(frame["seg"], self.dir / "realsense" / camera_name / "seg" / f"{i}.jpg")
            self.realsense_depth_frames[camera_name].append(np.asarray(frame["depth"], dtype=np.float32))
            self.realsense_poses[camera_name].append(frame["cam_pose"])

        self.frame_idx += 1

    def finalize(self, object_name: str, object_mesh, digit_info: dict, realsense_intrinsics: dict):
        if not self.frame_idx:
            raise ValueError("Cannot finalize an empty episode")
        intrinsics = digit_info.get("intrinsics")
        if intrinsics is None:  # Backward compatibility for virtual-camera samples.
            intrinsics = projection_intrinsics(self.tactile_frames, digit_info["image_size"])
        scale, cam_dist = depth_encoding(self.tactile_frames, digit_info["depth_scale"])
        # The stock loader computes depth_u8 / depth_scale + cam_dist. Reserve
        # byte zero for no contact and fit the remaining range without saturation.
        digit_info = dict(intrinsics=intrinsics, depth_scale=scale, cam_dist=cam_dist)
        for i, frame in enumerate(self.tactile_frames):
            for finger in FINGER_NAMES:
                sample = frame[finger]
                if "depth" in sample:
                    rgb, depth = sample["rgb"], sample["depth"]
                else:
                    rgb, depth = rasterize(sample, intrinsics)
                encoded, mask = encode_depth(depth, scale, cam_dist)
                self._save_rgb(rgb, self.dir / "allegro" / finger / "image" / f"{i}.jpg", self.jpg_quality)
                # OpenCV detects the codec from the header. Keep the filenames the
                # stock loader requires, but avoid JPEG damage to metric depth/masks.
                for sub, pixels in (("depth", encoded), ("mask", mask)):
                    Image.fromarray(pixels).save(self.dir / "allegro" / finger / sub / f"{i}.jpg", format="PNG")
        for camera_name in self.camera_names:
            depth_stack = np.stack(self.realsense_depth_frames[camera_name], axis=0)
            np.savez(
                self.dir / "realsense" / camera_name / "depth.npz",
                depth=depth_stack,
                depth_scale=np.float32(1.0),
            )

        data = {
            "object": {
                "name": object_name,
                "mesh": object_mesh,
                "pose": np.stack(self.object_poses, axis=0),
            },
            "allegro": {
                "finger_poses": self.finger_poses,
                "joint_state": np.stack(self.joint_states, axis=0).astype(np.float32),
                "base_pose": self.base_pose,
            },
            "digit_info": digit_info,
            "realsense": {
                camera_name: {
                    "depth_scale": 1.0,
                    "pose": np.stack(self.realsense_poses[camera_name], axis=0).astype(np.float32),
                    "intrinsics": realsense_intrinsics.get(camera_name, realsense_intrinsics),
                }
                for camera_name in self.camera_names
            },
            "time": np.asarray(self.times, dtype=np.float64),
        }
        if self.joint_names is not None:
            data["allegro"]["joint_names"] = list(self.joint_names)
        with open(self.dir / "data.pkl", "wb") as f:
            pickle.dump(data, f)

    def save_video(self, fps: float, camera_name: str | None = None) -> Path:
        """Save a synchronized RGB/depth/segmentation montage after ``finalize``.

        Columns are one RealSense view and every saved fingertip (NeuralFeels
        naming). Depth uses TURBO colors: RealSense distance is scaled over the
        whole episode; tactile depth uses the shared episode encoding, with
        zero/no contact black. Segmentation shows the saved scene labels and
        tactile contact masks. Tiles preserve each sensor's aspect ratio.
        """
        import cv2

        if not self.frame_idx or not (self.dir / "data.pkl").is_file():
            raise ValueError("Finalize a nonempty episode before saving its video")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video fps must be finite and positive")
        if camera_name is None:
            camera_name = "front" if "front" in self.camera_names else self.camera_names[0]
        if camera_name not in self.camera_names:
            raise ValueError(f"Video camera {camera_name!r} is not among {self.camera_names}")

        # Compute a fixed range without stacking another full episode in memory.
        lower, upper = np.inf, -np.inf
        for frame in self.realsense_depth_frames[camera_name]:
            valid = np.isfinite(frame) & (frame < 0)
            if valid.any():
                distance = -frame[valid]
                lower = min(lower, float(distance.min()))
                upper = max(upper, float(distance.max()))
        if not np.isfinite(lower):
            lower = upper = 0.0

        tile_w, tile_h, label_h = 320, 240, 28
        size = (tile_w * (1 + len(FINGER_NAMES)), (tile_h + label_h) * 3)
        path = self.dir / "episode.mp4"
        # Publish only a fully closed video if reading or encoding fails.
        temporary = self.dir / "episode.partial.mp4"
        video = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not video.isOpened():
            video.release()
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Could not open MP4 encoder; install OpenCV with FFmpeg support")

        def read_image(path, gray=False):
            pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
            if pixels is None:
                raise OSError(f"Could not read video frame: {path}")
            return pixels

        def color_depth(encoded, valid):
            pixels = cv2.applyColorMap(encoded, cv2.COLORMAP_TURBO)
            pixels[~valid] = 0
            return pixels

        def put_tile(canvas, pixels, row, column, label, nearest=False):
            h, w = pixels.shape[:2]
            scale = min(tile_w / w, tile_h / h)
            w, h = max(1, round(w * scale)), max(1, round(h * scale))
            pixels = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
            if pixels.ndim == 2:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
            x = column * tile_w
            y = row * (tile_h + label_h)
            cv2.putText(canvas, label, (x + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            x += (tile_w - w) // 2
            y += label_h + (tile_h - h) // 2
            canvas[y:y+h, x:x+w] = pixels

        try:
            for i in range(self.frame_idx):
                canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                scene_dir = self.dir / "realsense" / camera_name
                depth = self.realsense_depth_frames[camera_name][i]
                valid = np.isfinite(depth) & (depth < 0)
                encoded = np.zeros(depth.shape, dtype=np.uint8)
                encoded[valid] = np.clip((-depth[valid] - lower) / max(upper - lower, 1e-9) * 254 + 1, 1, 255).astype(np.uint8)
                scene_images = (
                    read_image(scene_dir / "image" / f"{i}.jpg"),
                    color_depth(encoded, valid),
                    read_image(scene_dir / "seg" / f"{i}.jpg", gray=True),
                )
                for row, (pixels, label) in enumerate(zip(scene_images, ("RGB", f"depth {lower:.3f}-{upper:.3f}m", "segmentation"))):
                    put_tile(canvas, pixels, row, 0, f"{camera_name}: {label}", nearest=row > 0)
                for column, finger in enumerate(FINGER_NAMES, start=1):
                    finger_dir = self.dir / "allegro" / finger
                    rgb = read_image(finger_dir / "image" / f"{i}.jpg")
                    encoded = read_image(finger_dir / "depth" / f"{i}.jpg", gray=True)
                    mask = read_image(finger_dir / "mask" / f"{i}.jpg", gray=True)
                    images = (rgb, color_depth(encoded, mask > 0), mask)
                    for row, (pixels, label) in enumerate(zip(images, ("RGB", "depth (encoded)", "contact mask"))):
                        put_tile(canvas, pixels, row, column, f"{finger}: {label}", nearest=row > 0)
                video.write(canvas)
        except BaseException:
            video.release()
            temporary.unlink(missing_ok=True)
            raise
        video.release()
        temporary.replace(path)
        return path
