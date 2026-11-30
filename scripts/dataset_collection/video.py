"""Shared RGB/depth/mask montage renderer; no simulator dependencies."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .conventions import FINGER_NAMES


def render_episode_video(episode_dir, depth_frames, fps, camera_name, output_path=None):
    """Render zero-indexed JPEG streams with synchronized negative-z scene depth."""
    episode_dir = Path(episode_dir)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video fps must be finite and positive")
    if not len(depth_frames):
        raise ValueError("Cannot render an empty episode")
    # Compute a fixed range without stacking another full episode in memory.
    lower, upper = np.inf, -np.inf
    for frame in depth_frames:
        valid = np.isfinite(frame) & (frame < 0)
        if valid.any():
            distance = -frame[valid]
            lower = min(lower, float(distance.min()))
            upper = max(upper, float(distance.max()))
    if not np.isfinite(lower):
        lower = upper = 0.0

    tile_w, tile_h, label_h = 320, 240, 28
    size = (tile_w * (1 + len(FINGER_NAMES)), (tile_h + label_h) * 3)
    path = Path(output_path) if output_path is not None else episode_dir / "episode.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a fully closed video if reading or encoding fails.
    with tempfile.NamedTemporaryFile(prefix=f".{path.stem}.", suffix=".mp4", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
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
        for i in range(len(depth_frames)):
            canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            scene_dir = episode_dir / "realsense" / camera_name
            depth = depth_frames[i]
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
                finger_dir = episode_dir / "allegro" / finger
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
