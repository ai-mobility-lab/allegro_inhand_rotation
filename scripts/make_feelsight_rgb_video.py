#!/usr/bin/env python3
"""Create a front RealSense RGB video with four tactile RGB images below it.

Example (from the repository root):
    python3 scripts/make_feelsight_rgb_video.py data/feelsight_sim/ycb_016_pear_aug/00

Reads synchronized 0.jpg, 1.jpg, ... streams from realsense/front/image and
allegro/<finger>/image. The lower row is index, middle, ring, thumb. Images
retain their aspect ratios. Requires NumPy and OpenCV; no simulator is needed.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from dataset_collection.conventions import FINGER_NAMES


def frame_count(stream: Path) -> int:
    """Require a nonempty, contiguous sequence of zero-indexed JPEG frames."""
    names = {path.name for path in stream.glob("*.jpg") if path.is_file()}
    if not names:
        raise ValueError(f"No JPEG frames in {stream}")
    expected = {f"{i}.jpg" for i in range(len(names))}
    if names != expected:
        raise ValueError(f"Frames in {stream} must be numbered 0.jpg through {len(names) - 1}.jpg")
    return len(names)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return image


def fit_image(canvas: np.ndarray, image: np.ndarray, x: int, y: int, width: int, height: int) -> None:
    """Center an image in a panel with letterboxing rather than distortion."""
    source_h, source_w = image.shape[:2]
    scale = min(width / source_w, height / source_h)
    target_w, target_h = max(1, round(source_w * scale)), max(1, round(source_h * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
    x += (width - target_w) // 2
    y += (height - target_h) // 2
    canvas[y:y + target_h, x:x + target_w] = resized


def render_video(episode: Path, output: Path, fps: float, width: int) -> None:
    streams = [episode / "realsense" / "front" / "image"]
    streams += [episode / "allegro" / finger / "image" for finger in FINGER_NAMES]
    counts = [frame_count(stream) for stream in streams]
    if len(set(counts)) != 1:
        details = ", ".join(f"{stream.relative_to(episode)}={count}" for stream, count in zip(streams, counts))
        raise ValueError(f"Frame counts do not match: {details}")

    first = [read_image(stream / "0.jpg") for stream in streams]
    tile_w = width // len(FINGER_NAMES)
    scene_h = max(2, 2 * round(width * first[0].shape[0] / first[0].shape[1] / 2))
    tactile_h = max(2, 2 * math.ceil(max(tile_w * image.shape[0] / image.shape[1] for image in first[1:]) / 2))
    label_h = 28
    size = (width, scene_h + label_h + tactile_h)
    print(f"Rendering {counts[0]} frames at {fps:g} FPS, {size[0]}x{size[1]} pixels", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    # Only publish a completed video; failed reads leave no partial output file.
    with tempfile.TemporaryDirectory(prefix=".rgb_tactile_", dir=output.parent) as directory:
        temporary = Path(directory) / "video.mp4"
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        try:
            if not writer.isOpened():
                raise RuntimeError("Could not open MP4 encoder; OpenCV needs FFmpeg support")
            for index in range(counts[0]):
                images = first if index == 0 else [read_image(stream / f"{index}.jpg") for stream in streams]
                canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                fit_image(canvas, images[0], 0, 0, width, scene_h)
                for column, (finger, image) in enumerate(zip(FINGER_NAMES, images[1:])):
                    x = column * tile_w
                    cv2.putText(canvas, finger, (x + 8, scene_h + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    fit_image(canvas, image, x, scene_h + label_h, tile_w, tactile_h)
                writer.write(canvas)
        finally:
            writer.release()
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("MP4 encoder did not produce a video")
        temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode_dir", type=Path, help="Sequence directory containing realsense/ and allegro/")
    parser.add_argument("--output", "-o", type=Path, help="Output MP4 (default: EPISODE_DIR/episode_rgb_tactile.mp4)")
    parser.add_argument("--fps", type=float, default=20, help="Playback frame rate (default: 20)")
    parser.add_argument("--width", type=int, default=960, help="Video width, a positive multiple of 8 (default: 960)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output video")
    args = parser.parse_args()
    try:
        episode = args.episode_dir.expanduser().resolve()
        if not episode.is_dir():
            raise ValueError(f"Episode directory does not exist: {episode}")
        if not math.isfinite(args.fps) or args.fps <= 0:
            raise ValueError("--fps must be finite and positive")
        if args.width <= 0 or args.width % 8:
            raise ValueError("--width must be a positive multiple of 8")
        output = args.output.expanduser().resolve() if args.output else episode / "episode_rgb_tactile.mp4"
        if output.suffix.lower() != ".mp4":
            raise ValueError("--output must have an .mp4 extension")
        if output.exists() and not args.overwrite:
            raise ValueError(f"Output already exists: {output}; use --overwrite to replace it")
        render_video(episode, output, args.fps, args.width)
        print(f"Saved {output}")
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
