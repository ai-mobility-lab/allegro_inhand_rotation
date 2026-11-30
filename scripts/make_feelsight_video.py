#!/usr/bin/env python3
"""Combine a saved Feelsight episode into an RGB/depth/mask montage MP4."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dataset_collection.conventions import FINGER_NAMES
from dataset_collection.video import render_episode_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path, help="Episode directory containing realsense/ and allegro/")
    parser.add_argument("--output", "-o", type=Path, help="Output MP4 (default: EPISODE_DIR/episode.mp4)")
    parser.add_argument("--camera", help="Scene camera folder name (default: front, or first available)")
    parser.add_argument("--fps", type=float, default=20.0, help="Playback frame rate (default: 20)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output video")
    args = parser.parse_args()

    try:
        episode = args.episode_dir.expanduser().resolve()
        if not episode.is_dir():
            raise ValueError(f"Episode directory does not exist: {episode}")
        if not np.isfinite(args.fps) or args.fps <= 0:
            raise ValueError("--fps must be finite and positive")
        output = args.output.expanduser().resolve() if args.output else episode / "episode.mp4"
        if output.suffix.lower() != ".mp4":
            raise ValueError("--output must have an .mp4 extension")
        if output.exists() and not args.overwrite:
            raise ValueError(f"Output already exists: {output}; use --overwrite to replace it")

        cameras = sorted(p.parent.name for p in (episode / "realsense").glob("*/image") if p.is_dir())
        if not cameras:
            raise ValueError(f"No realsense/<camera>/image directories in {episode}")
        camera = args.camera or ("front" if "front" in cameras else cameras[0])
        if camera not in cameras:
            raise ValueError(f"Unknown camera {camera!r}; available: {', '.join(cameras)}")
        scene = episode / "realsense" / camera
        with np.load(scene / "depth.npz", allow_pickle=False) as archive:
            depth = archive["depth"]
            scale = float(archive["depth_scale"]) if "depth_scale" in archive else 1.0
        if depth.ndim != 3 or not len(depth):
            raise ValueError(f"Expected nonempty scene depth with shape (frames, height, width), got {depth.shape}")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scene depth_scale must be finite and positive")
        depth = depth.astype(np.float32) / scale

        # Validate synchronization before encoding; never silently drop missing frames.
        streams = [scene / "image", scene / "seg"]
        streams += [episode / "allegro" / finger / kind
                    for finger in FINGER_NAMES for kind in ("image", "depth", "mask")]
        expected = {f"{i}.jpg" for i in range(len(depth))}
        for stream in streams:
            actual = {p.name for p in stream.glob("*.jpg")}
            if actual != expected:
                missing = sorted(expected - actual, key=lambda name: int(Path(name).stem))
                extra = sorted(actual - expected)
                raise ValueError(f"Frames in {stream} must be 0.jpg through {len(depth)-1}.jpg; "
                                 f"missing: {missing[:5]}, unexpected: {extra[:5]}")
        print(f"Rendering {len(depth)} frames at {args.fps:g} FPS using camera {camera!r}", flush=True)
        result = render_episode_video(episode, depth, args.fps, camera, output)
        print(f"Saved {result}")
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
