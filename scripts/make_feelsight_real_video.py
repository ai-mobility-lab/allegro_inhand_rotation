#!/usr/bin/env python3
"""Show a real FeelSight episode as RGB + projected hand, depth, and four DIGIT images.

Example (from the repository root):
    python3 scripts/make_feelsight_real_video.py data/feelsight_real/ycb_014_lemon/00

Uses saved calibration, measured joints, and the capture URDF. Playback follows
recorded timestamps, holding synchronized samples on a constant-FPS video grid.
Requires NumPy, SciPy, Pillow and OpenCV; no simulator, ROS or hardware is needed.
Only load trusted recordings: episode metadata uses Python pickle.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import zipfile

import cv2

from dataset_collection.real_video import render_real_video


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode_dir", type=Path, help="Episode containing data.pkl, realsense/ and allegro/")
    parser.add_argument("--output", "-o", type=Path, help="Default: EPISODE_DIR/episode_real.mp4")
    parser.add_argument("--camera", help="Camera folder (default: front, or first available)")
    parser.add_argument("--fps", type=float, default=20., help="Output FPS; preserves recorded timing (default: 20)")
    parser.add_argument("--width", type=int, default=1280, help="Video width; multiple of 8, >=640 (default: 1280)")
    parser.add_argument("--depth-near", type=float, default=.1, help="Depth color range minimum, meters (default: 0.1)")
    parser.add_argument("--depth-far", type=float, default=1., help="Depth color range maximum, meters (default: 1.0)")
    parser.add_argument("--urdf", type=Path, help="Relocated capture URDF; must match recorded calibration hash")
    parser.add_argument("--max-frames", type=int, help="Preview only the first N recorded samples")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output video")
    args = parser.parse_args()
    try:
        episode = args.episode_dir.expanduser().resolve()
        if not episode.is_dir():
            raise ValueError(f"Episode directory does not exist: {episode}")
        output = args.output.expanduser().resolve() if args.output else episode / "episode_real.mp4"
        if output.suffix.lower() != ".mp4":
            raise ValueError("--output must have an .mp4 extension")
        if output.exists() and not args.overwrite:
            raise ValueError(f"Output already exists: {output}; use --overwrite to replace it")
        render_real_video(episode, output, camera=args.camera, fps=args.fps, width=args.width,
                          near=args.depth_near, far=args.depth_far, urdf=args.urdf, max_frames=args.max_frames)
        print(f"Saved {output}")
    except (ValueError, OSError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError,
            zipfile.BadZipFile, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
