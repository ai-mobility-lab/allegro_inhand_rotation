"""Tactile contact-area statistics from saved feelsight-style DIGIT contact masks.

A frame's contact area is the fraction of white (contact) pixels in
`allegro/<finger>/mask/<i>.jpg`. Masks are written as 0/255 images; pixels above
127 count as contact, which also tolerates JPEG noise in real feelsight masks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .conventions import FINGER_NAMES

CONTACT_AREA_FILENAME = "contact_area.json"


def mask_frame_count(episode_dir: Path, finger: str) -> int:
    """Number of mask frames for one finger; requires them to be 0.jpg..N-1.jpg."""
    mask_dir = Path(episode_dir) / "allegro" / finger / "mask"
    stems = sorted(int(p.stem) for p in mask_dir.glob("*.jpg") if p.stem.isdigit())
    if stems != list(range(len(stems))):
        raise ValueError(f"Mask frames in {mask_dir} must be numbered 0.jpg through {len(stems) - 1}.jpg")
    return len(stems)


def contact_ratio(mask_path: Path) -> float:
    mask = np.asarray(Image.open(mask_path).convert("L"))
    return float(np.count_nonzero(mask > 127)) / mask.size


def compute_contact_area(episode_dir: Path, finger_names=FINGER_NAMES, num_frames: int | None = None) -> dict:
    """Per-finger mean and per-frame contact area, plus the mean over all fingers."""
    episode_dir = Path(episode_dir)
    if num_frames is None:
        counts = {f: mask_frame_count(episode_dir, f) for f in finger_names}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Fingers have different mask frame counts in {episode_dir}: {counts}")
        num_frames = next(iter(counts.values()))
    if num_frames <= 0:
        raise ValueError(f"No mask frames in {episode_dir}")

    per_frame = {
        finger: [contact_ratio(episode_dir / "allegro" / finger / "mask" / f"{i}.jpg") for i in range(num_frames)]
        for finger in finger_names
    }
    finger_means = {f: float(np.mean(r)) for f, r in per_frame.items()}
    return {
        "num_frames": int(num_frames),
        "mean_contact_area": finger_means,
        "mean_contact_area_all_fingers": float(np.mean(list(finger_means.values()))),
        "per_frame_contact_area": per_frame,
    }
