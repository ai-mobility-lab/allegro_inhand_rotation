#!/usr/bin/env python3
"""Count tactile mask images with at least a given percentage of active pixels.

Search episode or dataset directories for allegro/<finger>/mask/*.{jpg,jpeg,png}.
An active pixel has grayscale intensity > 127 (white contact in 0/255 masks).
The denominator is the entire image, and the default minimum is 5 percent.
Each finger image counts separately, even when images share a frame index.
Images are read directly; existing contact_area.json files are not used.

Example:
    python3 scripts/count_active_tactile_masks.py data/feelsight_sim/ycb_016_pear_aug
    python3 scripts/count_active_tactile_masks.py data/feelsight_sim/ycb_016_pear_aug \
        --min-active-percent 5 --summary-csv /tmp/active_tactile_masks.csv

Requires Pillow.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def count_masks(mask_dir: Path, min_active_percent: float) -> tuple[int, int]:
    """Return (qualifying images, total images); fail on unreadable images."""
    qualifying = total = 0
    for path in sorted(mask_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        with Image.open(path) as image:
            histogram = image.convert("L").histogram()
        active_pixels = sum(histogram[128:])
        total_pixels = sum(histogram)
        qualifying += active_pixels * 100 >= min_active_percent * total_pixels
        total += 1
    if total == 0:
        raise ValueError(f"No mask images in {mask_dir}")
    return qualifying, total


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Episode or dataset directories")
    parser.add_argument(
        "--min-active-percent", type=float, default=5.0,
        help="Minimum activated percentage of the full image, inclusive (default: 5)",
    )
    parser.add_argument(
        "--summary-csv", "--summary_csv", type=Path,
        help="Optionally save counts for each episode/finger to CSV",
    )
    args = parser.parse_args()
    if not 0 <= args.min_active_percent <= 100:
        parser.error("--min-active-percent must be between 0 and 100")

    mask_dirs = set()
    for root in args.paths:
        root = root.expanduser().resolve()
        if not root.is_dir():
            parser.error(f"Not a directory: {root}")
        found = {path for path in root.rglob("allegro/*/mask") if path.is_dir()}
        if not found:
            parser.error(f"No tactile mask directories found under {root}")
        mask_dirs.update(found)

    rows = []
    for mask_dir in sorted(mask_dirs):
        try:
            qualifying, total = count_masks(mask_dir, args.min_active_percent)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Error reading {mask_dir}: {exc}\n")
        rows.append({
            "episode": str(mask_dir.parents[2]),
            "finger": mask_dir.parent.name,
            "min_active_percent": args.min_active_percent,
            "qualifying_images": qualifying,
            "total_images": total,
            "qualifying_percent": 100 * qualifying / total,
        })

    print(f"Activated pixels: grayscale > 127; required image coverage >= {args.min_active_percent:g}%")
    for episode in sorted({row["episode"] for row in rows}):
        episode_rows = [row for row in rows if row["episode"] == episode]
        count = sum(row["qualifying_images"] for row in episode_rows)
        total = sum(row["total_images"] for row in episode_rows)
        fingers = ", ".join(
            f"{row['finger']}={row['qualifying_images']}/{row['total_images']}"
            for row in episode_rows
        )
        print(f"{episode}: {count}/{total} ({100 * count / total:.2f}%); {fingers}")
    count = sum(row["qualifying_images"] for row in rows)
    total = sum(row["total_images"] for row in rows)
    print(f"TOTAL: {count}/{total} tactile mask images ({100 * count / total:.2f}%)")

    if args.summary_csv:
        output = args.summary_csv.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved per-episode/finger counts to {output}")


if __name__ == "__main__":
    main()
