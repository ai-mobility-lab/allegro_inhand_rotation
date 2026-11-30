#!/usr/bin/env python3
"""Compute tactile contact-area statistics for already-collected feelsight episodes.

For every episode found under the given paths (any folder containing
allegro/<finger>/mask/), the contact area of each frame is the fraction of white pixels
in that finger's mask. The script writes contact_area.json into each episode with:

  mean_contact_area             -- per-finger average over the sequence
  mean_contact_area_all_fingers -- average over all fingers
  per_frame_contact_area        -- per-finger, per-frame ratios

This is the same file collect_stage1_feelsight_dataset.py writes at collection time.

Example (run from the repo root):

  python3 scripts/compute_contact_area.py data/feelsight_sim/ycb_016_pear_best \\
      --summary_csv data/feelsight_sim/ycb_016_pear_best/contact_area_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `import dataset_collection...` resolves

from dataset_collection.contact_area import CONTACT_AREA_FILENAME, compute_contact_area
from dataset_collection.conventions import FINGER_NAMES


def find_episodes(root: Path) -> list[Path]:
    """Episode dirs under (or equal to) `root`: those with allegro/<finger>/mask for every finger."""
    def is_episode(d: Path) -> bool:
        return all((d / "allegro" / f / "mask").is_dir() for f in FINGER_NAMES)

    if is_episode(root):
        return [root]
    candidates = {p.parents[2] for p in root.rglob("allegro/*/mask") if p.is_dir()}
    return sorted(d for d in candidates if is_episode(d))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="Episode dirs or dataset roots to search recursively")
    parser.add_argument("--summary_csv", type=Path, help="Also write one row per episode to this CSV")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute episodes that already have contact_area.json (default: reuse it)")
    args = parser.parse_args()

    episodes = []
    for path in args.paths:
        path = path.expanduser().resolve()
        if not path.is_dir():
            parser.exit(1, f"Error: not a directory: {path}\n")
        found = find_episodes(path)
        if not found:
            print(f"[contact_area] warning: no episodes found under {path}", file=sys.stderr)
        episodes.extend(found)
    episodes = sorted(set(episodes))
    if not episodes:
        parser.exit(1, "Error: no episodes found\n")

    rows, failed = [], 0
    for episode in episodes:
        out = episode / CONTACT_AREA_FILENAME
        try:
            if out.is_file() and not args.overwrite:
                with open(out) as f:
                    stats = json.load(f)
                status = "existing"
            else:
                stats = compute_contact_area(episode)
                with open(out, "w") as f:
                    json.dump(stats, f, indent=2)
                status = "wrote"
        except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
            print(f"[contact_area] {episode}: failed: {exc}", file=sys.stderr)
            failed += 1
            continue
        means = stats["mean_contact_area"]
        finger_str = ", ".join(f"{k}={v:.4f}" for k, v in means.items())
        print(f"[contact_area] {episode} ({status}, {stats['num_frames']} frames): "
              f"{finger_str}, all={stats['mean_contact_area_all_fingers']:.4f}")
        rows.append({"episode": str(episode), "num_frames": stats["num_frames"],
                     **{f: means[f] for f in FINGER_NAMES},
                     "all_fingers": stats["mean_contact_area_all_fingers"]})

    if args.summary_csv and rows:
        summary = args.summary_csv.expanduser().resolve()
        summary.parent.mkdir(parents=True, exist_ok=True)
        with open(summary, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[contact_area] wrote summary for {len(rows)} episodes to {summary}")

    print(f"[contact_area] done: {len(rows)} ok, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
