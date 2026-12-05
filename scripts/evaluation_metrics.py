"""Simulator-independent episode metrics for evaluate_policy.py."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from hora.utils.rotation import validate_rotation_direction


METRIC_NAMES = ("episode_length_steps", "episode_length_seconds", "rotations", "contact_mask_ratio")


def signed_rotation_radians(previous, current, rotation_direction: int = -1) -> float:
    """Shortest world-frame quaternion increment projected onto the selected Z axis.

    Quaternions use wxyz. Summing increments unwraps multiple turns and avoids
    counting tilt as spin. Assumes less than pi radians between control samples.
    """
    rotation_direction = validate_rotation_direction(rotation_direction)
    previous, current = (np.asarray(q, dtype=np.float64) for q in (previous, current))
    for q in (previous, current):
        if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
            raise ValueError("Expected finite nonzero wxyz quaternions")
    previous = previous / np.linalg.norm(previous)
    current = current / np.linalg.norm(current)
    # current * conjugate(previous): rotation expressed in world coordinates.
    w = float(np.dot(current, previous))
    v = (previous[0] * current[1:] - current[0] * previous[1:]
         - np.cross(current[1:], previous[1:]))
    if w < 0:
        w, v = -w, -v
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return float(rotation_direction * 2 * v[2])
    return float(rotation_direction * v[2] * 2 * math.atan2(norm, w) / norm)


def contact_mask(depth, nominal, mask_eps: float, size: tuple[int, int]) -> np.ndarray:
    """Same contact threshold and nearest resize as NeuralFeelsCapture.

    size is the final (width, height), including the export's portrait layout.
    """
    depth, nominal = np.asarray(depth), np.asarray(nominal)
    if depth.ndim != 2 or depth.shape != nominal.shape or depth.size == 0:
        raise ValueError("Expected matching, nonempty 2-D depth and baseline images")
    contact = np.isfinite(depth) & (depth > 0) & ((nominal - depth) > mask_eps)
    return np.array(Image.fromarray(contact).resize(size, Image.Resampling.NEAREST))


class EpisodeMetrics:
    def __init__(self, control_dt: float, min_active_percent: float = 1.0,
                 rotation_direction: int = -1):
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("control_dt must be finite and positive")
        if not 0 <= min_active_percent <= 100:
            raise ValueError("min_active_percent must be between 0 and 100")
        self.control_dt = control_dt
        self.min_active_percent = min_active_percent
        self.rotation_direction = validate_rotation_direction(rotation_direction)
        self.steps = 0
        self.angle = 0.0
        self.qualifying = 0
        self.total = 0

    def add_step(self, previous_quat, current_quat, masks) -> None:
        masks = [np.asarray(mask) for mask in masks]
        if not masks or any(mask.ndim != 2 or mask.size == 0 for mask in masks):
            raise ValueError("Each step needs nonempty 2-D finger masks")
        angle = signed_rotation_radians(previous_quat, current_quat, self.rotation_direction)
        qualifying = 0
        for mask in masks:
            # Also accept saved uint8 masks using count_active_tactile_masks.py's
            # >127 threshold. Boolean masks are used during online evaluation.
            active = np.count_nonzero(mask if mask.dtype == bool else mask > 127)
            qualifying += active * 100 >= self.min_active_percent * mask.size
        self.angle += angle
        self.steps += 1
        self.qualifying += int(qualifying)
        self.total += len(masks)

    def finish(self, episode: int, terminated: bool, truncated: bool) -> dict:
        if not self.steps or not (terminated or truncated):
            raise ValueError("Only finished, nonempty episodes can be summarized")
        return {
            "episode": episode,
            "episode_length_steps": self.steps,
            "episode_length_seconds": self.steps * self.control_dt,
            "rotations": self.angle / (2 * math.pi),
            "qualifying_mask_images": self.qualifying,
            "total_mask_images": self.total,
            "contact_mask_ratio": self.qualifying / self.total,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }


class ParallelEpisodeMetrics:
    """Independent accumulators with fixed episode quotas per environment.

    Waiting for every quota avoids bias toward environments whose episodes end
    sooner. Completed environments may keep simulating, but are not recorded.
    """

    def __init__(self, num_envs: int, num_episodes: int, control_dt: float,
                 min_active_percent: float = 1.0, rotation_direction: int = -1):
        if num_envs <= 0 or num_episodes <= 0:
            raise ValueError("num_envs and num_episodes must be positive")
        count, extra = divmod(num_episodes, num_envs)
        self.quotas = [count + (env_id < extra) for env_id in range(num_envs)]
        self.completed = [0] * num_envs
        self.control_dt = control_dt
        self.min_active_percent = min_active_percent
        self.rotation_direction = validate_rotation_direction(rotation_direction)
        self.accumulators = [EpisodeMetrics(control_dt, min_active_percent, self.rotation_direction)
                             for _ in range(num_envs)]
        self.episodes = []

    @property
    def active_env_ids(self):
        return [i for i, quota in enumerate(self.quotas) if self.completed[i] < quota]

    def add_step(self, env_id, previous_quat, current_quat, masks, terminated, truncated):
        if self.completed[env_id] >= self.quotas[env_id]:
            return
        accumulator = self.accumulators[env_id]
        accumulator.add_step(previous_quat, current_quat, masks)
        if terminated or truncated:
            row = accumulator.finish(len(self.episodes), terminated, truncated)
            row.update(env_id=env_id, env_episode=self.completed[env_id])
            self.episodes.append(row)
            self.completed[env_id] += 1
            self.accumulators[env_id] = EpisodeMetrics(
                self.control_dt, self.min_active_percent, self.rotation_direction)


def save_report(output_dir: Path, episodes: list[dict], metadata: dict, status: str) -> dict:
    """Checkpoint completed episodes after each rollout; incomplete ones are excluded."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name in METRIC_NAMES:
        values = [row[name] for row in episodes]
        stats[name] = {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": math.fsum(values) / len(values) if values else None,
        }
    # Scale each episode by its fraction of the commanded horizon, then
    # average across completed episodes so early drops reduce the metric.
    stats["contact_mask_ratio"]["length_weighted_mean"] = (
        math.fsum(row["contact_mask_ratio"] * row["episode_length_steps"] for row in episodes)
        / (len(episodes) * metadata["max_episode_steps"]) if episodes else None
    )
    truncated_contact_ratios = [row["contact_mask_ratio"] for row in episodes if row["truncated"]]
    stats["contact_mask_ratio"]["truncated_mean"] = (
        math.fsum(truncated_contact_ratios) / len(truncated_contact_ratios)
        if truncated_contact_ratios else None
    )
    report = {
        "status": status,
        "completed_episodes": len(episodes),
        "terminated_episodes": sum(row["terminated"] for row in episodes),
        "truncated_episodes": sum(row["truncated"] for row in episodes),
        "metadata": metadata,
        "metrics": stats,
    }
    # Replace each file only after writing it completely.
    path = output_dir / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    if episodes:
        path = output_dir / "episodes.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
        temporary.replace(path)
    path = output_dir / "summary.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "metric", "min", "max", "mean", "length_weighted_mean", "truncated_mean",
        ])
        writer.writeheader()
        writer.writerows({"metric": name, **values} for name, values in stats.items())
    temporary.replace(path)
    return report
