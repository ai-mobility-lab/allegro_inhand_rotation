#!/usr/bin/env python3
"""Plot saved evaluation episodes without importing the simulation environment."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METRICS = (
    "episode_length_steps", "episode_length_seconds", "contact_mask_ratio", "rotations"
)


def load_experiments(root):
    experiments = []
    for path in sorted(root.rglob("episodes.csv")):
        with path.open(newline="") as stream:
            episodes = list(csv.DictReader(stream))
        if not episodes:
            raise ValueError(f"No episodes in {path}")
        for episode in episodes:
            for metric in METRICS:
                episode[metric] = float(episode[metric])
                if not math.isfinite(episode[metric]):
                    raise ValueError(f"Nonfinite {metric} in {path}")
            value = episode["truncated"].lower()
            if value not in ("true", "false"):
                raise ValueError(f"Invalid truncated flag in {path}: {value}")
            episode["truncated"] = value == "true"
        means = {metric: mean(e[metric] for e in episodes) for metric in METRICS}
        truncated = sum(e["truncated"] for e in episodes)
        summary_path = path.with_name("summary.json")
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary["completed_episodes"] != len(episodes):
                raise ValueError(f"Episode count disagrees with {summary_path}")
            if summary["truncated_episodes"] != truncated:
                raise ValueError(f"Truncation count disagrees with {summary_path}")
            for metric in METRICS:
                if not math.isclose(means[metric], summary["metrics"][metric]["mean"],
                                    rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Mean {metric} disagrees with {summary_path}")
            limit = summary["metadata"]["max_episode_steps"]
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError(f"Invalid max_episode_steps in {summary_path}")
            weighted_contact = summary["metrics"]["contact_mask_ratio"]["length_weighted_mean"]
            expected = math.fsum(e["contact_mask_ratio"] * e["episode_length_steps"]
                                 for e in episodes) / (len(episodes) * limit)
            if not math.isclose(weighted_contact, expected, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Length-weighted contact ratio disagrees with {summary_path}")
        else:
            raise ValueError(f"Missing {summary_path}; length-weighted contact ratio requires a summary")
        experiments.append({
            "experiment": path.parent.relative_to(root).as_posix(),
            "episodes": episodes,
            "total_episodes": len(episodes),
            "truncated_episodes": truncated,
            "truncated_ratio": truncated / len(episodes),
            "length_weighted_mean_contact_mask_ratio": weighted_contact,
            **{f"mean_{metric}": value for metric, value in means.items()},
        })
    if not experiments:
        raise ValueError(f"No episodes.csv files found under {root}")
    return experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / "visualizations"
    experiments = load_experiments(args.input_dir)
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "savefig.facecolor": "white",
    })
    colors = plt.get_cmap("tab10" if len(experiments) <= 10 else "tab20")
    markers = ["o", "s", "^", "D", "v", "P", "X", "h", "<", ">"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    handles = []
    for i, experiment in enumerate(experiments):
        color, marker = colors(i % colors.N), markers[i % len(markers)]
        x = [e["contact_mask_ratio"] for e in experiment["episodes"]]
        y = [e["rotations"] for e in experiment["episodes"]]
        axes[0].scatter(experiment["length_weighted_mean_contact_mask_ratio"], experiment["mean_rotations"],
                        s=135, color=color, marker=marker, edgecolors="white", linewidths=0.8,
                        zorder=3)
        axes[1].scatter(x, y, s=25, color=color, marker=marker, alpha=0.45,
                        edgecolors="none", rasterized=True)
        handles.append(Line2D([], [], linestyle="", marker=marker, color=color,
                              markersize=8, label=experiment["experiment"]))
    axes[0].set_title("Experiment means")
    total = sum(e["total_episodes"] for e in experiments)
    axes[1].set_title(f"Individual episodes (n = {total:,})")
    axes[0].set_xlabel("Length-weighted mean contact ratio")
    axes[1].set_xlabel("Episode contact ratio")
    for ax in axes:
        ax.set_ylabel("Rotations (signed net turns)")
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#667085", linewidth=0.8, zorder=0)
        ax.set_xlim(left=0)
    fig.suptitle("Contact ratio vs. rotations", fontsize=19, fontweight="bold", y=0.97)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.5, 0.025,
             "Left: mean(contact ratio × episode steps / commanded step limit). "
             "Right: per-episode contact ratio. Rotations are unweighted.",
             ha="center", fontsize=10, color="#475467")
    fig.tight_layout(rect=(0, 0.23, 1, 0.94))
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"contact_ratio_vs_rotations.{suffix}", dpi=220)
    plt.close(fig)

    fields = [key for key in experiments[0] if key != "episodes"]
    with (output / "experiment_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(experiments)

    headers = ["Experiment", "Mean length\n(steps)", "Mean length\n(seconds)",
               "Truncated / total", "Truncated\nratio"]
    cells = [[e["experiment"], f'{e["mean_episode_length_steps"]:.2f}',
              f'{e["mean_episode_length_seconds"]:.2f}',
              f'{e["truncated_episodes"]} / {e["total_episodes"]}',
              f'{e["truncated_ratio"]:.1%}'] for e in experiments]
    fig, ax = plt.subplots(figsize=(14, 2.1 + 0.47 * len(experiments)))
    ax.axis("off")
    ax.set_title("Episode length and truncation by experiment", fontsize=18, pad=22)
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center",
                     colWidths=[0.42, 0.14, 0.14, 0.17, 0.13])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_height(0.105 if row else 0.14)
        if row == 0:
            cell.set_facecolor("#23364d")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#edf2f7" if row % 2 else "#f8fafc")
        if col == 0:
            cell.set_text_props(ha="left")
    fig.text(0.5, 0.035, "Means include all recorded episodes. "
             "Truncated ratio = truncated episodes / total recorded episodes.",
             ha="center", fontsize=10, color="#475467")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"episode_statistics_table.{suffix}", dpi=220)
    plt.close(fig)
    print(f"Validated {len(experiments)} experiments ({total} episodes) against saved summaries.")
    print(f"Saved figures and CSV to {output.resolve()}")
    for row in cells:
        print(" | ".join(row))


if __name__ == "__main__":
    main()
