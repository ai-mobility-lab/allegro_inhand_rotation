#!/usr/bin/env python3
"""Read batch status without importing IsaacLab, torch, or training configs."""

import argparse
import json
from pathlib import Path
import sys


CHECKPOINT_ROOT = Path("outputs/LeftAllegroHandDigitContactHora")


def complete(output):
    try:
        report = json.loads((output / "summary.json").read_text())
        requested = report["metadata"]["requested_episodes"]
        return (report["status"] == "complete" and type(requested) is int
                and requested > 0 and report["completed_episodes"] == requested)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def checkpoint_for(job):
    if (len(job.parts) < 2 or job.parts[0] not in ("stage1", "stage2")
            or any(part in (".", "..") or "backup" in part.lower() for part in job.parts)):
        raise ValueError(f"Invalid batch job: {job}")
    return CHECKPOINT_ROOT / Path(*job.parts[1:]) / f"{job.parts[0]}_nn" / "best.pth"


def failed_checkpoints(batch):
    if not batch.is_dir():
        raise ValueError(f"Batch directory does not exist: {batch}")
    # A fallback is a separate attempt with the same relative job names.
    attempts = (batch, batch / "retry_gpu0")
    jobs = set()
    manifest = batch / "checkpoints.txt"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            cp = Path(line).relative_to(CHECKPOINT_ROOT)
            if cp.name != "best.pth" or cp.parent.name not in ("stage1_nn", "stage2_nn"):
                raise ValueError(f"Invalid manifest checkpoint: {line}")
            jobs.add(Path(cp.parent.name.removesuffix("_nn")) / cp.parent.parent)
    for attempt in attempts:
        for stage in ("stage1", "stage2"):
            for log in (attempt / "logs" / stage).rglob("*.log"):
                jobs.add(log.relative_to(attempt / "logs").with_suffix(""))
            for summary in (attempt / stage).rglob("summary.json"):
                jobs.add(summary.parent.relative_to(attempt))
    if not jobs:
        raise ValueError(f"No evaluation jobs found in {batch}")
    return sorted((checkpoint_for(job) for job in jobs
                   if not any(complete(attempt / job) for attempt in attempts)), key=str)


def failure_kind(log, exit_code):
    text = log.read_text(errors="replace")
    if "GPUs other than cuda:0 are not currently supported" in text:
        return "unsupported_gpu"
    if exit_code == 137 or "Killed" in text:
        return "killed"
    if "out of memory" in text.lower() or "cuda_error_out_of_memory" in text.lower():
        return "oom"
    if exit_code == 0:
        return "incomplete"
    # Configuration/shape/cache errors need repair, not repeated launches.
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    failed = sub.add_parser("failed-checkpoints")
    failed.add_argument("batch", type=Path)
    done = sub.add_parser("complete")
    done.add_argument("output", type=Path)
    kind = sub.add_parser("failure-kind")
    kind.add_argument("log", type=Path)
    kind.add_argument("exit_code", type=int)
    args = parser.parse_args()
    try:
        if args.command == "complete":
            return 0 if complete(args.output) else 1
        if args.command == "failure-kind":
            print(failure_kind(args.log, args.exit_code))
        else:
            for checkpoint in failed_checkpoints(args.batch):
                print(checkpoint)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
