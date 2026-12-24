"""Discover saved training snapshots without starting Isaac Sim."""

from __future__ import annotations

from pathlib import Path


STAGE_ALGOS = {1: "PPO", 2: "ProprioAdapt"}


def register_resolvers():
    from omegaconf import OmegaConf

    resolvers = {
        "eq": lambda x, y: x.lower() == y.lower(),
        "contains": lambda x, y: x.lower() in y.lower(),
        "if": lambda pred, a, b: a if pred else b,
        "resolve_default": lambda default, arg: default if arg == "" else arg,
    }
    for name, resolver in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)


def training_algorithm(saved):
    from omegaconf import OmegaConf

    return OmegaConf.select(saved, "train.algo") or OmegaConf.select(saved, "task.train.algo")


def find_training_config(checkpoint: Path, explicit: Path | None = None, *, stage: int | None = None) -> Path:
    """Prefer a checkpoint-local snapshot, filtering by algorithm when a stage is supplied."""
    from omegaconf import OmegaConf

    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Training config does not exist: {path}")
        return path

    algo = STAGE_ALGOS[stage] if stage is not None else None
    stage_info = f" for stage {stage} ({algo})" if algo else ""
    for directory in (checkpoint.parent, checkpoint.parent.parent):
        candidates = sorted({path for pattern in ("config.yaml", "config_*.yaml")
                             for path in directory.glob(pattern) if path.is_file()})
        if algo is not None:
            matches = []
            for path in candidates:
                saved = OmegaConf.load(path)
                if training_algorithm(saved) == algo:
                    matches.append(path)
            candidates = matches
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            names = ", ".join(str(path) for path in candidates)
            raise ValueError(f"Multiple training configs found{stage_info}: {names}. "
                             "Select the checkpoint's training config with --training_config.")
    raise ValueError(f"No training config found{stage_info} beside {checkpoint} or in {checkpoint.parent.parent}. "
                     "Provide --training_config; current repository configs are not used as a fallback.")
