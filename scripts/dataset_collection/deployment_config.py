"""Load hardware deployment settings from a checkpoint's training snapshot."""
from pathlib import Path
import json

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


REPO = Path(__file__).resolve().parents[2]


def register_resolvers():
    for name, resolver in {
        "eq": lambda x, y: x.lower() == y.lower(),
        "contains": lambda x, y: x.lower() in y.lower(),
        "if": lambda pred, a, b: a if pred else b,
        "resolve_default": lambda default, arg: default if arg == "" else arg,
    }.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)


def find_deployment_config(checkpoint, explicit=None):
    """Prefer the stage-2 snapshot when a run contains both training stages."""
    register_resolvers()
    if explicit is not None:
        source = Path(explicit).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Training config not found: {source}")
        return source
    checkpoint = Path(checkpoint).expanduser().resolve()
    for directory in (checkpoint.parent, checkpoint.parent.parent):
        candidates = sorted({path for pattern in ("config.yaml", "config_*.yaml")
                             for path in directory.glob(pattern) if path.is_file()})
        if not candidates:
            continue
        stage2 = [path for path in candidates if
                  OmegaConf.select(OmegaConf.load(path), "train.ppo.proprio_adapt", default=False)]
        candidates = stage2 or candidates
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError("Multiple training configs found: " + ", ".join(map(str, candidates)) +
                         ". Select one with --training-config.")
    raise FileNotFoundError(f"No config.yaml or config_*.yaml beside {checkpoint} or in its run folder. "
                            "Provide --training-config.")


def load_deployment_config(checkpoint, overrides=(), explicit=None, task=None, device=None):
    source = find_deployment_config(checkpoint, explicit)
    saved = OmegaConf.load(source)
    if "defaults" in saved or not all(OmegaConf.is_dict(saved.get(key)) for key in ("task", "train")):
        raise ValueError(f"Expected a complete training snapshot containing task and train: {source}")
    if task is not None and task != saved.task.name:
        raise ValueError(f"--task {task} differs from training task {saved.task.name}")

    # Older snapshots predate hardware settings. Fill only missing deployment
    # options; task/network settings must come exclusively from the snapshot.
    defaults = OmegaConf.load(REPO / "configs/config.yaml").deployment
    missing = []

    def add_missing(options, prefix):
        for key, value in options.items():
            name = f"{prefix}.{key}"
            if isinstance(value, dict):
                add_missing(value, name)
            elif OmegaConf.select(saved, name, default="__missing__") == "__missing__":
                missing.append(f"++{name}={json.dumps(value)}")

    add_missing(OmegaConf.to_container(defaults), "deployment")
    with initialize_config_dir(config_dir=str(source.parent), version_base=None):
        cfg = compose(config_name=source.name, overrides=[*missing, *overrides])
    # This entry point deploys the student, including when only the stage-1
    # snapshot was retained. Strict checkpoint loading still requires its weights.
    cfg.train.ppo.proprio_adapt = True
    cfg.checkpoint = str(Path(checkpoint).expanduser().resolve())
    if device is not None:
        cfg.rl_device = device
    OmegaConf.resolve(cfg)
    return cfg, source
