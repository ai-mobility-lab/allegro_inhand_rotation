"""Load collection settings from the checkpoint's training snapshot."""

from types import SimpleNamespace
from pathlib import Path
import shutil

from omegaconf import OmegaConf

from evaluate_policy import find_training_config, load_evaluation_config


def load_collection_config(args, checkpoint_path, stage, extra_overrides):
    source = find_training_config(checkpoint_path, args.training_config)
    evaluation_args = SimpleNamespace(
        training_config=source, checkpoint=checkpoint_path, task=args.task,
        stage=stage, seed=args.seed, headless=args.headless, device=args.device,
        num_envs=1,
        # Collectors omit the auto-reset frame, so timeout must follow the last sample.
        episode_steps=args.episode_steps + 1,
    )
    overrides = ["task.env.object.sampleProb=[1.0]"]
    if args.object_name is not None:
        overrides.append(f"task.env.object.type={args.object_name}")
    cfg = load_evaluation_config(evaluation_args, overrides + list(extra_overrides))
    return cfg, source


def save_collection_config(episode_dir, cfg, source):
    """Keep the exact training snapshot and effective hand/cache settings per episode."""
    episode_dir = Path(episode_dir)
    shutil.copyfile(source, episode_dir / "training_config.yaml")
    (episode_dir / "collection_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
