#!/usr/bin/env python3
"""Add privInfo.contactVariant to saved run configs based on folder names.

Requires PyYAML. Preview by default; pass --apply to write with .priv-info.bak
backups. Dimensions are checked against the label, never silently changed.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import yaml


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "outputs/LeftAllegroHandDigitContactHora"
VARIANT_PATTERN = re.compile(r"(?:^|[_-])(obs[0-4]_17|obs_21)(?=$|[_-])")
BACKUP_SUFFIX = ".priv-info.bak"


def infer_variant(config_path, root):
    """Use the nearest labeled directory, including root for a single-run input."""
    folder = config_path.parent
    while True:
        variants = set(VARIANT_PATTERN.findall(folder.name))
        if len(variants) > 1:
            raise ValueError(f"ambiguous observation labels in {folder.name}")
        if variants:
            return variants.pop()
        if folder == root:
            return None
        folder = folder.parent


def find_configs(root, include_backups=False):
    for directory, subdirs, files in os.walk(root, followlinks=False):
        subdirs[:] = sorted(
            name for name in subdirs
            if (include_backups or "backup" not in name.lower())
            and not (Path(directory) / name).is_symlink()
        )
        if not include_backups and "backup" in Path(directory).name.lower():
            subdirs[:] = []
            continue
        for name in sorted(files):
            path = Path(directory) / name
            if (path.suffix in (".yaml", ".yml")
                    and (path.stem == "config" or path.stem.startswith("config_"))
                    and not path.is_symlink()):
                yield path


def updated_config(original, variant):
    """Validate checkpoint dimensions and change only the selector's YAML text."""
    cfg = yaml.safe_load(original)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("task"), dict):
        raise ValueError("expected a saved training config with task.env")
    if cfg["task"].get("name") != "LeftAllegroHandDigitContactHora":
        raise ValueError("task.name is not LeftAllegroHandDigitContactHora")
    env = cfg["task"].get("env", {})
    dimension = 21 if variant == "obs_21" else 17
    actual = env.get("hora", {}).get("privInfoDim")
    if actual != dimension:
        raise ValueError(f"{variant} requires privInfoDim={dimension}, found {actual!r}")
    ppo_dim = cfg.get("train", {}).get("ppo", {}).get("priv_info_dim")
    if ppo_dim not in (None, dimension, "${task.env.hora.privInfoDim}"):
        raise ValueError(f"train.ppo.priv_info_dim={ppo_dim!r} conflicts with {variant}")
    priv = env.get("privInfo")
    if not isinstance(priv, dict):
        raise ValueError("task.env.privInfo must be a mapping")
    existing = priv.get("contactVariant")
    if existing == variant:
        return original
    if existing is not None:
        raise ValueError(f"existing contactVariant={existing!r} conflicts with folder label {variant}")

    # Use YAML node offsets to retain comments, formatting, and Hydra expressions.
    node = yaml.compose(original)
    for key in ("task", "env", "privInfo"):
        node = next(value for name, value in node.value if name.value == key)
    for key, value in node.value:
        if key.value == "contactVariant":
            return original[:value.start_mark.index] + variant + original[value.end_mark.index:]
    if node.flow_style or not node.value:
        raise ValueError("privInfo must be a nonempty block mapping to preserve YAML formatting")
    first_key = node.value[0][0]
    position = first_key.start_mark.index - first_key.start_mark.column
    newline = "\r\n" if "\r\n" in original else "\n"
    addition = " " * first_key.start_mark.column + f"contactVariant: {variant}" + newline
    return original[:position] + addition + original[position:]


def write_config(path, original, updated):
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if path.read_bytes().decode("utf-8") != original:
        raise ValueError("file changed since preview; rerun migration")
    # Exclusive creation prevents replacing an earlier original snapshot.
    with backup.open("xb") as stream:
        stream.write(original.encode("utf-8"))
    shutil.copystat(path, backup)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(updated.encode("utf-8"))
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT,
                        help="run directory or parent containing runs (default: contact-task outputs)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="write changes and keep original backups")
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    parser.add_argument("--include-backups", action="store_true",
                        help="also scan directories with 'backup' in their names")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"directory does not exist: {root}")
    changes, errors = [], []
    skipped = unchanged = 0
    for path in find_configs(root, args.include_backups):
        try:
            variant = infer_variant(path, root)
            if variant is None:
                print(f"SKIP {path}: no unambiguous supported observation label")
                skipped += 1
                continue
            original = path.read_bytes().decode("utf-8")
            updated = updated_config(original, variant)
            if updated == original:
                unchanged += 1
                continue
            if path.with_name(path.name + BACKUP_SUFFIX).exists():
                raise ValueError(f"backup already exists: {path.name + BACKUP_SUFFIX}")
            changes.append((path, original, updated))
            print(f"UPDATE {path}: contactVariant={variant}")
        except (ValueError, TypeError, AttributeError, OSError, yaml.YAMLError) as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        print("No configs written; resolve the errors and rerun.", file=sys.stderr)
        return 1
    if args.apply:
        for path, original, updated in changes:
            try:
                write_config(path, original, updated)
            except (OSError, ValueError) as exc:
                print(f"ERROR writing {path}: {exc}; earlier writes retain backups.", file=sys.stderr)
                return 1
    action = "Updated" if args.apply else "Would update"
    print(f"{action} {len(changes)} config(s); {unchanged} already current; {skipped} skipped.")
    if changes and not args.apply:
        print("Preview only. Pass --apply to write changes with .priv-info.bak backups.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
