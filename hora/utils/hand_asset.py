"""Validate the DIGIT hand selector without importing the simulator."""

from pathlib import Path


def normalize_digit_hand_config(env_cfg):
    """Migrate the renamed asset and separate custom caches from existing NeuralFeels caches."""
    asset = env_cfg.get("asset", {})
    old_variant = asset.get("handVariant") == "elastomer"
    path = asset.get("handAsset")
    old_path = path is not None and Path(path).name == "allegro_digit_left_elastomer.urdf"
    if old_variant or old_path:
        # Resolve both before changing the selector: older snapshots interpolate them.
        cache_name = env_cfg["grasp_cache_name"]
        if old_variant:
            asset["handVariant"] = "custom"
        if old_path:
            path = str(Path(path).with_name("allegro_digit_left_custom.urdf"))
        asset["handAsset"] = path
        env_cfg["grasp_cache_name"] = cache_name
    # Earlier configs incorrectly assigned the existing NeuralFeels caches to custom.
    # Correct the prefix without changing the selected hand or touching cache files.
    if (path is not None and Path(path).name == "allegro_digit_left_custom.urdf"
            and env_cfg.get("grasp_cache_name") == "allegro_digit_left"):
        env_cfg["grasp_cache_name"] = "allegro_digit_left_custom"


def validate_digit_hand_config(env_cfg):
    """Validate selectors and reserved cache names, including selector-free snapshots."""
    asset = env_cfg.get("asset", {})
    variant = asset.get("handVariant")
    if variant is None:
        variant = {"allegro_digit_left_custom.urdf": "custom",
                   "allegro_digit_left_neuralfeels.urdf": "neuralfeels"}.get(
                       Path(asset.get("handAsset", "")).name)
        if variant is None:
            return
    if variant not in ("custom", "neuralfeels"):
        raise ValueError("asset.handVariant must be 'custom' or 'neuralfeels'")
    expected = f"allegro_digit_left_{variant}.urdf"
    if Path(asset["handAsset"]).name != expected:
        raise ValueError(f"asset.handVariant={variant} requires handAsset ending in {expected}; "
                         "the saved asset path and selected variant disagree")
    other_caches = {"custom": ("allegro_digit_left", "allegro_digit_left_neuralfeels"),
                    "neuralfeels": ("allegro_digit_left_custom",)}[variant]
    if env_cfg["grasp_cache_name"] in other_caches:
        raise ValueError(f"grasp_cache_name={env_cfg['grasp_cache_name']} belongs to the other hand variant; "
                         "generate and select a matching grasp cache")
