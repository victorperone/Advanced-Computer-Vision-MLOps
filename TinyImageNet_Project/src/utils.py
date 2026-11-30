"""Configuration and runtime setup shared by the command-line tools."""

import os
from pathlib import Path
import warnings

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(profile="laptop", config_path=None):
    """Overlay a hardware profile and resolve paths relative to its YAML file."""
    path = Path(config_path or PROJECT_ROOT / "config.yaml").resolve()
    with path.open() as file:
        config = yaml.safe_load(file)

    profiles = config.keys() - {"dataset"}
    if profile not in profiles:
        raise KeyError(f"Unknown profile {profile!r}. Available profiles are {sorted(profiles)}.")

    cfg = {**config["dataset"], **config[profile], "profile_name": profile}
    for key in ("train_dir", "val_dir", "models_dir", "logs_dir"):
        location = cfg.get(key, key.removesuffix("_dir"))
        cfg[key] = str((path.parent / location).resolve())
    if cfg.get("vit_weights"):
        cfg["vit_weights"] = str((path.parent / cfg["vit_weights"]).resolve())
    return cfg


def add_config_arguments(parser, default="desktop"):
    parser.add_argument("--profile", default=default, help=f"Hardware profile from the YAML file (default: {default}).")
    parser.add_argument("--config", type=Path, help="Override the project YAML file.")
    return parser


def set_global_seed(seed=42):
    """Seed Python, NumPy and TensorFlow through Keras."""
    import keras

    keras.utils.set_random_seed(seed)


def configure_runtime(cfg, *, training=False):
    """Select the device and precision policy before creating models or datasets."""
    import keras
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not cfg.get("use_gpu", False):
        tf.config.set_visible_devices([], "GPU")
    elif not gpus:
        warnings.warn("No TensorFlow GPU detected. Using CPU and float32.", stacklevel=2)
    else:
        for gpu in gpus:
            if not tf.config.experimental.get_memory_growth(gpu):
                tf.config.experimental.set_memory_growth(gpu, True)

    use_gpu = bool(tf.config.get_visible_devices("GPU"))
    mixed = training and use_gpu and cfg.get("mixed_precision", cfg["model_type"] != "convnext")
    if training and cfg.get("require_gpu") and not use_gpu:
        raise RuntimeError("This training profile requires a visible GPU.")
    keras.mixed_precision.set_global_policy("mixed_float16" if mixed else "float32")
    set_global_seed(cfg.get("seed", 42))
    print(f"Runtime: {'GPU' if use_gpu else 'CPU'}, {keras.mixed_precision.global_policy().name}")
