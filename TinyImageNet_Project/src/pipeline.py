"""Shared Tiny ImageNet input pipeline for training, evaluation and inference."""

from pathlib import Path

import keras
import tensorflow as tf


TRANSFER_MODELS = ("efficientnet", "convnext")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
AUTOTUNE = tf.data.AUTOTUNE


def resize_images(images, img_size):
    """Bicubic resize in float32 with the pixel range used in fine-tuning."""
    images = tf.cast(images, tf.float32)
    if tuple(images.shape[-3:-1]) != (img_size, img_size):
        images = tf.image.resize(images, (img_size, img_size), method="bicubic", antialias=True)
        images = tf.clip_by_value(images, 0.0, 255.0)
    return images


def normalize_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return (images - IMAGENET_MEAN) / IMAGENET_STD, labels


def preprocess_images(images, model_type, img_size):
    images = resize_images(images, img_size)
    if model_type not in TRANSFER_MODELS:
        images, _ = normalize_images(images, None)
    return images


def read_image(path, img_size):
    """Decode a single image the same way as the directory loader."""
    image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    return tf.image.resize(image, (img_size, img_size))


def _class_names(directory):
    return sorted(path.name for path in Path(directory).iterdir()
                  if path.is_dir() and not path.name.startswith("."))


def _read_directory(directory, cfg, class_names, *, shuffle=False, batch_size=None):
    return keras.utils.image_dataset_from_directory(
        directory,
        class_names=class_names,
        label_mode="categorical",
        image_size=(cfg["img_size"], cfg["img_size"]),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=cfg.get("seed", 42),
    )


def _set_ram_budget(dataset, cfg):
    ram_mib = cfg.get("tf_data_ram_mib")
    if ram_mib is None:
        return dataset
    options = tf.data.Options()
    options.autotune.ram_budget = int(ram_mib) * 1024**2
    return dataset.with_options(options)


def load_validation(cfg, class_names=None, *, cache=False):
    """Load the ordered native-resolution validation batches and their paths."""
    names = _class_names(cfg["val_dir"])
    if len(names) != cfg["num_classes"] or (class_names is not None and class_names != names):
        raise ValueError(f"Validation class folders do not match the expected classes: {cfg['val_dir']}")
    raw = _read_directory(cfg["val_dir"], cfg, names, batch_size=cfg["batch_size"])
    paths = raw.file_paths
    # Ensure that each class discovered on disk actually has supported images.
    populated = {Path(path).relative_to(cfg["val_dir"]).parts[0] for path in paths}
    if populated != set(names):
        raise ValueError(f"Validation classes have no readable image paths: {sorted(set(names) - populated)}")
    return _set_ram_budget(raw.cache() if cache else raw, cfg), names, paths


def load_training_data(cfg):
    """Share one optional native-resolution cache across fine-tuning phases."""
    names = _class_names(cfg["train_dir"])
    if len(names) != cfg["num_classes"]:
        raise ValueError(f"Expected {cfg['num_classes']} training classes in {cfg['train_dir']}, found {len(names)}.")
    cache = cfg.get("cache_dataset", False)
    train = _read_directory(cfg["train_dir"], cfg, names, shuffle=True, batch_size=None)
    populated = {Path(path).relative_to(cfg["train_dir"]).parts[0] for path in train.file_paths}
    if populated != set(names):
        raise ValueError(f"Training classes have no readable image paths: {sorted(set(names) - populated)}")
    if cache:
        buffer_size = min(4096, len(train.file_paths))
        train = train.cache().shuffle(
            buffer_size=buffer_size,
            seed=cfg.get("seed", 42),
            reshuffle_each_iteration=True,
        )
    val, names, paths = load_validation(cfg, names, cache=cache)
    return _set_ram_budget(train.batch(cfg["batch_size"]), cfg), val, names, paths


def validation_pipeline(raw, model_type, img_size):
    return raw.map(
        lambda images, labels: (preprocess_images(images, model_type, img_size), labels),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)


def make_augmentation(strong=False, *, rotation_degrees=None):
    """Run color and spatial transforms on raw float32 pixels."""
    strength = 0.15 if strong else 0.1
    rotation = strength if rotation_degrees is None else rotation_degrees / 360.0
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal", dtype="float32"),
        keras.layers.RandomRotation(rotation, dtype="float32"),
        keras.layers.RandomZoom(strength, dtype="float32"),
        keras.layers.RandomTranslation(0.1, 0.1, dtype="float32"),
        keras.layers.RandomBrightness(0.2, value_range=(0.0, 255.0), dtype="float32"),
        keras.layers.RandomContrast(0.2 if strong else 0.15, dtype="float32"),
    ], name="training_augmentation")


def _sample_beta(alpha):
    pair = tf.random.gamma([2], alpha)
    return tf.math.divide_no_nan(pair[0], tf.reduce_sum(pair))


def mixup(images, labels, alpha=0.4):
    lam = _sample_beta(alpha)
    order = tf.random.shuffle(tf.range(tf.shape(images)[0]))
    image_weight = tf.cast(lam, images.dtype)
    return (
        image_weight * images + (1 - image_weight) * tf.gather(images, order),
        lam * labels + (1 - lam) * tf.gather(labels, order),
    )


def cutmix(images, labels, alpha=1.0):
    size = tf.shape(images)
    height, width = size[1], size[2]
    cut_fraction = tf.sqrt(1 - _sample_beta(alpha))
    cut_h = tf.cast(tf.cast(height, tf.float32) * cut_fraction, tf.int32)
    cut_w = tf.cast(tf.cast(width, tf.float32) * cut_fraction, tf.int32)
    center_y = tf.random.uniform([], maxval=height, dtype=tf.int32)
    center_x = tf.random.uniform([], maxval=width, dtype=tf.int32)
    top, bottom = tf.unstack(tf.clip_by_value([center_y - cut_h // 2, center_y + (cut_h + 1) // 2], 0, height))
    left, right = tf.unstack(tf.clip_by_value([center_x - cut_w // 2, center_x + (cut_w + 1) // 2], 0, width))
    rows = tf.range(height)[:, None]
    cols = tf.range(width)[None, :]
    patch = (rows >= top) & (rows < bottom) & (cols >= left) & (cols < right)
    order = tf.random.shuffle(tf.range(size[0]))
    weight = tf.reduce_mean(tf.cast(patch, tf.float32))
    return (
        tf.where(patch[None, :, :, None], tf.gather(images, order), images),
        (1 - weight) * labels + weight * tf.gather(labels, order),
    )


def apply_mixup_or_cutmix(images, labels, mixup_prob=0.5):
    return tf.cond(
        tf.random.uniform([]) < mixup_prob,
        lambda: mixup(images, labels),
        lambda: cutmix(images, labels),
    )


def training_pipeline(
    raw, model_type, img_size, *, mixed_labels=True, strong=False,
    rotation_degrees=None, mix_probability=1.0, mixup_probability=0.5,
):
    if not 0.0 <= mix_probability <= 1.0 or not 0.0 <= mixup_probability <= 1.0:
        raise ValueError("Mixing probabilities must be in [0, 1].")
    augmentation = make_augmentation(strong, rotation_degrees=rotation_degrees)

    def prepare(images, labels):
        images = augmentation(resize_images(images, img_size), training=True)
        if model_type not in TRANSFER_MODELS:
            images, labels = normalize_images(images, labels)
        if mixed_labels and mix_probability == 1.0:
            images, labels = apply_mixup_or_cutmix(images, labels, mixup_probability)
        elif mixed_labels and mix_probability > 0.0:
            images, labels = tf.cond(
                tf.random.uniform([]) < mix_probability,
                lambda: apply_mixup_or_cutmix(images, labels, mixup_probability),
                lambda: (images, labels),
            )
        return images, labels

    return raw.map(prepare, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def get_datasets(cfg):
    raw_train, raw_val, names, paths = load_training_data(cfg)
    return (
        training_pipeline(raw_train, cfg["model_type"], cfg["img_size"]),
        validation_pipeline(raw_val, cfg["model_type"], cfg["img_size"]),
        names,
        paths,
    )
