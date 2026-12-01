"""Standard Tiny ImageNet training at the configured native resolution."""

import argparse
import math
from pathlib import Path

import keras
import tensorflow as tf

from src.artifacts import (
    append_experiment, fit_callbacks, publish_best_checkpoint, save_history, start_run,
)
from src.distillation import DistilledClassifier
from src.evaluation import evaluate_model
from src.models import get_model, load_checkpoint
from src.pipeline import load_training_data, training_pipeline, validation_pipeline
# Preserve imports used by callers of the original training module.
from src.pipeline import (
    apply_mixup_or_cutmix as apply_mixup_or_cutmix,
    cutmix as cutmix,
    get_datasets as get_datasets,
    mixup as mixup,
    normalize_images as normalize_images,
)
from src.utils import add_config_arguments, configure_runtime, load_config


class OneCycleScheduler(keras.callbacks.Callback):
    """Linear warmup followed by cosine decay."""

    def __init__(self, max_lr, total_steps, warmup_fraction=0.3, min_lr=1e-7):
        super().__init__()
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.step = 0
        self.warmup_fraction = warmup_fraction
        self.min_lr = min_lr

    def on_train_batch_begin(self, batch, logs=None):
        pct = min(self.step / max(self.total_steps, 1), 1.0)
        warmup = self.warmup_fraction
        if pct < warmup:
            lr = self.max_lr * pct / warmup
        else:
            progress = (pct - warmup) / max(1 - warmup, 1e-7)
            lr = self.max_lr * 0.5 * (1 + math.cos(math.pi * progress))
        self.model.optimizer.learning_rate = max(lr, self.min_lr)
        self.step += 1

    def on_epoch_end(self, epoch, logs=None):
        logs["learning_rate"] = float(self.model.optimizer.learning_rate.numpy())


def compile_classifier(model, cfg, *, learning_rate, weight_decay, clipnorm=1.0):
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=weight_decay, clipnorm=clipnorm,
        ),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=float(cfg["label_smoothing"])),
        metrics=["accuracy"],
    )


def train(cfg=None, *, teacher_path=None, initialize=None):
    cfg = {**(cfg or load_config("desktop"))}
    if teacher_path is not None:
        cfg["teacher_checkpoint"] = str(Path(teacher_path).resolve())
    if initialize is not None:
        cfg["initial_checkpoint"] = str(Path(initialize).resolve())
    model_type = cfg["model_type"]
    img_size = cfg.get("train_img_size", cfg["img_size"])
    vit_weights = cfg.get("vit_weights")
    if cfg["pretrained"] and model_type in ("resnet", "vit") and not (model_type == "vit" and vit_weights):
        raise ValueError(f"No ImageNet weights are available for {model_type}.")

    configure_runtime(cfg, training=True)
    raw_train, raw_val, names, paths = load_training_data(cfg)
    train_ds = training_pipeline(
        raw_train, model_type, img_size, rotation_degrees=cfg.get("rotation_degrees"),
        mix_probability=cfg.get("mix_probability", 1.0),
        mixup_probability=cfg.get("mixup_probability", 0.5),
    )
    val_ds = validation_pipeline(raw_val, model_type, img_size)

    model = get_model(
        model_type, (img_size, img_size, 3), cfg["num_classes"], cfg["pretrained"] and initialize is None,
        **cfg.get(f"{model_type}_kwargs", {}),
    )
    if initialize is not None:
        model.load_weights(initialize)
    elif vit_weights:
        from src.deit import load_deit_weights
        load_deit_weights(model, vit_weights, adapt_backbone=cfg.get("vit_adapt_weights", False))
    if teacher_path is not None:
        model = DistilledClassifier(
            model, load_checkpoint(teacher_path), temperature=cfg.get("distillation_temperature", 2.0),
            teacher_weight=cfg.get("distillation_weight", 0.6),
        )
    weight_decay = float(cfg["weight_decay"])
    compile_classifier(model, cfg, learning_rate=cfg["learning_rate"], weight_decay=weight_decay)

    run_id, directory, started = start_run(cfg)
    run_checkpoint = directory / "best.keras"
    steps = int(tf.data.experimental.cardinality(train_ds).numpy())
    callbacks = fit_callbacks(
        cfg, run_id, "train", run_checkpoint, cfg["patience"],
        extra=[OneCycleScheduler(
            cfg["max_lr"], steps * cfg["epochs"],
            warmup_fraction=cfg.get("warmup_fraction", 0.3),
        )],
    )
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=cfg["epochs"], callbacks=callbacks,
        verbose=cfg.get("verbose", "auto"),
    )
    best, filename = save_history(cfg, run_id, "train", history)
    trained_epochs = len(history.epoch)
    del history, callbacks, model

    regime = "pretrained" if cfg["pretrained"] else "scratch"
    if teacher_path is not None:
        regime = f"{regime}_distilled"
    destination = directory.parent.parent / f"{model_type}_{regime}_best.keras"
    published, _ = publish_best_checkpoint(
        destination, raw_val, candidate=(run_checkpoint, best["val_accuracy"]),
    )
    append_experiment(
        cfg, run_id, started, "train", best, filename, run_checkpoint, published,
        epochs=trained_epochs, input_size=img_size, learning_rate=best["learning_rate"],
        weight_decay=weight_decay,
    )
    # The run report always describes the run checkpoint and has a unique path.
    run_model = load_checkpoint(run_checkpoint)
    return evaluate_model(run_model, val_ds, names, run_id, cfg["logs_dir"], paths)


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--teacher", help="Frozen teacher checkpoint for knowledge distillation.")
    parser.add_argument("--initialize", help="Warm-start from a compatible classifier checkpoint.")
    args = parser.parse_args()
    train(load_config(args.profile, args.config), teacher_path=args.teacher, initialize=args.initialize)


if __name__ == "__main__":
    main()
