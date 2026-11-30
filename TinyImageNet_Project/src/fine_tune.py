"""Three-phase Tiny ImageNet transfer learning with checkpoint selection."""

import argparse
from pathlib import Path

import keras
import tensorflow as tf

from src.artifacts import (
    append_experiment, fit_callbacks, legacy_phase_checkpoints, publish_best_checkpoint,
    save_history, start_run,
)
from src.evaluation import evaluate_model
from src.models import get_model, load_checkpoint, set_backbone_trainable
from src.pipeline import (
    TRANSFER_MODELS, load_training_data, load_validation, training_pipeline, validation_pipeline,
)
from src.train import OneCycleScheduler, compile_classifier
from src.utils import add_config_arguments, configure_runtime, load_config


class LinearWarmup(keras.callbacks.Callback):
    """Ramp the optimizer learning rate from 1e-6 to the phase target."""

    def __init__(self, target_lr, warmup_epochs, steps_per_epoch):
        super().__init__()
        self.target_lr = target_lr
        self.warmup_steps = warmup_epochs * steps_per_epoch
        self.step = 0

    def on_train_batch_begin(self, batch, logs=None):
        if self.step <= self.warmup_steps:
            progress = min(self.step / max(self.warmup_steps, 1), 1.0)
            self.model.optimizer.learning_rate = 1e-6 + (self.target_lr - 1e-6) * progress
            self.step += 1

    def on_epoch_end(self, epoch, logs=None):
        logs["learning_rate"] = float(self.model.optimizer.learning_rate.numpy())


def _publish(cfg, raw_val, candidate=None):
    model_type = cfg["model_type"]
    destination = Path(cfg["models_dir"]) / f"{model_type}_finetuned_best.keras"
    legacy = legacy_phase_checkpoints(cfg["models_dir"], model_type)
    return publish_best_checkpoint(destination, raw_val, candidate=candidate, legacy=legacy)


def fine_tune(cfg=None, *, phase_only=None, initialize=None):
    cfg = {**(cfg or load_config("desktop"))}
    if phase_only is not None:
        cfg["phase_only"] = phase_only
    if initialize is not None:
        cfg["initial_checkpoint"] = str(Path(initialize).resolve())
    model_type = cfg["model_type"]
    if model_type not in TRANSFER_MODELS or not cfg["pretrained"]:
        raise ValueError("Fine-tuning requires EfficientNet or ConvNeXt with pretrained: true.")

    if phase_only in ("p2a", "p2b") and initialize is None:
        raise ValueError("Starting at Phase 2 requires a preceding checkpoint.")

    configure_runtime(cfg, training=True)
    img_size = cfg.get("fine_tune_img_size", 224)
    raw_train, raw_val, names, paths = load_training_data(cfg)
    rotation = cfg.get("rotation_degrees")
    clean = training_pipeline(
        raw_train, model_type, img_size, mixed_labels=False, strong=True, rotation_degrees=rotation,
    )
    mixed = training_pipeline(
        raw_train, model_type, img_size, strong=True, rotation_degrees=rotation,
        mix_probability=cfg.get("mix_probability", 1.0),
        mixup_probability=cfg.get("mixup_probability", 0.5),
    )
    val = validation_pipeline(raw_val, model_type, img_size)
    steps = int(tf.data.experimental.cardinality(raw_train).numpy())
    model = get_model(
        model_type, (img_size, img_size, 3), cfg["num_classes"], pretrained=initialize is None,
        **cfg.get(f"{model_type}_kwargs", {}),
    )

    if initialize is not None:
        model.load_weights(initialize)

    run_id, directory, started = start_run(cfg)
    head_epochs = cfg.get("head_epochs", 20)
    adapt_epochs = cfg.get("adapt_epochs", 30)
    adapt_lr = float(cfg.get("adapt_lr", 1e-4))
    polish_lr = float(cfg.get("polish_lr", 3e-5))
    head_weight_decay = float(cfg["weight_decay"])
    tune_weight_decay = float(cfg.get("fine_tune_weight_decay", 1e-5))
    n_unfreeze = cfg.get("unfreeze_layers", 9999 if model_type == "convnext" else 200)
    warmup = cfg.get("adapt_warmup_epochs", 5)
    adapt_schedule = (
        OneCycleScheduler(adapt_lr, steps * adapt_epochs, warmup_fraction=warmup / max(adapt_epochs, 1))
        if cfg.get("adapt_cosine") else LinearWarmup(adapt_lr, warmup, steps)
    )
    polish_schedule = keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy", mode="max", factor=0.5,
        patience=cfg.get("plateau_patience", 10), min_lr=1e-8,
    )

    phases = [
        ("p1", clean, head_epochs, cfg.get("head_patience", 8), cfg["max_lr"],
         head_weight_decay, None, OneCycleScheduler(cfg["max_lr"], steps * head_epochs)),
        ("p2a", clean, adapt_epochs, cfg.get("adapt_patience", 10), adapt_lr,
         tune_weight_decay, 1.0, adapt_schedule),
        ("p2b", mixed, cfg["epochs"], cfg["patience"], polish_lr,
         tune_weight_decay, 1.0, polish_schedule),
    ]

    if phase_only is not None:
        phases = [phase for phase in phases if phase[0] == phase_only]
    else:
        phases = [phase for phase in phases if phase[0] != "p2b" or phase[2] != 0]

    winner = None
    best_score = -1.0
    trained_epochs = 0
    for phase, dataset, epochs, patience, lr, wd, clipnorm, scheduler in phases:
        if epochs <= 0:
            raise ValueError(f"{phase} needs at least one training epoch.")
        print(f"Training {model_type} {phase} at {img_size}×{img_size}")
        if phase == "p1":
            set_backbone_trainable(model, trainable=False)
        else:
            set_backbone_trainable(
                model, trainable=True, num_layers_to_unfreeze=n_unfreeze,
                freeze_batch_norm=cfg.get("freeze_backbone_bn", False),
            )
        compile_classifier(model, cfg, learning_rate=lr, weight_decay=wd, clipnorm=clipnorm)
        checkpoint = directory / f"{phase}_best.keras"
        callbacks = fit_callbacks(cfg, run_id, phase, checkpoint, patience, extra=[scheduler])
        history = model.fit(
            dataset, validation_data=val, epochs=epochs, callbacks=callbacks,
            verbose=cfg.get("verbose", "auto"),
        )
        metrics, filename = save_history(cfg, run_id, phase, history)
        trained_epochs += len(history.epoch)
        print(f"{phase} best validation accuracy {metrics['val_accuracy']:.4%}")
        if metrics["val_accuracy"] > best_score:
            best_score = metrics["val_accuracy"]
            best_lr = metrics.get("learning_rate", metrics.get("lr", lr))
            winner = phase, checkpoint, metrics, filename, best_lr, wd
        if phase != "p2b":
            model.load_weights(checkpoint)
        del history, callbacks
    del model, scheduler, phases

    best_phase, run_best, best_metrics, history_file, best_lr, best_wd = winner
    published, _ = _publish(cfg, raw_val, candidate=(run_best, best_score))
    append_experiment(
        cfg, run_id, started, best_phase, best_metrics, history_file, run_best, published,
        epochs=trained_epochs, input_size=img_size, learning_rate=best_lr, weight_decay=best_wd,
    )
    run_model = load_checkpoint(run_best)
    return evaluate_model(run_model, val, names, run_id, cfg["logs_dir"], paths)


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--select-existing", action="store_true",
        help="Validate the current and legacy phase checkpoints and publish the best.",
    )
    parser.add_argument("--phase", choices=("p1", "p2a", "p2b"), help="Run only this phase.")
    parser.add_argument("--initialize", type=Path, help="Start from a compatible training checkpoint.")
    args = parser.parse_args()
    cfg = load_config(args.profile, args.config)
    if args.select_existing:
        if cfg["model_type"] not in TRANSFER_MODELS:
            parser.error("--select-existing requires an EfficientNet or ConvNeXt profile.")
        configure_runtime(cfg)
        raw_val, _, _ = load_validation(cfg)
        _publish(cfg, raw_val)
    else:
        fine_tune(cfg, phase_only=args.phase, initialize=args.initialize)


if __name__ == "__main__":
    main()
