"""Fit the published backbone's classifier on fixed development-split features."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np
import tensorflow as tf

from src.models import get_input_size, get_model, get_model_type, load_checkpoint
from src.pipeline import load_training_data, preprocess_images
from src.utils import add_config_arguments, configure_runtime, load_config


def extract(feature_model, data, architecture, size):
    @tf.function(reduce_retracing=True)
    def compute(images):
        images = preprocess_images(images, architecture, size)
        return tf.cast(feature_model(images, training=False), tf.float32)

    features, labels = [], []
    for images, targets in data:
        features.append(compute(images).numpy())
        labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(labels)


def fit_linear_probe(cfg, output, *, epochs=24, initialize=None, fixed_epochs=False):
    if initialize is None and not cfg["pretrained"]:
        raise ValueError("Linear probing requires pretrained weights or a trained checkpoint.")
    configure_runtime(cfg, training=True)
    architecture = cfg["model_type"]
    if initialize is None:
        size = cfg.get("fine_tune_img_size", cfg.get("train_img_size", 224))
        model = get_model(
            architecture, (size, size, 3), cfg["num_classes"], pretrained=True,
            **cfg.get(f"{architecture}_kwargs", {}),
        )
        if cfg.get("vit_weights"):
            from src.deit import load_deit_weights
            load_deit_weights(model, cfg["vit_weights"], adapt_backbone=cfg.get("vit_adapt_weights", False))
    else:
        model = load_checkpoint(initialize)
        if get_model_type(model) != architecture or model.output_shape[-1] != cfg["num_classes"]:
            raise ValueError("The checkpoint architecture and class count must match the profile.")
        size = get_input_size(model)

    classifier = model.layers[-1]
    classifier.trainable = True
    extractor = keras.Model(model.inputs, classifier.input)
    raw_train, raw_val, _, _ = load_training_data(cfg)
    train_features, train_labels = extract(extractor, raw_train, architecture, size)
    print(f"Training features: {train_features.shape}", flush=True)
    if not fixed_epochs:
        val_features, val_labels = extract(extractor, raw_val, architecture, size)
        print(f"Development features: {val_features.shape}", flush=True)

    inputs = keras.Input(train_features.shape[1:])
    probe = keras.Model(inputs, classifier(inputs))
    probe.compile(optimizer=keras.optimizers.AdamW(cfg.get("probe_lr", 0.003), weight_decay=0.001),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    if fixed_epochs:
        history = probe.fit(train_features, train_labels, batch_size=512, epochs=epochs, verbose=2)
        metrics = {key: values[-1] for key, values in history.history.items()}
    else:
        original = None
        if initialize is not None:
            original = classifier.get_weights()
            original_metrics = probe.evaluate(val_features, val_labels, batch_size=512, verbose=0, return_dict=True)
        with TemporaryDirectory() as directory:
            best = str(Path(directory) / "classifier.weights.h5")
            probe.fit(
                train_features, train_labels, batch_size=512,
                validation_data=(val_features, val_labels), epochs=epochs, verbose=2,
                callbacks=[
                    keras.callbacks.ModelCheckpoint(
                        best, monitor="val_accuracy", save_best_only=True, save_weights_only=True, mode="max",
                    ),
                    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, mode="max"),
                ],
            )
            probe.load_weights(best)
        metrics = probe.evaluate(val_features, val_labels, batch_size=512, verbose=0, return_dict=True)
        if original is not None and metrics["accuracy"] <= original_metrics["accuracy"]:
            classifier.set_weights(original)
            metrics = original_metrics
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix in (".keras", ".h5", ".hdf5"):
        # A verified checkpoint may share this file through a hard link.
        # Replacing the path keeps the previously published model intact.
        with TemporaryDirectory(dir=output.parent) as directory:
            staged = Path(directory) / output.name
            model.save(staged)
            staged.replace(output)
    else:
        model.save(output)
    split = "training" if fixed_epochs else "development"
    print(f"Linear probe {split} accuracy {metrics['accuracy']:.4%}. Saved to {output}.", flush=True)
    return metrics


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__), default="convnext")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--initialize", type=Path, help="Refit the classifier of a trained checkpoint.")
    parser.add_argument("--fixed-epochs", action="store_true",
                        help="Fit the specified number of epochs without development-based selection.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    fit_linear_probe(
        load_config(args.profile, args.config), args.output, epochs=args.epochs,
        initialize=args.initialize, fixed_epochs=args.fixed_epochs,
    )


if __name__ == "__main__":
    main()
