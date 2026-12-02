"""Evaluate Tiny ImageNet checkpoints and export per-image and per-class results."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.inference import predict_validation, validation_accuracy
from src.models import load_checkpoint
from src.pipeline import load_validation
from src.utils import add_config_arguments, configure_runtime, load_config


def write_evaluation(probabilities, targets, class_names, model_name, logs_dir, image_paths, predicted=None):
    """Write per-image and per-class reports. ``predicted`` overrides the argmax, as in hard voting."""
    accuracy = validation_accuracy(probabilities, targets)
    count = len(class_names)
    if probabilities.shape != (len(image_paths), count) or len(targets) != len(image_paths):
        raise ValueError("Prediction count or class count does not match validation metadata.")

    if predicted is None:
        predicted = probabilities.argmax(axis=1)
    else:
        predicted = np.asarray(predicted)
        if predicted.shape != targets.shape:
            raise ValueError("Predicted labels do not match the validation targets.")
        accuracy = float(np.mean(predicted == targets))
    names = np.asarray(class_names)
    labels = np.arange(count)
    output = Path(logs_dir) / "evaluation" / model_name
    output.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "image_path": image_paths,
        "true_label_index": targets,
        "predicted_label_index": predicted,
        "confidence": probabilities[np.arange(len(predicted)), predicted],
        "true_label": names[targets],
        "predicted_label": names[predicted],
    })
    predictions.to_csv(output / "predictions.csv", index=False)
    errors = predictions[predictions.true_label_index != predictions.predicted_label_index]
    errors.sort_values("confidence", ascending=False).to_csv(
        output / "misclassified_images.csv", index=False,
    )
    (errors.groupby(["true_label", "predicted_label"]).size()
     .rename_axis(["true_class", "predicted_class"])
     .reset_index(name="count").sort_values("count", ascending=False)
     .to_csv(output / "most_confused_pairs.csv", index=False))

    matrix = confusion_matrix(targets, predicted, labels=labels)
    counts = matrix.sum(axis=1)
    per_class = np.divide(matrix.diagonal(), counts, out=np.zeros(count), where=counts > 0)
    pd.DataFrame({"class": names, "accuracy": per_class, "samples": counts}).sort_values(
        "accuracy",
    ).to_csv(output / "hardest_classes.csv", index=False)
    report = classification_report(targets, predicted, labels=labels, target_names=class_names, zero_division=0)
    (output / "classification_report.txt").write_text(report)

    fig = Figure(figsize=(12, 10))
    axis = fig.subplots()
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    axis.set(title="Confusion Matrix", xlabel="Predicted", ylabel="True", xticks=[], yticks=[])
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png")

    k = min(5, count)
    highest = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
    top_k = float(np.mean(np.any(highest == targets[:, None], axis=1)))
    print(f"{model_name}: top-1 {accuracy:.2%}, top-{k} {top_k:.2%}. Reports in {output}")
    return {"accuracy": accuracy, "top_k_accuracy": top_k, "output_dir": output}


def evaluate_model(model, dataset, class_names, model_name, logs_dir, image_paths):
    """Generate reports from a validation dataset already prepared for the model."""
    probabilities, targets = predict_validation(model, dataset, preprocess=False)
    return write_evaluation(probabilities, targets, class_names, model_name, logs_dir, image_paths)


def evaluate_checkpoint(path, cfg):
    raw, names, paths = load_validation(cfg, cache=cfg.get("cache_dataset", False))
    model = load_checkpoint(path)
    probabilities, targets = predict_validation(model, raw)
    return write_evaluation(probabilities, targets, names, Path(path).stem, cfg["logs_dir"], paths)


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.profile, args.config)
    configure_runtime(cfg)
    evaluate_checkpoint(args.model, cfg)


if __name__ == "__main__":
    main()
