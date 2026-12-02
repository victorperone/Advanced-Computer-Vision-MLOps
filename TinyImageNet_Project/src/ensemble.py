"""Ensemble saved Tiny ImageNet models with optional test-time augmentation."""

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from src.evaluation import write_evaluation
from src.inference import predict_validation, validation_accuracy
from src.inference import tta_augment as tta_augment
from src.models import get_model_type, load_checkpoint
from src.pipeline import load_validation
from src.utils import add_config_arguments, configure_runtime, load_config


def predict_with_tta(model, dataset):
    return predict_validation(model, dataset, use_tta=True, preprocess=False)[0]


def predict_without_tta(model, dataset):
    return predict_validation(model, dataset, preprocess=False)[0]


def soft_vote(prob_matrices):
    return np.argmax(np.mean(prob_matrices, axis=0), axis=1)


def hard_vote(prob_matrices):
    probabilities = np.asarray(prob_matrices)
    _, images, classes = probabilities.shape
    votes = probabilities.argmax(axis=2)
    counts = np.zeros((images, classes), dtype=np.int32)
    np.add.at(counts, (np.arange(images)[None, :], votes), 1)
    eligible = counts == counts.max(axis=1, keepdims=True)
    tie_break = np.where(eligible, probabilities.mean(axis=0), -np.inf)
    return np.argmax(tie_break, axis=1)


def save_ensemble(output, prob_matrices, targets, class_names, image_paths, *, method, use_tta, members):
    """Write the standard evaluation reports for an ensemble plus a JSON summary.

    ``members`` maps each checkpoint path to its own validation accuracy.
    """
    probabilities = np.mean(prob_matrices, axis=0)
    predicted = hard_vote(prob_matrices) if method == "hard" else soft_vote(prob_matrices)
    output = Path(output)
    result = write_evaluation(probabilities, targets, class_names, "ensemble", output, image_paths,
                              predicted=predicted)
    summary = {
        "method": method,
        "tta": bool(use_tta),
        "accuracy": result["accuracy"],
        "top_k_accuracy": result["top_k_accuracy"],
        "images": len(targets),
        "members": [{"path": str(path), "accuracy": accuracy} for path, accuracy in members.items()],
    }
    (output / "ensemble.json").write_text(json.dumps(summary, indent=2) + "\n")
    return result


def _model_paths(directory):
    seen = set()
    for path in sorted(Path(directory).glob("*.keras")):
        info = path.stat()
        identity = (info.st_dev, info.st_ino)
        if identity not in seen:
            yield path
            seen.add(identity)


def run_ensemble(method="soft", use_tta=False, cfg=None, model_paths=None, output=None):
    cfg = cfg or load_config("desktop")
    configure_runtime(cfg)
    paths = [Path(path) for path in model_paths] if model_paths else list(_model_paths(cfg["models_dir"]))
    if not paths:
        raise ValueError(f"No .keras checkpoints found in {cfg['models_dir']}.")

    raw, class_names, image_paths = load_validation(cfg, cache=cfg.get("cache_dataset", False))
    results = {}
    for path in paths:
        try:
            model = load_checkpoint(path)
            model_type = get_model_type(model)
            probs, targets = predict_validation(model, raw, use_tta=bool(model_paths and use_tta))
            accuracy = validation_accuracy(probs, targets)
        except (OSError, TypeError, ValueError) as error:
            if model_paths:
                raise
            print(f"Skipping {path.name}: {error}")
            continue
        finally:
            keras.backend.clear_session()

        key = path.resolve() if model_paths else model_type
        if key not in results or accuracy > results[key][0]:
            results[key] = (accuracy, path, probs, targets)
        print(f"{path.name}: validation accuracy {accuracy:.2%}")
        del model

    if not results:
        raise RuntimeError("No compatible checkpoints could be evaluated.")

    selected, members = [], {}
    for accuracy, path, probs, targets in results.values():
        if use_tta and not model_paths:
            model = load_checkpoint(path)
            probs, targets = predict_validation(model, raw, use_tta=True)
            accuracy = validation_accuracy(probs, targets)
            del model
            keras.backend.clear_session()
        print(f"Using {path.name}: {accuracy:.2%}")
        selected.append(probs)
        members[path] = accuracy

    predicted = hard_vote(selected) if method == "hard" else soft_vote(selected)
    accuracy = float(np.mean(predicted == targets))
    print(f"{method.title()} voting with {len(selected)} model(s): {accuracy:.2%} validation accuracy")
    if output is not None:
        save_ensemble(output, selected, targets, class_names, image_paths,
                      method=method, use_tta=use_tta, members=members)
    return accuracy


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--method", choices=("soft", "hard"), default="soft")
    parser.add_argument("--tta", action="store_true", help="Average six geometric views per model.")
    parser.add_argument("--model", type=Path, action="append", help="Checkpoint to include. Repeat to select several.")
    parser.add_argument("--output", type=Path,
                        help="Write predictions and reports to OUTPUT/evaluation/ensemble/ and a summary to OUTPUT/ensemble.json.")
    args = parser.parse_args()
    run_ensemble(args.method, args.tta, load_config(args.profile, args.config), args.model, args.output)


if __name__ == "__main__":
    main()
