"""Checkpoint selection and experiment output for training runs."""

import csv
from datetime import datetime
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from filelock import FileLock
import keras
import pandas as pd
import yaml

from src.inference import predict_validation, validation_accuracy
from src.models import load_checkpoint
from src.plotting import generate_training_plot


EXPERIMENT_COLUMNS = (
    "Profile", "Date", "Start_Time", "End_Time", "Duration", "Model",
    "Pretrained", "Epochs_Run", "Train_Loss", "Train_Accuracy",
    "Val_Loss", "Val_Accuracy", "Dropout_Rate", "Learning_Rate",
    "Batch_Size", "Weight_Decay", "Label_Smoothing", "History_File",
    "Run_ID", "Phase", "Seed", "Input_Size", "Run_Checkpoint", "Published_Checkpoint",
)


def start_run(cfg):
    started = datetime.now()
    run_id = f"{cfg['model_type']}_{started:%Y%m%d-%H%M%S}_{uuid4().hex[:8]}"
    directory = Path(cfg["models_dir"]) / "runs" / run_id
    directory.mkdir(parents=True)
    (directory / "run_config.yaml").write_text(yaml.safe_dump(cfg))
    Path(cfg["logs_dir"]).mkdir(parents=True, exist_ok=True)
    return run_id, directory, started


def fit_callbacks(cfg, run_id, phase, checkpoint, patience, extra=()):
    return [
        keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_accuracy", mode="max", save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=patience, verbose=1,
        ),
        *extra,
        keras.callbacks.TensorBoard(
            log_dir=str(Path(cfg["logs_dir"]) / "tensorboard" / run_id / phase),
        ),
    ]


def save_history(cfg, run_id, phase, history):
    frame = pd.DataFrame(history.history)
    if "val_accuracy" not in frame or not frame["val_accuracy"].map(math.isfinite).any():
        raise RuntimeError(f"{phase} completed without a finite validation accuracy.")
    frame.insert(0, "epoch", range(1, len(frame) + 1))
    best = frame.loc[frame["val_accuracy"].where(frame["val_accuracy"].map(math.isfinite)).idxmax()]
    filename = f"{run_id}_{phase}_history.csv"
    path = Path(cfg["logs_dir"]) / filename
    frame.to_csv(path, index=False)
    generate_training_plot(path, cfg["model_type"], cfg["logs_dir"])
    return best, filename


def legacy_phase_checkpoints(directory, model_type):
    return [Path(directory) / f"{model_type}_{phase}_best.keras" for phase in ("p2a", "p1")]


def _checkpoint_accuracy(path, raw_val):
    model = load_checkpoint(path)
    return validation_accuracy(*predict_validation(model, raw_val))


def _archive_checkpoint(path):
    archive = path.parent / "archive"
    archive.mkdir(exist_ok=True)
    os.link(path, archive / f"{path.stem}_{uuid4().hex[:8]}.keras")


def publish_best_checkpoint(destination, raw_val, *, candidate=None, legacy=()):
    """Keep the highest-scoring compatible artifact and atomically publish it.

    Candidate is the path and validation score recorded during this run.
    Existing artifacts are scored on the same validation data, independently
    of the historical CSV. Run checkpoints remain available after promotion.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        best_path, best_score = None, -math.inf
        seen = set()
        for path in (destination, *legacy):
            if not path.is_file():
                continue
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            try:
                score = _checkpoint_accuracy(path, raw_val)
            except (OSError, TypeError, ValueError) as error:
                print(f"Cannot compare {path.name}: {error}")
                continue
            print(f"{path.name} validation accuracy {score:.4%}")
            if score > best_score:
                best_path, best_score = path, score

        if candidate is not None:
            path, score = candidate
            if math.isfinite(score) and score > best_score + 1e-7:
                best_path, best_score = Path(path), score

        if best_path is None:
            raise RuntimeError("No usable checkpoint was found.")
        if best_path != destination:
            if destination.exists() and destination.stat().st_nlink == 1:
                _archive_checkpoint(destination)
            staged = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
            try:
                os.link(best_path, staged)
                os.replace(staged, destination)
            finally:
                staged.unlink(missing_ok=True)

        print(f"Best checkpoint {destination} ({best_score:.4%})")
        return destination, best_score


def append_experiment(cfg, run_id, started, phase, best, history_file,
                      run_checkpoint, published, *, epochs, input_size,
                      learning_rate, weight_decay):
    """Append a compatible CSV row and retain the historical optional column."""
    ended = datetime.now()
    hours, rest = divmod(int((ended - started).total_seconds()), 3600)
    model_type = cfg["model_type"]
    dropout = cfg.get(f"{model_type}_kwargs", {}).get("dropout_rate", 0.3)
    row = {
        "Profile": cfg["profile_name"].upper(),
        "Date": started.strftime("%d/%m/%Y"),
        "Start_Time": started.strftime("%H:%M"),
        "End_Time": ended.strftime("%H:%M"),
        "Duration": f"{hours}h {rest // 60}m",
        "Model": model_type.upper(),
        "Pretrained": cfg["pretrained"],
        "Epochs_Run": epochs,
        "Train_Loss": round(best["loss"], 4),
        "Train_Accuracy": round(best["accuracy"], 4),
        "Val_Loss": round(best["val_loss"], 4),
        "Val_Accuracy": round(best["val_accuracy"], 4),
        "Dropout_Rate": dropout,
        "Learning_Rate": learning_rate,
        "Batch_Size": cfg["batch_size"],
        "Weight_Decay": weight_decay,
        "Label_Smoothing": cfg["label_smoothing"],
        "History_File": history_file,
        "Run_ID": run_id,
        "Phase": phase,
        "Seed": cfg["seed"],
        "Input_Size": input_size,
        "Run_Checkpoint": str(Path(run_checkpoint).relative_to(cfg["models_dir"])),
        "Published_Checkpoint": Path(published).name,
    }
    path = Path(cfg["logs_dir"]) / "experiment_logs.csv"
    with FileLock(str(path) + ".lock"):
        previous = []
        columns = list(EXPERIMENT_COLUMNS)
        if path.is_file():
            with path.open(newline="") as file:
                reader = csv.DictReader(file)
                columns.extend(name for name in (reader.fieldnames or []) if name not in columns)
                for old_row in reader:
                    extra = old_row.pop(None, [])
                    if extra and "History_File" not in old_row:
                        old_row["History_File"] = extra[0]
                    previous.append(old_row)
        previous.append(row)
        with NamedTemporaryFile("w", newline="", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(previous)
                file.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
