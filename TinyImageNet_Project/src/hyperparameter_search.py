"""Run an Optuna study using the standard training pipeline."""

import argparse

import keras
import optuna

from src.models import get_model
from src.pipeline import TRANSFER_MODELS, get_datasets
from src.train import compile_classifier
from src.utils import add_config_arguments, configure_runtime, load_config, set_global_seed


MODEL_TYPES = ("vit", "resnet", *TRANSFER_MODELS)


def build_search_space(trial, model_type):
    parameters = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.1, 0.5),
    }
    if model_type == "vit":
        parameters.update(
            patch_size=trial.suggest_categorical("patch_size", [4, 8]),
            projection_dim=trial.suggest_categorical("projection_dim", [64, 128, 192]),
            num_heads=trial.suggest_categorical("num_heads", [4, 8, 12]),
            transformer_layers=trial.suggest_int("transformer_layers", 4, 10),
        )
    elif model_type == "resnet":
        parameters["base_filters"] = trial.suggest_categorical("base_filters", [32, 64, 96])
    return parameters


class ValidationPruner(keras.callbacks.Callback):
    def __init__(self, trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch, logs=None):
        self.trial.report(logs["val_accuracy"], epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def _trial_config(cfg, model_type):
    return {**cfg, "model_type": model_type,
            "pretrained": cfg["pretrained"] and model_type in TRANSFER_MODELS}


def objective(trial, model_type, cfg=None, datasets=None, epochs=10):
    cfg = _trial_config(cfg or load_config("desktop"), model_type)
    if datasets is None:
        configure_runtime(cfg, training=True)
        train_ds, val_ds, _, _ = get_datasets(cfg)
    else:
        train_ds, val_ds = datasets
    set_global_seed(cfg["seed"])
    parameters = build_search_space(trial, model_type)
    lr = parameters.pop("learning_rate")
    wd = parameters.pop("weight_decay")
    size = cfg["img_size"]

    try:
        model = get_model(
            model_type, (size, size, 3), cfg["num_classes"], cfg["pretrained"],
            **{**cfg.get(f"{model_type}_kwargs", {}), **parameters},
        )
        compile_classifier(model, cfg, learning_rate=lr, weight_decay=wd)
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs, verbose=0,
            callbacks=[ValidationPruner(trial)],
        )
        return max(history.history["val_accuracy"])
    finally:
        keras.backend.clear_session()


def run_search(model_type="vit", trials=30, cfg=None, epochs=10, storage="sqlite:///optuna.db"):
    cfg = _trial_config(cfg or load_config("desktop"), model_type)
    configure_runtime(cfg, training=True)
    train_ds, val_ds, _, _ = get_datasets(cfg)
    study = optuna.create_study(
        study_name=f"{model_type}_tinyimagenet_search",
        direction="maximize", storage=storage, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
    )
    study.optimize(lambda trial: objective(trial, model_type, cfg, (train_ds, val_ds), epochs), n_trials=trials)
    print(f"Best validation accuracy {study.best_value:.4%}")
    print(f"Best parameters {study.best_params}")
    return study


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--model", choices=MODEL_TYPES, default="vit")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--storage", default="sqlite:///optuna.db")
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("--trials and --epochs must be positive.")
    run_search(args.model, args.trials, load_config(args.profile, args.config), args.epochs, args.storage)


if __name__ == "__main__":
    main()
