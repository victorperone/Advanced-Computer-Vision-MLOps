"""Check Tiny ImageNet class coverage and validation annotations."""

import argparse
from pathlib import Path

from src.data_loader import IMAGE_SUFFIXES, validation_annotations
from src.utils import add_config_arguments, load_config


def class_image_counts(directory):
    return {
        folder.name: sum(path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                         for path in folder.rglob("*"))
        for folder in Path(directory).iterdir() if folder.is_dir() and not folder.name.startswith(".")
    }


def check_data(cfg):
    train_counts = class_image_counts(cfg["train_dir"])
    val_counts = class_image_counts(cfg["val_dir"])
    if len(train_counts) != cfg["num_classes"] or train_counts.keys() != val_counts.keys():
        raise ValueError("Training and validation must have the same configured class folders.")
    if not all(train_counts.values()) or not all(val_counts.values()):
        raise ValueError("Every class folder must contain images.")

    val = Path(cfg["val_dir"])
    annotations = val.parent / "val_annotations.txt"
    if annotations.exists():
        expected = validation_annotations(annotations)
        observed = {}
        for path in val.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                key = path.name.casefold()
                if key in observed:
                    raise ValueError(f"Duplicate validation image {path.name}.")
                observed[key] = path.relative_to(val).parts[0]
        if observed != {key: label for key, (_, label) in expected.items()}:
            raise ValueError("Validation images do not match their annotations.")

    print(f"Training: {sum(train_counts.values()):,} images in {len(train_counts)} classes.")
    print(f"Validation: {sum(val_counts.values()):,} images in {len(val_counts)} classes.")


if __name__ == "__main__":
    args = add_config_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    check_data(load_config(args.profile, args.config))
