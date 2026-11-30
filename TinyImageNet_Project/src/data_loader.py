"""Organize Tiny ImageNet validation images using the supplied annotations."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from src.utils import add_config_arguments, load_config


IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".gif"}


def validation_annotations(path):
    labels = {}
    with Path(path).open(newline="") as file:
        for row in csv.reader(file, delimiter="\t"):
            filename, class_id = row[:2]
            key = filename.casefold()
            if (key in labels or Path(filename).name != filename or Path(class_id).name != class_id
                    or class_id in {"", ".", ".."}):
                raise ValueError(f"Invalid validation annotation for {filename!r}.")
            labels[key] = (filename, class_id)
    if not labels:
        raise ValueError(f"No validation annotations found in {path}.")
    return labels


def organize_validation_data(images_dir=None):
    images = Path(images_dir or load_config()["val_dir"])
    val_root = images.parent
    annotations = validation_annotations(val_root / "val_annotations.txt")
    images.mkdir(exist_ok=True)

    # Index the flat, current and notebook-era layouts before moving any files.
    sources = defaultdict(list)
    for path in val_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            sources[path.name.casefold()].append(path)

    moves = []
    for key, (filename, class_id) in annotations.items():
        matches = sources[key]
        if len(matches) != 1:
            reason = "missing" if not matches else "duplicated"
            raise ValueError(f"Validation image {filename} is {reason}.")
        source = matches[0]
        target = images / class_id / filename
        if source != target:
            moves.append((source, target))

    unexpected = sources.keys() - annotations.keys()
    if unexpected:
        raise ValueError(f"Unexpected validation image {min(unexpected)}.")
    for source, target in moves:
        target.parent.mkdir(exist_ok=True)
        source.rename(target)
    print(f"Verified {len(annotations)} validation images and organized {len(moves)}.")
    return len(moves)


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    organize_validation_data(load_config(args.profile, args.config)["val_dir"])


if __name__ == "__main__":
    main()
