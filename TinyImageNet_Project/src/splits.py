"""Create a reproducible Tiny ImageNet development split using image symlinks."""

import argparse
import csv
import hashlib
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from src.data_loader import IMAGE_SUFFIXES
from src.utils import PROJECT_ROOT


def create_development_split(source, destination, *, per_class=50, seed=42):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    classes = sorted(folder for folder in source.iterdir() if folder.is_dir())
    if not classes or per_class < 1:
        raise ValueError("The split requires class folders and a positive development size.")
    rows = []
    for folder in classes:
        images = sorted(path for path in folder.rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if len(images) <= per_class:
            raise ValueError(f"{folder.name} needs more than {per_class} images.")
        relative_paths = [path.relative_to(source).as_posix() for path in images]
        # An independent class seed keeps the membership stable when classes are added.
        class_seed = int.from_bytes(hashlib.sha256(f"{seed}/{folder.name}".encode()).digest(), "big")
        selected = set(random.Random(class_seed).sample(relative_paths, per_class))
        rows.extend(("dev" if name in selected else "train", folder.name, name)
                    for name in relative_paths)

    manifest = destination / "manifest.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "split"
        staged.mkdir()
        with (staged / manifest.name).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("split", "class", "source"))
            writer.writerows(rows)
        if destination.exists():
            if not manifest.is_file() or manifest.read_bytes() != (staged / manifest.name).read_bytes():
                raise ValueError(f"Existing split differs from the requested split: {destination}.")
            for split, label, relative in rows:
                image = source / relative
                link = destination / split / label / image.name
                if not link.is_symlink() or link.readlink() != image:
                    raise ValueError(f"Missing or changed development image: {link}.")
        else:
            for split, label in {(split, label) for split, label, _ in rows}:
                (staged / split / label).mkdir(parents=True)
            for split, label, relative in rows:
                image = source / relative
                (staged / split / label / image.name).symlink_to(image)
            staged.rename(destination)
    development = len(classes) * per_class
    print(f"Development split: {len(rows) - development:,} training and {development:,} development images.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data/tiny-imagenet-200/train")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/tiny-imagenet-dev42")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    create_development_split(args.source, args.output, per_class=args.per_class, seed=args.seed)


if __name__ == "__main__":
    main()
