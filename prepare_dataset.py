"""
prepare_dataset.py
------------------
Point the training script at the full PlantVillage tree without copying
gigabytes of images into the repo.

Usage (from project root):

    python prepare_dataset.py --source "D:/PlantVillage-Dataset/raw/color"

This creates `dataset/` with one junction/symlink per class folder. Training
still reads images through Keras' directory flow; only the layout is set up here.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _link_class(source_class: Path, dest_class: Path, mode: str) -> None:
    if dest_class.exists():
        if dest_class.is_symlink() or (dest_class.is_dir() and any(dest_class.iterdir())):
            print(f"  skip (exists): {dest_class.name}")
            return
        dest_class.unlink()

    dest_class.parent.mkdir(parents=True, exist_ok=True)

    if mode == "copy":
        shutil.copytree(source_class, dest_class)
        print(f"  copied: {dest_class.name}")
        return

    if sys.platform == "win32" and mode == "junction":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dest_class), str(source_class)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to create junction for {source_class.name}: {result.stderr.strip()}"
            )
        print(f"  junction: {dest_class.name}")
        return

    os.symlink(source_class, dest_class, target_is_directory=True)
    print(f"  symlink: {dest_class.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dataset/ from PlantVillage raw/color (large dataset)."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to PlantVillage .../raw/color (one sub-folder per class).",
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="dataset",
        help="Output folder used by train_model.py (default: dataset).",
    )
    parser.add_argument(
        "--mode",
        choices=["junction", "symlink", "copy"],
        default="junction" if sys.platform == "win32" else "symlink",
        help="How to attach class folders (junction recommended on Windows).",
    )
    parser.add_argument(
        "--max_classes",
        type=int,
        default=0,
        help="If > 0, only link the first N class folders (sorted by name).",
    )
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    dest = Path(args.dest).expanduser().resolve()

    if not source.is_dir():
        raise SystemExit(f"Source folder not found: {source}")

    class_dirs = sorted(p for p in source.iterdir() if p.is_dir())
    if not class_dirs:
        raise SystemExit(f"No class sub-folders under {source}")

    if args.max_classes > 0:
        class_dirs = class_dirs[: args.max_classes]

    print(f"Linking {len(class_dirs)} classes from\n  {source}\nto\n  {dest}\n")
    dest.mkdir(parents=True, exist_ok=True)

    for class_dir in class_dirs:
        _link_class(class_dir, dest / class_dir.name, args.mode)

    total_images = sum(
        1
        for class_dir in class_dirs
        for _ in (dest / class_dir.name).rglob("*")
        if _.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    print(f"\nDone. {len(class_dirs)} classes, ~{total_images} image files visible under {dest}.")
    print("Train with: python train_model.py --data_dir dataset --architecture mobilenet --epochs 20")


if __name__ == "__main__":
    main()
