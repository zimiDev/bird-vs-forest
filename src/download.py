"""Take a random sample of bird and forest images from public datasets.

Usage:
    python src/download.py                  # 200 images per class
    python src/download.py --per-class 300

Sources (Hugging Face):
    bird   - Caltech-UCSD Birds-200-2011 (200 species):  bentrevett/caltech-ucsd-birds-200-2011
    forest - Intel Image Classification, "forest" class:  sfarrukhm/intel-image-classification

Images go to data/raw/<class>/. The forest images are all 150x150, so
every image is centre-cropped to a square and resized to the same size:
otherwise the model could learn "large photo = bird" instead of the content.
"""

import argparse
import shutil
from pathlib import Path

from datasets import load_dataset
from PIL import ImageOps

SEED = 42
OTHER_LABELS = ("buildings", "glacier", "mountain", "sea", "street")

SOURCES = {
    # class: (dataset id, revision, split, label name in the dataset or None for all)
    "bird": ("bentrevett/caltech-ucsd-birds-200-2011", "main", "train", None),
    # The Intel repo stores 14k separate image files; its auto-converted
    # parquet branch is one file and downloads much faster.
    "forest": ("sfarrukhm/intel-image-classification", "refs/convert/parquet", "train", "forest"),
}


def sample(dataset_id: str, revision: str, split: str, label_name: str | None, n: int):
    ds = load_dataset(dataset_id, split=split, revision=revision)
    if label_name is not None:
        label_id = ds.features["label"].str2int(label_name)
        ds = ds.filter(lambda labels: [l == label_id for l in labels],
                       input_columns="label", batched=True)
    # Shuffling over the whole split gives a mix of all 200 bird species.
    ds = ds.shuffle(seed=SEED)
    return ds.select(range(min(n, len(ds))))


def sample_other(n: int):
    """Balanced scene negatives, excluding the forest label."""
    dataset_id, revision, split, _ = SOURCES["forest"]
    ds = load_dataset(dataset_id, split=split, revision=revision)
    quotas = [n // len(OTHER_LABELS) + (i < n % len(OTHER_LABELS))
              for i in range(len(OTHER_LABELS))]
    for label, quota in zip(OTHER_LABELS, quotas):
        label_id = ds.features["label"].str2int(label)
        subset = ds.filter(lambda labels: [l == label_id for l in labels],
                           input_columns="label", batched=True).shuffle(seed=SEED)
        if len(subset) < quota:
            raise ValueError(f"Insufficient examples for {label}")
        yield from subset.select(range(quota))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--size", type=int, default=150,
                        help="side of the saved square images (Intel forest images are 150)")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--include-other", action="store_true", help="include balanced non-forest scene negatives; use a separate --out path")
    args = parser.parse_args()
    if args.per_class < 20 or args.size < 64:
        parser.error("--per-class must be >=20 and --size >=64")
    if args.include_other and args.out == Path("data/raw"):
        parser.error("use a separate --out directory for the three-class experiment")
    if not args.include_other and (args.out / "other").exists():
        parser.error("output contains an other class; choose a clean binary output directory")

    for label, (dataset_id, revision, split, label_name) in SOURCES.items():
        dest = args.out / label
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)

        subset = sample(dataset_id, revision, split, label_name, args.per_class)
        for i, row in enumerate(subset):
            img = ImageOps.fit(row["image"].convert("RGB"), (args.size, args.size))
            img.save(dest / f"{label}_{i:04d}.jpg", quality=95)
        print(f"{label}: {len(subset)} images from {dataset_id} -> {dest}")

    if args.include_other:
        dest = args.out / "other"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for i, row in enumerate(sample_other(args.per_class)):
            img = ImageOps.fit(row["image"].convert("RGB"), (args.size, args.size))
            img.save(dest / f"other_{i:04d}.jpg", quality=95)
        print(f"other: {args.per_class} balanced scene negatives -> {dest}")


if __name__ == "__main__":
    main()
