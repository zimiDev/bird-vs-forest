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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--size", type=int, default=150,
                        help="side of the saved square images (Intel forest images are 150)")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
