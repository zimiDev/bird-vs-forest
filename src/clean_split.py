"""Clean, deduplicate and split the downloaded images.

Usage:
    python src/clean_split.py clean     # data/raw   -> data/clean
    # now look through data/clean by eye and delete drawings, logos,
    # text-heavy images and ambiguous ones (a bird inside a forest scene)
    python src/clean_split.py split     # data/clean -> data/split/{train,valid,test}

Duplicates are removed *before* splitting, so the same picture can never
end up in both the training and the test set.
"""

import argparse
import shutil
from pathlib import Path

import imagehash
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def is_image_ok(path: Path) -> bool:
    """True if the file opens, decodes and is a reasonable size."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:  # verify() leaves the file unusable
            img.convert("RGB").load()
            return min(img.size) >= 64
    except Exception:
        return False


def clean(src: Path, dst: Path, max_distance: int) -> None:
    """Copy valid, unique images from src/<class> to dst/<class> as JPEG."""
    if dst.exists():
        shutil.rmtree(dst)

    kept_hashes: list[tuple[imagehash.ImageHash, Path]] = []
    stats = {"broken": 0, "duplicate": 0, "kept": 0}

    for class_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        out_dir = dst / class_dir.name
        out_dir.mkdir(parents=True)
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS or not is_image_ok(path):
                stats["broken"] += 1
                continue

            with Image.open(path) as img:
                rgb = img.convert("RGB")
            h = imagehash.phash(rgb)
            # Compared against every class: a picture found under both
            # "bird" and "forest" is a duplicate too.
            dup = next((p for kh, p in kept_hashes if h - kh <= max_distance), None)
            if dup is not None:
                stats["duplicate"] += 1
                continue

            out = out_dir / f"{class_dir.name}_{stats['kept']:04d}.jpg"
            rgb.save(out, quality=95)
            kept_hashes.append((h, out))
            stats["kept"] += 1

    print(f"broken: {stats['broken']}, duplicates: {stats['duplicate']}, kept: {stats['kept']}")
    for class_dir in sorted(dst.iterdir()):
        print(f"  {class_dir.name}: {len(list(class_dir.iterdir()))}")


def split(src: Path, dst: Path) -> None:
    """Stratified 70/15/15 split into dst/{train,valid,test}/<class>."""
    if dst.exists():
        shutil.rmtree(dst)

    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    labels = [p.parent.name for p in files]

    train, rest, _, rest_labels = train_test_split(
        files, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    valid, test = train_test_split(
        rest, test_size=0.50, stratify=rest_labels, random_state=SEED
    )

    for name, subset in (("train", train), ("valid", valid), ("test", test)):
        for path in subset:
            out = dst / name / path.parent.name / path.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
        counts = {c: sum(p.parent.name == c for p in subset) for c in sorted(set(labels))}
        print(f"{name:5s}: {len(subset):4d}  {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["clean", "split"])
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--clean", type=Path, default=Path("data/clean"))
    parser.add_argument("--split", type=Path, default=Path("data/split"))
    parser.add_argument("--max-distance", type=int, default=5,
                        help="pHash Hamming distance at or below which two images count as duplicates")
    args = parser.parse_args()

    if args.step == "clean":
        clean(args.raw, args.clean, args.max_distance)
    else:
        split(args.clean, args.split)


if __name__ == "__main__":
    main()
