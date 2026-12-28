"""Fine-tune a pretrained ResNet-18 on data/split/{train,valid}.

Usage:
    python src/train.py --preview   # save a sample of augmented images, no training
    python src/train.py             # train and export models/model.pkl

The test set is not loaded here at all: it is only used by evaluate.py.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import (
    CategoryBlock, DataBlock, F1Score, GrandparentSplitter, ImageBlock,
    RandomResizedCrop, accuracy, aug_transforms, get_image_files,
    parent_label, resnet18, set_seed, vision_learner,
)

SEED = 42


def get_train_valid_files(path: Path):
    """Only train/ and valid/ images, so test/ can never leak in."""
    return get_image_files(path, folders=["train", "valid"])


def make_dls(data: Path, batch_size: int):
    block = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=get_train_valid_files,
        splitter=GrandparentSplitter(train_name="train", valid_name="valid"),
        get_y=parent_label,
        # RandomResizedCrop is random on train; on valid it is a centre crop.
        item_tfms=RandomResizedCrop(224, min_scale=0.6),
        # aug_transforms are applied to the training set only.
        batch_tfms=aug_transforms(
            do_flip=True, flip_vert=False,  # horizontal flip, p=0.5
            max_rotate=15.0,
            max_zoom=1.2,
            max_lighting=0.3,               # brightness and contrast
        ),
    )
    return block.dataloaders(data, bs=batch_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/split"))
    parser.add_argument("--out", type=Path, default=Path("models/model.pkl"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--preview", action="store_true",
                        help="save assets/batch.png and stop")
    args = parser.parse_args()

    set_seed(SEED, reproducible=True)
    dls = make_dls(args.data, args.bs)
    print(f"classes: {dls.vocab}  train: {len(dls.train_ds)}  valid: {len(dls.valid_ds)}")

    Path("assets").mkdir(exist_ok=True)
    dls.train.show_batch(max_n=12, nrows=3, unique=False)
    plt.savefig("assets/batch.png", bbox_inches="tight")
    print("saved assets/batch.png")
    if args.preview:
        return

    learn = vision_learner(dls, resnet18, metrics=[accuracy, F1Score(average="macro")])
    # Stage 1: frozen body, train the new head.
    # Stage 2: unfreeze everything, discriminative learning rates.
    learn.fine_tune(args.epochs, freeze_epochs=args.freeze_epochs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    learn.export(args.out.absolute())
    print(f"exported {args.out}")


if __name__ == "__main__":
    main()
