"""Evaluate the exported model once on the untouched test set.

Usage:
    python src/evaluate.py

Prints accuracy (with counts), per-class precision/recall/F1, and saves
assets/confusion_matrix.png and assets/top_losses.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import ClassificationInterpretation, get_image_files, load_learner
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/model.pkl"))
    parser.add_argument("--test", type=Path, default=Path("data/split/test"))
    args = parser.parse_args()

    learn = load_learner(args.model)
    files = get_image_files(args.test)
    # with_labels=True reuses parent_label, so labels come from the folder names.
    test_dl = learn.dls.test_dl(files, with_labels=True)
    probs, targets = learn.get_preds(dl=test_dl)
    preds = probs.argmax(dim=1)

    vocab = list(learn.dls.vocab)
    y_true, y_pred = targets.numpy(), preds.numpy()
    correct, total = int((y_true == y_pred).sum()), len(y_true)

    print(f"Test accuracy: {correct}/{total} = {correct / total:.1%}")
    print(f"(one mistake = {1 / total:.1%} of accuracy)\n")
    print(classification_report(y_true, y_pred, target_names=vocab, digits=3))

    Path("assets").mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=vocab).plot(cmap="Blues", colorbar=False)
    plt.title(f"Test set ({total} images)")
    plt.savefig("assets/confusion_matrix.png", bbox_inches="tight")
    print("saved assets/confusion_matrix.png")

    interp = ClassificationInterpretation.from_learner(learn, dl=test_dl)
    interp.plot_top_losses(9, nrows=3)
    plt.savefig("assets/top_losses.png", bbox_inches="tight")
    print("saved assets/top_losses.png")


if __name__ == "__main__":
    main()
