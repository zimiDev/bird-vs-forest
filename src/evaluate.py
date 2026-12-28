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
from evaluation_metrics import wilson_interval, high_confidence_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/model.pkl"))
    parser.add_argument("--test", type=Path, default=Path("data/split/test"))
    parser.add_argument("--ood", type=Path, help="independently collected images outside both classes")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must lie in [0, 1]")
    if not args.test.is_dir():
        parser.error("--test must be an existing directory")
    if args.ood is not None and not args.ood.is_dir():
        parser.error("--ood must be an existing directory")

    learn = load_learner(args.model)
    files = get_image_files(args.test)
    if not files:
        parser.error("--test contains no images")
    if args.ood is not None:
        ood_files = get_image_files(args.ood)
        if not ood_files:
            parser.error("--ood contains no images")
        if {p.resolve() for p in files} & {p.resolve() for p in ood_files}:
            parser.error("--ood and --test must not share image paths")
    # with_labels=True reuses parent_label, so labels come from the folder names.
    test_dl = learn.dls.test_dl(files, with_labels=True)
    probs, targets = learn.get_preds(dl=test_dl)
    preds = probs.argmax(dim=1)

    vocab = list(learn.dls.vocab)
    y_true, y_pred = targets.numpy(), preds.numpy()
    correct, total = int((y_true == y_pred).sum()), len(y_true)

    print(f"Test accuracy: {correct}/{total} = {correct / total:.1%}")
    print(f"(one mistake = {1 / total:.1%} of accuracy)\n")
    lo, hi = wilson_interval(correct, total)
    print(f"95% Wilson interval for accuracy: {lo:.1%}–{hi:.1%}")
    labels = list(range(len(vocab)))
    print(classification_report(y_true, y_pred, labels=labels, target_names=vocab, digits=3, zero_division=0))

    if args.ood is not None:
        ood_dl = learn.dls.test_dl(ood_files, with_labels=False)
        ood_probs, _ = learn.get_preds(dl=ood_dl)
        in_domain = [i for i, label in enumerate(vocab) if label in ("bird", "forest")]
        high, count, rate = high_confidence_rate(ood_probs[:, in_domain].max(dim=1).values.tolist(), args.threshold)
        print(f"OOD high-confidence in-domain rate at {args.threshold:.0%}: {high}/{count} ({rate:.1%})")
        print("Lower is better; this is not a calibrated OOD detector. Use a separate challenge set.")

    Path("assets").mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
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
