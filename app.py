"""Gradio demo for the Bird vs Forest classifier.

Run from the repository root:  python app.py
"""

import argparse

import gradio as gr
from fastai.vision.all import PILImage, load_learner

THRESHOLD = 0.8

learn = load_learner("models/model.pkl")


def predict(path):
    if path is None:
        return "Please upload an image", {}
    _, _, probs = learn.predict(PILImage.create(path))
    scores = {name: float(p) for name, p in zip(learn.dls.vocab, probs)}
    best = max(scores, key=scores.get)
    verdict = best if scores[best] >= THRESHOLD else "Uncertain"
    return verdict, scores


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath"),
    outputs=[gr.Textbox(label="Result"), gr.Label(label="Probabilities")],
    title="Bird vs Forest",
    description=(
        "Upload a photo of a bird or a forest. Predictions below "
        f"{THRESHOLD:.0%} confidence are shown as Uncertain. "
        "Unrelated images can still receive high confidence; this is a binary classifier, not an unknown-image detector."
    ),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="opt in to a public Gradio share link")
    args = parser.parse_args()
    demo.launch(share=args.share)
