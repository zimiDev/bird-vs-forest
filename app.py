"""Gradio demo for the Bird vs Forest classifier.

Run from the repository root:  python app.py
"""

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
        f"{THRESHOLD:.0%} confidence are shown as Uncertain."
    ),
)

if __name__ == "__main__":
    demo.launch(share=True)
