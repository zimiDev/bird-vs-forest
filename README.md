# 🐦 Bird vs Forest 🌲

An end-to-end image classification project with transfer learning.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zimi-ML-projects/ML/blob/main/notebooks/train.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![fastai](https://img.shields.io/badge/fastai-2.8-orange)
![Gradio](https://img.shields.io/badge/demo-Gradio-ff7c00)

[Overview](#-overview) • [Pipeline](#-pipeline) • [Dataset](#-dataset) • [Model](#-model) • [Evaluation](#-evaluation) • [Demo](#-demo) • [Quick start](#-quick-start) • [Roadmap](#-roadmap)

## 📌 Overview

The goal is to build a classifier that tells bird photos from forest photos, and to serve it through a web interface where anyone can upload an image and test it.

| Item | Choice |
|---|---|
| Task | Binary image classification |
| Data source | Public datasets on Hugging Face (CUB-200-2011, Intel Image Classification) |
| Architecture | ResNet-18, pretrained on ImageNet |
| Framework | fastai (PyTorch) |
| Demo | Gradio |
| Compute | Google Colab GPU |

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📚 Datasets] --> B[⬇️ Sample] --> C[🧹 Clean and deduplicate] --> D[✂️ Split 70/15/15]
    D --> E[🎨 Augment train only] --> F[🧠 Train] --> G[📊 Evaluate] --> H[🚀 Gradio demo]
```

| Step | Script |
|---|---|
| Sample from datasets | `src/download.py` |
| Clean, deduplicate, split | `src/clean_split.py clean` / `split` |
| Augment and train | `src/train.py` |
| Evaluate | `src/evaluate.py` |
| Demo | `app.py` |

## 🗂 Dataset

### Collection

200 images per class, sampled at random (seed 42) from two public datasets.

| Class | Source | Why |
|---|---|---|
| bird | [Caltech-UCSD Birds-200-2011](https://huggingface.co/datasets/bentrevett/caltech-ucsd-birds-200-2011), train split | 200 species, many poses and backgrounds |
| forest | [Intel Image Classification](https://huggingface.co/datasets/sfarrukhm/intel-image-classification), `forest` class | Natural forest scenes |

The Intel images are all 150×150, so every image is centre-cropped to a square and saved at 150×150. Otherwise the model could learn image size or shape as a shortcut instead of the content.

### Cleaning rules

1. Remove files that cannot be opened.
2. Remove exact and near duplicates (perceptual hashing) **before** splitting, to prevent data leakage.
3. Remove drawings, logos, text-heavy and mislabelled images *(manual review)*.
4. Remove ambiguous images, such as a bird clearly visible inside a forest scene *(manual review)*.

### Split

Stratified by class, with a fixed seed of 42.

| Set | Share | Approx. per class\* | Purpose |
|---|---|---|---|
| Train | 70% | 140 | Fit the weights |
| Validation | 15% | 30 | Tune settings |
| Test | 15% | 30 | Final, one-time evaluation |

\*Assumes 200 images remain per class. Actual counts will be lower after cleaning.

### Augmentation

Applied to the training set only.

| Transform | Setting |
|---|---|
| Random resized crop | 224 px, minimum scale 0.6 |
| Horizontal flip | 50% probability |
| Rotation | up to ±15° |
| Zoom | up to 1.2× |
| Brightness and contrast | up to 0.3 |

## 🧠 Model

Transfer learning in two stages:

1. **Warm-up:** freeze the pretrained body and train the new head for 1 epoch.
2. **Fine-tuning:** unfreeze all layers and train for 4 epochs with discriminative learning rates.

In fastai this is `learn.fine_tune(4, freeze_epochs=1)`.

## 📊 Evaluation

| Metric | Why it matters |
|---|---|
| Accuracy | Overall correctness (target: 95% or higher) |
| Precision and recall | Behaviour for each class |
| F1 score | Balance of precision and recall |
| Confusion matrix | Shows which class is mistaken for which |
| Top losses | Reveals bad labels and hard examples |

> [!IMPORTANT]
> The test set is never used for training or tuning. With about 60 test images, one mistake changes accuracy by about 1.7 points, so report the counts alongside the percentage.

### Results

First run: 2026-12-15, CPU only, about 1.5 minutes of training.

| Stage | Epoch | Valid accuracy | Valid F1 |
|---|---|---|---|
| Frozen body | 1 | 59/60 (98.3%) | 0.983 |
| Fine-tuning | 4 | 60/60 (100%) | 1.000 |

| Set | Correct / total | Accuracy |
|---|---|---|
| Test | 60 / 60 | 100% |

![Confusion matrix](assets/confusion_matrix.png)

The task is easy for an ImageNet-pretrained model: CUB birds are close-ups and the Intel forest photos contain no birds. A perfect score on 60 images does not mean the error rate is zero; it only means it is probably below about 5%.

## 🚀 Demo

The Gradio app:

- accepts an uploaded image,
- shows the probability of each class,
- shows an **"Uncertain"** message when the top probability is below 80%.

> [!NOTE]
> A two-class model can still be confidently wrong about unrelated images (for example, a car). The threshold reduces this problem but does not solve it.
>
> Measured on Intel images from other classes: buildings → forest (100%), sea → forest (98.5%), street → forest (100%). All of them pass the 80% threshold, so here it does not help at all. A real fix is a third `other` class trained on such images.

```mermaid
flowchart LR
    A[📤 Upload image] --> B[📦 Loaded model.pkl] --> C{Top probability 80% or more?}
    C -- Yes --> D[✅ Show class]
    C -- No --> E[❓ Show Uncertain]
```

The trained model is saved once with `learn.export('models/model.pkl')` and then reused by the app without retraining.

## ⚡ Quick start

**Colab (recommended):** click the badge above, switch the runtime to GPU and run all cells.

**Locally:**

```bash
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt

python src/download.py             # data/raw
python src/clean_split.py clean    # data/clean, then review it by eye
python src/clean_split.py split    # data/split/{train,valid,test}
python src/train.py --preview      # assets/batch.png
python src/train.py                # models/model.pkl
python src/evaluate.py             # metrics, assets/*.png
python app.py                      # Gradio demo
```

Run every command from the repository root.

## 📁 Repository structure

```text
.
├── README.md
├── PLAN.md
├── requirements.txt
├── .gitignore            # excludes data/ and model files
├── notebooks/
│   └── train.ipynb       # Colab, top to bottom
├── src/
│   ├── download.py
│   ├── clean_split.py
│   ├── train.py
│   └── evaluate.py
├── app.py                # Gradio interface
├── models/
│   └── model.pkl         # created by train.py, not committed
└── assets/               # plots and screenshots
```

> [!WARNING]
> Do not commit the images: each dataset keeps its own licence (CUB-200-2011 is for non-commercial research use). Load `.pkl` files only from sources you trust: unpickling can run arbitrary code.

## 🗺 Roadmap

- [x] Phase 1: Set up the repository and environment
- [x] Phase 2: Download, clean and split the data
- [x] Phase 3: Add augmentation and preview the samples
- [x] Phase 4: Train a baseline, then fine-tune
- [x] Phase 5: Evaluate on the test set and analyse errors
- [x] Phase 6: Build the Gradio demo
- [ ] Phase 7: Write the README with results and screenshots

See [PLAN.md](PLAN.md) for details.

## ✅ Definition of done

- The notebook runs from top to bottom in a fresh Colab session.
- Results are reported from the untouched test set.
- An uploaded image returns a prediction in the demo.
- Setup and run instructions are in the README.
