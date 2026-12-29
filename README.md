# 🐦 Bird vs Forest 🌲

An end-to-end image classification project with transfer learning.

> **Result:** 60 / 60 correct on the held-out test set (100%), after about 1.5 minutes of training on a CPU.
> **Statistical context:** 60/60 corresponds to a 95% Wilson interval of approximately 94.0%–100% under independent binomial sampling; it does not establish performance on other datasets.
>
> **Known limitation:** the model has never seen anything but birds and forests, so it calls other scenes "forest" with high confidence. See [Limitations](#-limitations).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zimiDev/bird-vs-forest/blob/main/notebooks/train.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![fastai](https://img.shields.io/badge/fastai-2.8-orange)
![Gradio](https://img.shields.io/badge/demo-Gradio-ff7c00)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Overview](#-overview) • [Pipeline](#-pipeline) • [Dataset](#-dataset) • [Model](#-model) • [Evaluation](#-evaluation) • [Demo](#-demo) • [Limitations](#-limitations) • [Quick start](#-quick-start) • [Roadmap](#-roadmap)

## 📌 Overview

The goal is to build a classifier that tells bird photos from forest photos, and to serve it through a web interface where anyone can upload an image and test it.

| Item | Choice |
|---|---|
| Task | Binary image classification |
| Data source | Public datasets on Hugging Face (CUB-200-2011, Intel Image Classification) |
| Architecture | ResNet-18, pretrained on ImageNet |
| Framework | fastai (PyTorch) |
| Demo | Gradio |
| Compute | Google Colab GPU, or a CPU (the first run used a CPU) |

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

| Set | Share | bird | forest | Purpose |
|---|---|---|---|---|
| Train | 70% | 140 | 140 | Fit the weights |
| Validation | 15% | 30 | 30 | Tune settings |
| Test | 15% | 30 | 30 | Final, one-time evaluation |

In the first run, cleaning found no broken files and no duplicates, so all 400 images were kept.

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

The model is not trained from scratch. ResNet-18 comes with weights already trained on ImageNet (1.2 million photos), so it already recognises edges, textures and shapes. Its last layer, which predicts 1000 ImageNet classes, is replaced by a new layer with two outputs, `bird` and `forest`, and the network is then trained further on our 280 training images.

This is done in two stages:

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

```mermaid
flowchart LR
    A[📤 Upload image] --> B[📦 Loaded model.pkl] --> C{Top probability 80% or more?}
    C -- Yes --> D[✅ Show class]
    C -- No --> E[❓ Show Uncertain]
```

The trained model is saved once with `learn.export('models/model.pkl')` and then reused by the app without retraining.

`python app.py` starts the demo at http://localhost:7860. Public sharing is opt-in (`--share`).

## ⚠️ Limitations

- **Unrelated images.** A two-class model must answer `bird` or `forest`, whatever the input. Tested on Intel images from other classes, it gave buildings → forest (100%), sea → forest (98.5%) and street → forest (100%). All of them pass the 80% threshold, so the threshold does not help here. A real fix is a third `other` class trained on such images.
- **An easy test.** CUB birds are close-up photos and the Intel forest photos contain no birds, so the two classes are very different. A bird far away in a forest is the hard case, and the current data barely covers it.
- **Small test set.** 60 test images: a perfect score means the error rate is probably below about 5%, not that it is zero.
- **Not reviewed by eye yet.** The manual review step (mislabelled and ambiguous images) has not been done.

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

## Experimental three-class benchmark (bird / forest / other)

The original binary result remains unchanged. The optional experiment introduces a balanced negative class from five Intel scene categories; it does not solve arbitrary out-of-distribution detection. The research run on 2026-12-28 completed successfully; results are below.

```bash
python src/download.py --include-other --per-class 300 --out data/v2/raw
python src/clean_split.py clean --raw data/v2/raw --clean data/v2/clean
# Manually review for ambiguous or mislabelled images before splitting.
python src/clean_split.py split --clean data/v2/clean --split data/v2/split
python src/train.py --data data/v2/split --out models/experiment.pkl --epochs 1
python src/evaluate.py --model models/experiment.pkl --test data/v2/split/test
```

The research benchmark workflow uses a bounded CPU run without uploading dataset images or model weights. Its automatic run does not substitute for manual label review or independent external validation. Dataset licence conditions still apply.

### Measured research run — 2026-12-28

[GitHub Actions training and evaluation logs](https://github.com/zimiDev/bird-vs-forest/actions/runs/52236442326). CPU, seed 42, 300 samples per class, 1 fine-tuning epoch after the frozen-head stage. Cleaning reported 0 broken files and 0 near duplicates; 630 train, 135 validation, 135 held-out test (45 per class).

| Class | Precision | Recall | F1 | Held-out support |
|---|---:|---:|---:|---:|
| bird | 1.000 | 1.000 | 1.000 | 45 |
| forest | 1.000 | 1.000 | 1.000 | 45 |
| other | 1.000 | 1.000 | 1.000 | 45 |
| **Macro average** | **1.000** | **1.000** | **1.000** | **135** |

Accuracy: **135/135 (100%)**, with a 95% Wilson interval of **97.2%–100%** under independent binomial sampling. This is one within-source split, not an independent deployment test or proof of generalization. Dataset-source cues, selection bias, manual label review and genuinely novel challenge classes remain important limitations. No research dataset images or trained weights were uploaded.

## Independent challenge evaluation

Run `python src/evaluate.py --test data/split/test --ood data/challenge --threshold 0.8` after training. Supply a separate, licensed challenge folder containing unrelated images (e.g. streets, rooms, animals other than birds), not images from the train/validation/test splits. The script reports the Wilson interval for held-out accuracy and the fraction of unrelated images that still receive an in-domain prediction at or above the threshold. The latter is a failure-rate measurement, not proof of calibrated uncertainty. No challenge-set result is claimed until it is run.

The Gradio demo now runs locally by default. Use `python app.py --share` only if you intentionally want a public share link. Do not upload sensitive images to a public demo.

## 🧪 Automated preprocessing and evaluation checks

[![Dataset preprocessing tests](https://github.com/zimiDev/bird-vs-forest/actions/workflows/tests.yml/badge.svg)](https://github.com/zimiDev/bird-vs-forest/actions/workflows/tests.yml)

Run the same lightweight checks as CI without downloading images, training a model or loading weights:

```bash
python -m pip install pytest pillow "imagehash>=4.3" scikit-learn
python -m pytest -q
```

The lightweight checks cover preprocessing and evaluation-metric calculations; they do not independently reproduce the reported model accuracy.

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
│   └── model.pkl         # created by train.py, not committed (~47 MB)
└── assets/
    └── confusion_matrix.png
```

> [!WARNING]
> Do not commit the images, or plots made of them such as `batch.png` and `top_losses.png`: each dataset keeps its own licence (CUB-200-2011 is for non-commercial research use). Load `.pkl` files only from sources you trust: unpickling can run arbitrary code.

## 🗺 Roadmap

- [x] Phase 1: Set up the repository and environment
- [x] Phase 2: Download, clean and split the data
- [x] Phase 3: Add augmentation and preview the samples
- [x] Phase 4: Train a baseline, then fine-tune
- [x] Phase 5: Evaluate on the test set and analyse errors
- [x] Phase 6: Build the Gradio demo
- [ ] Phase 7: Write the README with results and screenshots *(results done, screenshots to do)*

Next:

- [x] Add an optional `other` class and run the automated three-class research benchmark
- [ ] Add harder cases: birds in forest scenes, forest photos from another source
- [ ] Check that the notebook runs top to bottom in a fresh Colab session

See [PLAN.md](PLAN.md) for details.

## 📚 Credits

- Wah, C., Branson, S., Welinder, P., Perona, P. and Belongie, S. *The Caltech-UCSD Birds-200-2011 Dataset.* California Institute of Technology, 2011.
- Intel Image Classification dataset, originally published on Kaggle for an Intel image classification challenge.
- [fastai](https://github.com/fastai/fastai), [PyTorch](https://pytorch.org), [Gradio](https://gradio.app), [🤗 Datasets](https://github.com/huggingface/datasets).

## ✅ Definition of done

- The notebook runs from top to bottom in a fresh Colab session.
- Results are reported from the untouched test set.
- An uploaded image returns a prediction in the demo.
- Setup and run instructions are in the README.

## 📄 License

The code is released under the [MIT License](LICENSE). It does not cover the datasets or the images in them, which keep their own licences (see [Credits](#-credits)).

## Independent evaluation protocol

Use the [external evaluation protocol](docs/external-evaluation.md) and the exact-hash provenance preflight before evaluating a separately collected, licensed dataset. The preflight is regression-tested but an independent corpus has not been evaluated; no new accuracy claim is made.
