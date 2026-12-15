# Plan

Working checklist for Bird vs Forest. The README describes the project; this file tracks the work.

## Phase 1: Repository and environment ✅

- [x] Repository structure, `.gitignore`, `requirements.txt`
- [x] Scripts: `download.py`, `clean_split.py`, `train.py`, `evaluate.py`, `app.py`
- [x] Colab notebook `notebooks/train.ipynb`

## Phase 2: Data ✅

- [x] `python src/download.py` and check that each class has 200 files
- [x] `python src/clean_split.py clean` and note how many broken and duplicate files were removed
- [ ] *(not done yet)* Review `data/clean/` by eye: delete mislabelled and ambiguous images (a forest photo with a clear bird, a bird photo that is mostly trees)
- [x] `python src/clean_split.py split` and record the final counts per set and class below

| Set | bird | forest |
|---|---|---|
| Train | 140 | 140 |
| Valid | 30 | 30 |
| Test | 30 | 30 |

400 downloaded, 0 broken, 0 duplicates.

## Phase 3: Augmentation ✅

- [x] `python src/train.py --preview` and check `assets/batch.png`: are the crops still recognisable?

## Phase 4: Training ✅

- [x] `python src/train.py` and record the validation accuracy and F1 after each epoch
- [ ] If validation accuracy is below 95%: look at the data first (labels, ambiguous images), then the settings (epochs, learning rate). Use only the validation set for this.

## Phase 5: Evaluation (once) ✅

- [x] `python src/evaluate.py`
- [x] Copy the counts, accuracy and per-class report into the README
- [ ] Look at `assets/top_losses.png`: wrong labels or genuinely hard images?

## Phase 6: Demo ✅

- [x] `python app.py`; test a bird, a forest, a bird in a forest and something unrelated (a car)
- [ ] Take screenshots for `assets/`

## Phase 7: README

- [ ] Results table, plots and demo screenshots
- [ ] Fresh Colab session: Run all works from top to bottom

## Findings

- Valid 60/60, test 60/60 after fine-tuning. The two sources are very different, so the task is easy.
- The demo labels unrelated scenes (buildings, sea, street) as forest with 98–100% confidence; the 80% threshold does not catch them.

## Next

- [ ] Add an `other` class (Intel buildings/sea/street/glacier/mountain) so unrelated images are recognised
- [ ] Add harder cases: birds in forest scenes, forest photos from another source
