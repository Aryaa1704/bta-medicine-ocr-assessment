# BTA Technical Assessment — Handwritten Medicine OCR

This repository is a submission for BTA's handwritten prescription task: recognize a cropped handwritten medicine name and produce a safe, reproducible prediction.

## Requirements addressed

The assessment requested: (1) a clean prediction script with exactly `python predict.py --images <DIR> --lexicon <FILE> --out preds.csv`; (2) comparison and evaluation of open-weight OCR on a held-out split; (3) an RL environment and reward that do not encourage a wrong real medicine; and (4) a practical evaluation and failure-analysis plan. The private prescription dataset is not committed here.

## Repository map

- `submission/predict.py` — required CLI; writes `filename,prediction`.
- `submission/train.py` — builds the CPU-safe baseline index.
- `submission/evaluate.py` — exact match, edit similarity, CER, and dangerous-valid-error metrics.
- `submission/rl_env.py` — safety-aware RL environment and reward prototype.
- `submission/colab_train.py` — open-weight TrOCR training script for Colab/T4.
- `submission/COLAB_GUIDE.md` — dataset and GPU reproduction guide.
- `submission/requirements.txt` — lightweight baseline dependencies.
- `submission/requirements-trocr.txt` — optional TrOCR dependencies.
- `submission/weights/index.npz` — included deterministic baseline artifact.
- `submission/README.md` — extended methodology notes.

## What was implemented

### Baseline

The baseline converts each image to grayscale, autocontrasts it, resizes it to 64×64, standardizes the pixels, and performs distance-weighted nearest-neighbour voting over labelled training images. It is deterministic, CPU-safe, and does not download anything during inference.

The predictor does not force an uncertain visual guess into a valid medicine name. A misspelling may be caught by a pharmacist; a wrong output that is another real medicine is safety-critical.

### Colab / TrOCR experiment

An open-weight `microsoft/trocr-base-handwritten` experiment was run on a T4 Colab runtime using 1,200 labelled examples, an 85/15 split, three epochs, batch size 4 with gradient accumulation. The reported validation loss improved from 0.6713 to 0.5639. The trained model was saved locally. The repository remains runnable with the included baseline because the approximately 1.3 GB model file and private data are not redistributed.

### Evaluation

The evaluation includes exact match, normalized edit similarity, character error rate, and dangerous-valid-error rate: a wrong output that is itself in the medicine lexicon. The deterministic baseline achieved **11.52% exact match** on the supplied labelled evaluation split. This is a baseline diagnostic, not a claim that it is the final best model.

### RL design

`rl_env.py` gives exact matches positive reward, near misses bounded edit-similarity reward, and a strong penalty when a wrong prediction is another valid medicine. Empty strings, repeated characters, malformed outputs, casing/whitespace variants, common medicine names, and one-edit-away lexicon names are explicit reward-audit cases to resist gaming. The final held-out test set is never used for training or reward calibration.

## Reproduce the baseline

```bash
pip install -r submission/requirements.txt
python submission/train.py --images /path/to/Dataset/Train_Set --labels /path/to/Dataset/Train_Label.csv --out submission/weights
python submission/predict.py --images /path/to/Dataset/Test_Set_500 --lexicon /path/to/Dataset/Train_Label.csv --out preds.csv
```

Output columns are exactly `filename,prediction`.

For optional TrOCR inference, install `submission/requirements-trocr.txt` and place the approved model directory at `submission/weights/trocr-medicine/`; `predict.py` detects it automatically, otherwise it uses the baseline.

## Privacy, limitations, and next steps

Prescription images and labels are private assessment material and are excluded from GitHub history. The five-hour scope limited model comparison and fine-tuning. Next steps are a controlled TrOCR/CRNN/OCR comparison, augmentation for blur and slant, confidence calibration and abstention, reward audits before GRPO/PPO, bootstrap confidence intervals, and per-medicine failure analysis. Approved large weights can be attached later through Git LFS or a private release asset.

This repository was prepared only for the BTA assessment.
