# BTA handwritten medicine recognition

## Reproduction

```bash
pip install -r requirements.txt
python train.py --images ../work/dataset/Dataset/Train_Set --labels ../work/dataset/Dataset/Train_Label.csv --out weights
python predict.py --images ../work/dataset/Dataset/Test_Set_500 --lexicon ../work/dataset/Dataset/Train_Label.csv --out preds.csv
```

`predict.py` has the required interface and uses only local files. The baseline is a deterministic, CPU-safe nearest-neighbour image recognizer with contrast normalization and lexicon-aware decoding. It is intentionally self-contained so clean-environment inference does not download models.

## Evaluation

Hold out a fixed, stratified-by-name validation split. Report exact match, normalized edit similarity, CER, and the dangerous-error rate: wrong predictions that are another valid medicine in the lexicon. The latter is the primary safety diagnostic because a plausible wrong medicine is worse than an unrecognized string.

On the supplied labelled evaluation split, this deterministic baseline produced 11.52% exact match. The lexicon is used for evaluation and safety analysis, but predictions are not forcibly changed to the nearest medicine: that would create dangerous false-valid names.

## RL task and reward

`rl_env.py` exposes a minimal environment. A policy proposes a string for each image. Exact matches receive +1. Near misses receive a bounded edit-similarity reward. A wrong prediction that is itself a valid medicine receives a strong penalty; this discourages confidently converting handwriting uncertainty into another real drug. Reward audits should include adversarial actions: empty strings, repeated characters, common medicine names, case/whitespace variants, and strings one edit away from a different lexicon item. The reward must be computed against held-out labels and never used to train on the final test set.

## What I would do next

Fine-tune an open-weight CRNN-CTC or TrOCR model on the training images, compare it against this baseline and PaddleOCR/EasyOCR, then use GRPO/PPO with multiple sampled decodes and the audited reward. I would calibrate confidence and abstain when a prediction is a plausible competing medicine.
