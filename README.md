# BTA Handwritten Medicine OCR

Technical assessment submission for recognizing handwritten medicine names from prescription crops.

## Contents

- `submission/predict.py` — required prediction interface
- `submission/train.py` — builds the deterministic baseline index
- `submission/evaluate.py` — validation metrics
- `submission/rl_env.py` — safety-aware RL environment and reward
- `submission/COLAB_GUIDE.md` — GPU training instructions
- `submission/README.md` — full methodology and results

## Run

```bash
pip install -r submission/requirements.txt
python submission/predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

The private assessment dataset is intentionally not included in this repository.
