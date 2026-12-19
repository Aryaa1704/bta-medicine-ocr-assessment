# Colab GPU fine-tuning

1. Open a new Google Colab notebook and select a free T4 GPU.
2. Upload the `Dataset` folder privately to `/content/` (or mount a private Drive folder).
3. Run:

```bash
!pip install -q transformers datasets accelerate sentencepiece scikit-learn
!python colab_train.py --root /content/Dataset --out /content/trocr-medicine
```

The model is `microsoft/trocr-base-handwritten`, an open-weight handwritten OCR checkpoint. The script creates a deterministic 85/15 stratified validation split, trains for eight epochs with early model selection by validation loss, and saves the processor plus weights. Download `/content/trocr-medicine` and place it under `weights/trocr-medicine/` in the final archive. Do not upload the private dataset to a public notebook or repository.

Before submission, run the exact inference command from a fresh environment and verify the CSV has exactly `filename,prediction` columns and one row per image.
