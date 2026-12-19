# Publishing the submission

The private prescription dataset must not be committed. The repository is configured for Git LFS so the trained `model.safetensors` can be published without putting the dataset online.

```bash
git lfs install
git lfs track "submission/weights/trocr-medicine/model.safetensors"
git add .gitattributes submission
git commit -m "Add trained TrOCR weights"
git remote add origin https://github.com/<account>/<repo>.git
git push -u origin main
```

If the model exceeds the account's GitHub LFS quota, attach the weights archive to a private GitHub Release and keep the code repository public. Do not upload `work/dataset` or any prescription images.
