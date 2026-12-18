# Model assets

## Deep learning checkpoint

The default classifier path is `FINAL_MODEL.pth` beside `main.py`. This file is not present in the current checkout. Export it by running the checkpoint cell in [FINAL_MODEL.ipynb](../FINAL_MODEL.ipynb), or supply your existing compatible checkpoint. No public classifier download has been added.

The checkpoint must be a dictionary containing `state_dict` and the architecture/preprocessing metadata exported by the notebook, rather than just a bare state dictionary. The API reconstructs the network and loads parameters strictly. Use a checkpoint you created or trust: the current loader uses PyTorch pickle deserialization.

Notebook source now exports `FINAL_MODEL.pth`. Preserved outputs from the original run show the earlier filename `RESNET18_HELMET_DETECT.pth`; renaming the file does not change its tensors. Saved results and output figures have been preserved, not regenerated.

To override the path in PowerShell, set this before launching Uvicorn:

```powershell
$env:CNN_WEIGHTS = "D:\models\FINAL_MODEL.pth"
```

## Pretrained detector and pose model

- `yolo26s.pt`: person/motorcycle detector selected by `best_detection_config.json`.
- `yolov8n-pose.pt`: pose estimator used to refine head-crop placement.

Existing pretrained files are retained. If missing, Ultralytics may attempt to download the named model on first use; this requires network access and support for the model in the installed Ultralytics version. `YOLO_WEIGHTS` can point to a local detector. Respect the providers' licenses for these weights.

## Optional traditional comparison

The SVM code expects both of these separately supplied files:

```text
models/svm/helmet_hog_hsv_svm_final.joblib
models/svm/helmet_hog_hsv_svm_config.json
```

The current checkout does not include these assets. Without them, traditional classification reports unavailable. CNN and detection-only modes are separate from this optional comparison.

## Before sharing a demo

Start the API on `127.0.0.1`, inspect `/health`, and upload an image in the intended mode. `cnn_weights_present` checks the path; a successful inference verifies actual checkpoint loading. The saved notebook results do not replace this runtime check.

Large generated checkpoints and datasets are ignored by Git. For a future release, publish a versioned asset with a SHA-256 checksum and add its verified download link here. Keep source history lightweight; do not commit local datasets or credentials.
