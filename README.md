# Helmet Vision

**Motorcycle helmet classification with pose-guided head crops and a frozen ResNet-18 backbone.**

[Training notebook](FINAL_MODEL.ipynb) · [Evaluation report](docs/EVALUATION.md) · [Model setup](docs/MODEL_SETUP.md)

Developed by **Đặng Thái Khang** ([ThKhang-06](https://github.com/ThKhang-06)). **My contribution: the deep learning method** — head-region preprocessing, multi-scale ResNet-18 classification, training, evaluation, and visual error analysis. The traditional HOG + HSV + SVM implementation is retained as a comparison method, separate from my stated contribution.

The notebook evaluates a **Helmet / NoHelmet** classifier on annotated rider crops. The FastAPI demo adds person/motorcycle detection and rider association for inference on full images.

## Results at a glance

Saved notebook results on **6,134 test head crops**, with test videos held apart from training and validation:

| Metric | Threshold 0.50 | Threshold 0.45 |
| --- | ---: | ---: |
| Accuracy | 85.65% | **86.08%** |
| Macro F1 | 68.48% | **71.59%** |
| Helmet recall | 98.41% | 97.18% |
| NoHelmet precision | 82.13% | 76.27% |
| NoHelmet recall | 31.19% | 38.66% |
| NoHelmet F1 | 45.21% | 51.31% |

These are **crop classification results**, not end-to-end detection scores. The notebook fixes the operating threshold at `P(NoHelmet) >= 0.45`. NoHelmet recall remains a key limitation: 714 of 1,164 NoHelmet samples are missed at this threshold. Results come from saved notebook outputs and have not been independently rerun for this repository update. See the [evaluation report](docs/EVALUATION.md) for the protocol and confusion matrix.

![Training and validation curves exported from the notebook](docs/assets/training-curves.png)

## My deep learning approach

1. **Pose-guided head localization:** YOLOv8n-pose estimates the horizontal head center using head keypoints, then shoulders, then a rider-box fallback.
2. **Scene-aware preprocessing:** brightness measurements from the surrounding rider region and upper frame guide gamma/CLAHE enhancement. Adaptive sharpening is applied to sufficiently large head crops, followed by resizing to 224 × 224 and ImageNet normalization.
3. **Frozen transfer learning:** the ImageNet-pretrained ResNet-18 backbone stays frozen. Trainable adapters extract layer4 features (192 channels) and layer3 features (64 channels).
4. **Feature fusion:** concatenate layer4 global average pooling (192D), layer4 Upper-Dome weighted pooling (192D), and layer3 global average pooling (64D). The resulting **448D** vector feeds an MLP: **448 → 192 → 64 → 2**.
5. **Training and analysis:** video-aware sampling, shared augmentation with RandomErasing, calibrated smooth focal loss, EMA, horizontal-flip test-time augmentation, and class-specific activation maps.

The notebook uses Grad-CAM; the web inference module provides HiResCAM visualizations. The runtime loader supports additional checkpoint variants, so the architecture above describes the submitted notebook specifically.

## Pipeline

```mermaid
flowchart LR
    A[Full image] --> B[YOLO person and motorcycle detection]
    B --> C[Geometric rider association]
    C --> D[Pose-guided square head crop]
    D --> E[Scene-aware preprocessing]
    E --> F[Frozen ResNet-18: layer3 and layer4]
    F --> G[GAP + Upper-Dome feature fusion]
    G --> H[MLP: Helmet / NoHelmet]
    H --> I[Prediction and activation maps]
```

## Dataset and experiment

The notebook reads an **AI City Track 5** dataset in YOLO image/label format from Kaggle. Rider labels are grouped into `0 = NoHelmet`, `1 = Helmet`; motorbike annotations are excluded from classifier crops.

| Split | Video IDs | Frames | Head crops |
| --- | --- | ---: | ---: |
| Train | 001–070 | 10,583 | 25,734 |
| Validation | 071–085 | 2,643 | 5,902 |
| Test | 086–100 | 2,485 | 6,134 |

Video-based splitting keeps frames from the same video within one split. Training uses seed 42, batch size 64, up to 80 epochs, and checkpoint selection on a validation objective combining macro F1, AP, and ROC-AUC. The saved run selects epoch 62 on a Tesla T4. The dataset is distributed separately; see [reproduction details](docs/EVALUATION.md#reproduce-the-notebook).

## Run the demo locally

Use Python 3.10 or newer. Commands below are for PowerShell:

```powershell
git clone https://github.com/ThKhang-06/HELMET_DETECTION.git
cd HELMET_DETECTION
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place your exported **`FINAL_MODEL.pth`** beside `main.py`. The trained classifier checkpoint is **not included in this checkout**, and no public download is currently provided. See [checkpoint setup](docs/MODEL_SETUP.md) for the expected format and optional SVM assets. YOLO detection and pose weights are separate pretrained models.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the demo](http://127.0.0.1:8000) or [interactive API docs](http://127.0.0.1:8000/docs). The browser interface is in Vietnamese. CPU inference is supported; CUDA use depends on your PyTorch installation and hardware. Dependencies list required packages but are not an exact environment lock.

To use a checkpoint at another path, set this before starting the server:

```powershell
$env:CNN_WEIGHTS = "D:\models\FINAL_MODEL.pth"
```

`YOLO_WEIGHTS` overrides the detector path; `CORS_ORIGINS` accepts comma-separated frontend origins.

To check model compatibility without downloading weights:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests verify strict state-dictionary loading and identical logits between the notebook architecture and the inference model using synthetic input. For local notebook analysis tools, install `requirements-notebook.txt`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | API status, loaded models, and asset availability |
| `GET /config` | Detector configuration and classifier metadata |
| `POST /detect` | Multipart image upload; field `file` |
| `POST /detect-url` | Detect from a remote image URL |
| `POST /dataset/load-drive` | Load and cache a ZIP test subset |
| `POST /dataset/detect-item` | Run inference on a cached image |
| `GET /dataset/image/{dataset_id}/{stem}` | Retrieve a cached image |

```powershell
curl.exe -X POST "http://127.0.0.1:8000/detect" -F "file=@sample.jpg" -F "mode=cnn"
```

Inference modes: `cnn` (default), `traditional` (requires separate SVM artifacts), and `none` (rider detection only). A successful health response confirms that the API is running; it does not certify inference readiness. The app is a local research demo; URL/ZIP loading endpoints should remain on a trusted local machine.

## Repository guide

| File | Purpose |
| --- | --- |
| [FINAL_MODEL.ipynb](FINAL_MODEL.ipynb) | Training, evaluation, error analysis, and checkpoint export |
| [helmet_cnn.py](helmet_cnn.py) | Checkpoint loading, preprocessing, classification, and explanation |
| [main.py](main.py) | FastAPI inference and test-subset endpoints |
| [pipeline.py](pipeline.py) | Gamma correction and person/motorcycle association |
| [helmet_traditional.py](helmet_traditional.py) | Optional HOG + HSV + SVM comparison pipeline |
| [best_detection_config.json](best_detection_config.json) | Detector and rider-association configuration |
| [web/index.html](web/index.html) | Local interactive demo |

## Limitations and next steps

- Improve NoHelmet recall and analyze the trade-off against false alarms.
- Evaluate the complete detector-to-classifier pipeline; crop scores do not measure missed riders.
- Measure latency on specified hardware before making real-time claims.
- Evaluate additional cameras and lighting conditions; night glare is a difficult subset.
- Publish a versioned classifier checkpoint and a verified dependency lock.

## Attribution and license

Source code is provided under the [MIT License](LICENSE). Dataset access and pretrained weights are governed by their respective providers' terms. This repository does not grant rights to redistribute those assets.

**Author:** Đặng Thái Khang · **Focus:** deep learning for computer vision.
