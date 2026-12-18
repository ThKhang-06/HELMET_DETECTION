# Evaluation and reproduction

## Evidence and scope

All reported classifier metrics are taken from the saved test outputs in [FINAL_MODEL.ipynb](../FINAL_MODEL.ipynb), under “Bước 8”. They describe classification of annotated rider head crops, including pose/preprocessing, rather than detection of all riders in full images. Training has not been rerun during this documentation update.

The notebook's actual forward pass concatenates **192D layer4 GAP + 192D layer4 Upper-Dome + 64D layer3 GAP = 448D**. Some earlier notebook headings describe a 256D model; the executable model definition is the reference for this experiment. The inference module also supports other architectures inferred from checkpoint tensors.

## Test protocol

- Train videos: 001–070; validation: 071–085; test: 086–100.
- Test frames: 2,485; resulting head crops: 6,134.
- Test class support: Helmet = 4,970; NoHelmet = 1,164.
- Class mapping: NoHelmet = 0, Helmet = 1.
- Model selection: validation objective = 0.45 × macro F1 at 0.5 + 0.35 × NoHelmet AP + 0.20 × ROC-AUC. Saved best epoch: 62.
- Inference includes calibrated logits and horizontal-flip probability averaging.
- The notebook computes a validation threshold sweep but explicitly sets `BEST_THRESHOLD = 0.45`. It does not automatically adopt the sweep's argmax.

## Confusion matrix at threshold 0.45

Predict NoHelmet when `P(NoHelmet) >= 0.45`.

| Ground truth / prediction | Helmet | NoHelmet |
| --- | ---: | ---: |
| Helmet | 4,830 | 140 |
| NoHelmet | 714 | 450 |

Accuracy = 86.08%; macro F1 = 71.59%; weighted F1 = 84.18%; ROC-AUC = 83.91%; AP for NoHelmet = 64.55%. Accuracy alone hides the low recall of the minority NoHelmet class (38.66%).

![Saved test evaluation plots](assets/test-evaluation.png)

## Interpretation and limits

At threshold 0.50, the saved run records 79 false NoHelmet alerts and 801 missed NoHelmet crops. At 0.45, those counts become 140 and 714. This is a measurable recall/false-alarm trade-off, not evidence of deployment readiness.

The detector configuration contains separate rider-association validation metrics. Those values must not be substituted for classifier metrics or combined into an end-to-end score. Historical comparison rows in the notebook include manually entered results from earlier experiments; a controlled baseline comparison requires reproducing every method on the same data and protocol.

The final 300-frame analysis is a separate subset with 757 crops. Its metrics are not the full-test results reported in the README.

## Reproduce the notebook

1. Open `FINAL_MODEL.ipynb` in a GPU-enabled Kaggle environment (the saved run used a Tesla T4).
2. Attach the dataset corresponding to the notebook's Kaggle input path: `truongduynguyen/ai-city-track5`. Expected layout is `train/images` and `train/labels`, with video IDs 001–100 encoded in filenames. Obtain data through its provider under the applicable terms; data is not bundled here.
3. Check `IMG_DIR` and `LBL_DIR` before running. The notebook includes an alternative Kaggle input path; adjust it to the attached dataset.
4. Run cells in order. The first cell installs training dependencies. Pretrained ImageNet and pose assets may require network access.
5. Keep video-based splits, seed 42, preprocessing settings, and class mapping unchanged when comparing results.
6. Review training curves, the validation sweep, full test report, and error analysis. Export `FINAL_MODEL.pth` and run the notebook's checkpoint reload self-test.
7. Copy the exported checkpoint to the repository root for the API demo. See [model setup](MODEL_SETUP.md).

The notebook writes crops and exports under `/kaggle/working`. Crop-generation and cleanup cells remove their generated crop directory; inspect those paths before adapting the notebook to another environment.

The saved environment output reports PyTorch `2.11.0+cu130`. This is historical run metadata, not a tested environment lock. Package versions and hardware can change numerical results; record the environment of each rerun.
