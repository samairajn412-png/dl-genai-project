# SurfaceGuard AI: industrial surface defect segmentation

[![CI](https://github.com/samairajn412-png/dl-genai-project/actions/workflows/ci.yml/badge.svg)](https://github.com/samairajn412-png/dl-genai-project/actions/workflows/ci.yml)

**[Live demo](https://dl-genai-project-k336mccbybqw7cahn3yusw.streamlit.app/)** · **[Model release](https://github.com/samairajn412-png/dl-genai-project/releases/tag/v1.0)** · **[Deployment details](deploy/README.md)**

DL & GenAI project, IIT Madras BS Data Science, term T3-2026.
Student: **Samaira Jain** (25f1001409). Kaggle competition: SurfaceGuard AI (`industrial-surface-defect-detection`).

> The demo sleeps when unused. If you see a wake-up screen, click the button and wait for it to start.

## Result

**Final public leaderboard score: 0.72067** (cut-off 0.65, rank 169), from an average of five MiT-B2 U-Net fold models.

| Step | Public score |
|---|---|
| First pretrained U-Net (ResNet34) | 0.56 to 0.57 |
| U-Net++ ResNet34 with presence head | 0.58 to 0.59 |
| EfficientNet-B3 with balanced sampling and weighted loss | 0.67 |
| Four-model ensemble with two-threshold masks | 0.69801 |
| Six-model ensemble (single validation split) | 0.69911 |
| One MiT-B2 model, grouped cross-validation (fold 0) | 0.71554 |
| **Five MiT-B2 fold models** | **0.72067** |

The live demo runs the single fold-0 model, with thresholds tuned across all five folds, so its output can differ slightly from the 0.71554 submission.

## Task and metric

Segment four defect types (a, b, c, d) in 128 × 800 steel strip images. There are 11,393 training images, 3,000 test images and 12,000 submission rows. Masks are run-length encoded (column-major, 1-indexed).

**Score = 0.7 × Dice + 0.2 × false-positive score + 0.1 × empty accuracy.** A missed defect costs much more than a small false alarm, so low detection thresholds pay off.

The data is very unbalanced: 96.9% of pixels are background, 48.4% of images have no defect, and defect b appears in only 2.7% of images.

## Method

- **Final model:** U-Net decoder on an ImageNet-pretrained MiT-B2 (SegFormer) encoder with a presence head, 27.5M parameters.
- **Validation:** grouped, stratified 5-fold cross-validation that keeps near-duplicate images in one fold.
- **Training:** 40 epochs, batch size 16, AdamW with one-cycle schedule (peak 3e-4), mixed precision, gradient clipping, EMA. No best-epoch picking.
- **Loss:** weighted BCE, soft Dice, per image-defect Dice and presence loss.
- **Imbalance:** defects a and b are sampled and weighted more heavily.
- **Augmentation:** flips, brightness and contrast, noise, light blur, small rotation, scale and shift.
- **Inference:** four-view flip test-time augmentation, then five-model averaging.

### Decision thresholds

A defect is detected at a low level `t`, its mask is drawn at a stricter level `tm`, and detections under `m` pixels are removed. Tuned on all out-of-fold predictions:

| Defect | t | tm | m |
|---|---|---|---|
| a | 0.03 | 0.2 | 100 |
| b | 0.02 | 0.05 | 250 |
| c | 0.01 | 0.2 | 100 |
| d | 0.005 | 0.5 | 0 |

## Cross-validation results

| Fold | Score | Dice a | Dice b | Dice c | Dice d |
|---|---|---|---|---|---|
| 0 | 0.7340 | 0.387 | 0.279 | 0.677 | 0.758 |
| 1 | 0.7679 | 0.487 | 0.492 | 0.682 | 0.773 |
| 2 | 0.7415 | 0.489 | 0.420 | 0.656 | 0.773 |
| 3 | 0.7586 | 0.415 | 0.500 | 0.686 | 0.773 |
| 4 | 0.7746 | 0.499 | 0.416 | 0.703 | 0.775 |

Pooled out-of-fold score: **0.7548** plain, **0.7473** weighted to the test set's texture mix.

## Model comparison

Earlier models, all scored on the same 1,140-image validation split. The split is optimistic, so compare these with each other, not with the leaderboard.

| Model | Params (M) | Validation | Test-mix |
|---|---|---|---|
| Residual U-Net from scratch | 16.0 | 0.6872 | 0.6667 |
| U-Net ResNeXt50 | 32.0 | 0.7040 | 0.6810 |
| U-Net++ EfficientNet-B3, first run* | 13.0 | 0.7202 | 0.7008 |
| EfficientNet-B3, regularised with EMA | 12.9 | 0.7153 | 0.6947 |
| EfficientNet-B3, full-resolution crops | 13.0 | 0.7138 | 0.6945 |
| EfficientNet-B3, texture-weighted | 13.0 | 0.7132 | 0.6908 |
| EfficientNet-B3, taller input with scSE | 13.0 | 0.7167 | 0.6973 |
| U-Net MiT-B2, single split | 27.5 | 0.7207 | 0.7025 |

\* Recorded from the original run; the others were re-scored from saved weights.

## Key findings

- **Rare defects:** the first models found none of the 108 defect-a or 31 defect-b validation cases. Balanced sampling and a weighted loss gave about +0.09.
- **Leakage:** in the first split, 35% of validation images had a near-duplicate in training, against 20% for test images. Grouped folds cut the validation-to-leaderboard gap from about 0.05 to about 0.03.
- **Texture shift:** 42% of test images fall in the most textured quarter of the training distribution. All models are weakest there, mostly by missing defects.
- **Pretraining** was worth about 0.03 to 0.04 over the scratch model. A bigger model was not automatically better.
- **Ensembling** five similar models added only about 0.005.

## What did not work

| Idea | Result |
|---|---|
| Texture-weighted sampling and texture transfer | No gain |
| 2× resolution in both directions | No better Dice |
| Batch-norm adaptation on test images | Leaderboard fell to 0.67 |
| Hole filling, closing, largest component | No Dice gain |
| Confidence-filtered pseudo-labelling | Abandoned: selected almost no textured test images |

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | EDA, one notebook per model, ensemble and analysis notebooks |
| `src/` | Reusable code: run-length encoding, metric, models, thresholds, decoding |
| `scripts/` | Helper scripts |
| `reports/` | Project reports |
| `deploy/` | Web app, ONNX export, tests and Dockerfile |

Competition data and training weights are not stored in git. The demo's ONNX model is attached to the release.

## Reproducing

- The final pipeline is in `notebooks/final-nb.ipynb`: model comparison, training script, thresholds, ensemble and submission.
- It runs on a Kaggle GPU and needs the competition data, the prepared data and fold weights, which are not in this repository.
- Each fold takes about 2 hours on a T4. Runs are logged to Weights & Biases project `25F1001409-t32026`.

To run only the demo:

```bash
cd deploy
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and future work

- Defects a and b remain the weakest.
- The out-of-fold score is still about 0.027 above the leaderboard.
- The model flags defects on test images far more often than training rates suggest (defect d: about 38% against 15% with the ensemble). The cause is unknown.
- Next: a second architecture in the ensemble, pseudo-labelling, and requiring agreement between folds before keeping a defect.
