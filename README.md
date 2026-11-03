# SurfaceGuard AI: industrial surface defect segmentation
 
DL & GenAI project, IIT Madras BS Data Science, term T3-2026.
Student: Samaira Jain, roll number 25f1001409.
Kaggle competition: SurfaceGuard AI (industrial-surface-defect-detection), score cutoff 0.65.
 
## Result
 
Best leaderboard score: **0.69820** (cutoff 0.65), from an ensemble of five Unet-family models with two-threshold mask decoding. [update if a later submission is better]
 
| Submission | Validation | Leaderboard |
|---|---|---|
| Unet++ EffB3 v1 alone | 0.718 | 0.67 |
| rx50 + effb3b | 0.724 | 0.68155 |
| rx50 + effb3 + effb3b | 0.7342 | 0.6920 |
| + effb3u (4 models) | 0.7437 | 0.69502 |
| 4 models, two-threshold masks | 0.7472 | 0.69801 |
| 5 models, two-threshold masks | 0.7488 | 0.69820 |
 
## Task and metric
 
Segment four defect types (a, b, c, d) in 128 x 800 steel-strip images. 11,393 training images, 3,000 test images, 12,000 submission rows (empty mask = a single space, run-length encoding column-major, 1-indexed).
 
Score = 0.7 x foreground Dice (a missed defect scores 0) + 0.2 x false-positive score + 0.1 x empty accuracy. False alarms are cheap and misses are expensive, so low detection thresholds are the right choice.
 
## Repository layout
 
```
notebooks/   one notebook per model, plus EDA, the main (ensemble + submission) notebook and the gap analysis
models/      tuned thresholds (thr_*.json) and links to the weights on Kaggle Models
results/     W&B comparison, leaderboard history, key figures
src/         reusable code (run-length encoding, metric, models, threshold tuning, decoding)
scripts/     helper scripts
report/      final report (PDF)
```
 
Model weights (.pth) are not stored in git; they are on Kaggle Models: [add link].
 
## Models
 
| Notebook | Model | Epochs | Validation (tuned) | Leaderboard | W&B run |
|---|---|---|---|---|---|
| 03_scratch_resunet | Residual U-Net from scratch | 50 | about 0.68 | [add] | resunet-scratch |
| 04_unet_resnet34 | U-Net, pretrained ResNet34 | 20 + 30 | n/a | 0.56, 0.57 | [add] |
| 05_unetpp_effb3_v1 | Unet++ EfficientNet-B3 + classification head | 40 | 0.719 | 0.67 | unetpp-effb3-cls |
| 06_unetpp_effb3_v2 | v1 + regularization + EMA | 30 | 0.7096 | n/a | unetpp-effb3-cls-v2 |
| 07_unet_resnext50 | U-Net ResNeXt50 + classification head | 40 | 0.7016 | n/a | unet-resnext50-cls |
| 08_unetpp_effb3_taller_input | EffB3 with 2x height upscaling, scSE attention | 30 | 0.7149 | n/a | [add] |
| 09_unetpp_effb3_texture_weighted | 08 with texture-weighted sampling | 30 | 0.7115 | n/a | [add] |
| 10_unetpp_effb3_fullres_crop | 2x upscaling in both directions, width crops | 30 | 0.7119 | n/a | not logged |
| 11_unet_mit_b2 | U-Net with Mix-Transformer (MiT-B2) encoder | 30 | 0.7172 | n/a | [add] |
 
Validation scores use thresholds tuned on a fixed 10% stratified split (seed 42), the same for every model.
 
## Method
 
- **Training:** ImageNet normalization; flip, brightness and noise augmentation; encoder-decoder network with an extra image-level classification head per defect (used as a gate at inference); weighted BCE + Dice + per-image Dice loss; class-balanced sampling that oversamples defects a and b; AdamW with OneCycle; mixed precision; EMA of the weights in later models.
- **Inference:** four-view flip test-time augmentation; per-defect thresholds (detection threshold t, mask threshold tm, minimum pixels m, gate g) tuned on validation; probabilities of several models averaged.
- **Two-threshold masks:** a defect is detected at a low threshold, but the mask is drawn at a higher one. Predicted masks were about 6% to 19% too large on median (median predicted area 1.06 to 1.19 times the true area), because the very low thresholds that help detection also inflate masks. This gave +0.003 on the leaderboard.
## Key findings
 
1. **Rare defects.** The first models detected none of the 108 defect-a and none of the 31 defect-b validation cases. Balanced sampling plus a weighted loss fixed this and moved the leaderboard from about 0.58 to 0.67.
2. **Ensembling.** Averaging models of similar strength helped (+0.009, then +0.003, then about 0); adding a clearly weaker model (scratch ResUNet) hurt.
3. **Validation exceeds the leaderboard by 0.042 to 0.049 for every model.** We investigated (notebook `12_distribution_shift_analysis`):
   - A classifier on simple image statistics separates train from test images (AUC 0.756 to 0.758; 0.789 using only defect-free images).
   - The test images are more textured: about 13%, 16%, 29% and 42% of test images fall in four equal-size training texture bins.
   - All models are weakest on the most textured images, mostly by missing defects (ensemble detection 77% there against 93% to 95% elsewhere).
   - Re-weighting validation to the test texture mix lowers the validation score by about 0.017.
   - Tuning thresholds on one half of validation and scoring the other half shows about 0.02 of optimism.
4. **Defect d.** Test images with confident defect-d predictions show plausible real defects; the test set appears to contain moderately more defect d (about 21% of images with confident predictions against about 15%).
## What did not work
 
| Idea | Result |
|---|---|
| Texture-weighted sampling | No gain on plain validation; worse detection on the most textured images |
| 2x resolution in both directions | Slightly better detection on textured images, no better Dice |
| Batch-norm adaptation on test images | Leaderboard 0.67 (worse than 0.698) |
| Post-processing (hole filling, closing, largest component) | No Dice gain |
| Noise, sharpening or gain applied to validation images | Did not make them look like test images |
| Confidence-filtered pseudo-labelling | Abandoned: it selected almost no textured test images |
| Threshold-grid variants and ensemble subset search | Within leaderboard noise (+/- 0.002) |
 
## Reproducing
 
1. Each training notebook (`notebooks/03` to `11`) runs on a Kaggle GPU, logs to Weights & Biases (project `25F1001409-t32026`) and saves `unet_NAME.pth` and `thr_NAME.json`.
2. The main notebook (`notebooks/13_main_ensemble_inference`) attaches the weights, predicts validation, tunes thresholds, predicts the test set and writes the submission file.
3. Environment: Kaggle GPU image; see `requirements.txt`. Seeds and settings are in the first cells of each notebook.
## Limitations
 
- All tuning (checkpoints, thresholds, ensemble choice) uses one validation split of 1,140 images (31 defect-b cases), so validation gains of a few thousandths are not reliable.
- The texture analysis explains about a third of the validation-to-leaderboard gap; the rest is not fully explained.
- The top leaderboard score is about 0.75; we did not identify what closes the remaining gap.
## Links
 
- Weights Kaggle Models: [add]
- W&B project: [add]
- Report: `report/` [add]
 
