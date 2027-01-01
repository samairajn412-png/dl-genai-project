# SurfaceGuard AI: steel surface defect segmentation

**Live demo:** add-your-streamlit-link-here

Marks four kinds of defects, pixel by pixel, on 128 × 800 steel strip images.

| Result | Public leaderboard |
|---|---|
| Five-fold MiT-B2 ensemble | 0.72067 |
| Single MiT-B2 fold model (the weights in the demo) | 0.71554 |

The demo applies thresholds tuned on all five folds, so its output can differ slightly from the 0.71554 submission.

## Highlights
- Grouped 5-fold cross-validation to stop near-duplicate leakage
- Balanced sampling and weighted loss for rare defects
- ONNX export with a PyTorch parity check
- Streamlit app, unit tests, Docker and GitHub Actions

## Architecture
```mermaid
flowchart LR
  A[Upload] --> B[Resize to 800×128] --> C[ONNX Runtime<br>U-Net + MiT-B2] --> D[Thresholds] --> E[Overlay and RLE]
```

## Run locally
```bash
cd deploy
pip install -r requirements.txt
streamlit run app.py
```
