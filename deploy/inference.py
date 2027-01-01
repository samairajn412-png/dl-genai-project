"""Model loading, prediction and post-processing (no UI code, so it can be tested)."""
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

H, W = 128, 800
CLASSES = ["a", "b", "c", "d"]
COLORS = [(230, 57, 70), (46, 196, 110), (52, 120, 246), (255, 190, 11)]
# t = detect level, tm = draw level, m = minimum pixels, g = presence gate
# (tuned on the out-of-fold predictions of all five folds)
THRESHOLDS = [(0.03, 0.2, 100, 0.0), (0.02, 0.05, 250, 0.0),
              (0.01, 0.2, 100, 0.0), (0.005, 0.5, 0, 0.0)]
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://github.com/samairajn412-png/dl-genai-project/releases/download/"
    "v1.0/surfaceguard_mitb2.onnx")


def model_path() -> str:
    """Use a local model if MODEL_PATH is set, otherwise download it once."""
    local = os.environ.get("MODEL_PATH")
    if local:
        return local
    target = Path(tempfile.gettempdir()) / "surfaceguard_mitb2.onnx"
    if not target.exists():
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(target)  # never leave a half-downloaded model behind
    return str(target)


def load_session():
    import onnxruntime as ort
    return ort.InferenceSession(model_path(), providers=["CPUExecutionProvider"])


def prepare(image: Image.Image) -> np.ndarray:
    """Any image -> 128 x 800 gray float array with values 0..255."""
    gray = image.convert("L")
    if gray.size != (W, H):
        gray = gray.resize((W, H), Image.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def predict(session, gray: np.ndarray, tta: bool = True):
    """Return pixel probabilities (4, H, W) and presence probabilities (4,)."""
    x = gray[None, None]
    views = [(), (3,), (2,), (2, 3)] if tta else [()]
    probs, presence = 0, 0
    for axes in views:
        inp = np.ascontiguousarray(np.flip(x, axes) if axes else x)
        seg, cls = session.run(None, {"image": inp})
        p = sigmoid(seg)
        probs = probs + (np.flip(p, axes) if axes else p)
        presence = presence + sigmoid(cls)
    return probs[0] / len(views), presence[0] / len(views)


def postprocess(probs, presence) -> np.ndarray:
    """Apply the competition thresholds -> boolean masks (4, H, W)."""
    masks = np.zeros(probs.shape, dtype=bool)
    for c, (t, tm, m, g) in enumerate(THRESHOLDS):
        detected = probs[c] > t
        if detected.sum() >= max(m, 1) and presence[c] > g:
            strict = probs[c] > tm
            masks[c] = strict if strict.any() else detected
    return masks


def overlay(gray, masks, alpha: float = 0.55) -> Image.Image:
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for mask, color in zip(masks, COLORS):
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(color)
    return Image.fromarray(rgb.astype(np.uint8))


def rle_encode(mask) -> str:
    """Column-major, 1-based run-length encoding (the Kaggle format)."""
    p = np.concatenate([[0], mask.T.flatten().astype(np.uint8), [0]])
    runs = np.where(p[1:] != p[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))
