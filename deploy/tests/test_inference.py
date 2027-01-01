import numpy as np
from PIL import Image

import inference as inf


class FakeSession:
    """Echoes the input, so flips must be undone correctly."""
    def run(self, _, feed):
        x = feed["image"]
        return [np.repeat(x - 128, 4, axis=1), np.zeros((1, 4), np.float32)]


def test_prepare_resizes():
    assert inf.prepare(Image.new("RGB", (300, 300))).shape == (128, 800)


def test_tta_flips_are_undone():
    gray = np.random.default_rng(0).uniform(0, 255, (128, 800)).astype(np.float32)
    plain, _ = inf.predict(FakeSession(), gray, tta=False)
    averaged, presence = inf.predict(FakeSession(), gray, tta=True)
    assert np.allclose(plain, averaged, atol=1e-6)
    assert presence.shape == (4,)


def test_small_detections_are_removed():
    probs = np.zeros((4, 128, 800))
    probs[0, :5, :5] = 0.9      # 25 pixels, below the minimum of 100
    probs[2, :20, :20] = 0.9    # 400 pixels, kept
    masks = inf.postprocess(probs, np.ones(4))
    assert not masks[0].any() and masks[2].sum() == 400


def test_rle_is_column_major():
    mask = np.zeros((128, 800), bool)
    mask[0:3, 1] = True
    assert inf.rle_encode(mask) == "129 3"
