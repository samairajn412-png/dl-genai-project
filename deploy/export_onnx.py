"""Run in a Kaggle notebook with the fold-0 training output attached."""
import glob
import time

import numpy as np
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class FoldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = smp.Unet("mit_b2", encoder_weights=None, classes=4,
                          aux_params=dict(classes=4, dropout=0.2))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) / 255 - self.mean) / self.std
        return self.m(x)


weights = glob.glob("/kaggle/input/**/weights_E0_f0.pth", recursive=True)
assert weights, "Attach the notebook output that contains weights_E0_f0.pth"
ckpt = torch.load(weights[0], map_location="cpu", weights_only=False)
rename = {"mu": "mean", "sd": "std"}
model = FoldNet()
model.load_state_dict({rename.get(k, k): v for k, v in ckpt["sd"].items()})
model.eval()

out = "/kaggle/working/surfaceguard_mitb2.onnx"
torch.onnx.export(model, torch.zeros(1, 1, 128, 800), out, input_names=["image"],
                  output_names=["mask_logits", "presence_logits"],
                  opset_version=17, dynamo=False)

# check that ONNX gives the same answers as PyTorch
found = glob.glob("/kaggle/input/**/X_test.npy", recursive=True)
if found:
    images = np.array(np.load(found[0], mmap_mode="r")[:10], dtype=np.float32)
else:
    images = np.random.default_rng(0).uniform(0, 255, (10, 128, 800)).astype(np.float32)
session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
worst, times = 0.0, []
for image in images:
    x = image[None, None]
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(x))[0]).numpy()
    start = time.perf_counter()
    seg = session.run(None, {"image": x})[0]
    times.append(time.perf_counter() - start)
    worst = max(worst, float(np.abs(ref - 1 / (1 + np.exp(-seg))).max()))
print(f"largest probability difference: {worst:.6f}")
print(f"median ONNX CPU time per view: {np.median(times):.3f} s")
assert worst < 1e-3, "ONNX output does not match PyTorch"
print("Export OK:", out)
