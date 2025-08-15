#!/usr/bin/env python3
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ---- input paths (from your message) ----
p2018 = "/Users/nafisehghasemiansorboni/urban_change_detection_vision_transformers/data/Hi-UCD-download-web/train/image/2018/0.png"
p2019 = "/Users/nafisehghasemiansorboni/urban_change_detection_vision_transformers/data/Hi-UCD-download-web/train/image/2019/0.png"
pmask = "/Users/nafisehghasemiansorboni/urban_change_detection_vision_transformers/data/Hi-UCD-download-web/train/mask/2018_2019/0.png"

# ---- output directory & filename ----
out_dir = "/Users/nafisehghasemiansorboni/urban_change_detection_vision_transformers/visualizations"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "train_sample_0_subplot.png")

# ---- load images ----
img18 = Image.open(p2018).convert("RGB")
img19 = Image.open(p2019).convert("RGB")
mask  = np.array(Image.open(pmask))  # keep as single-channel for display

# ---- plot ----
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img18); axes[0].set_title("2018"); axes[0].axis("off")
axes[1].imshow(img19); axes[1].set_title("2019"); axes[1].axis("off")
axes[2].imshow(mask, cmap="gray"); axes[2].set_title("Mask"); axes[2].axis("off")

plt.tight_layout()
fig.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved figure to: {out_path}")
