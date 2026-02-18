# NTIRE 2026 - Robust AI-Generated Image Detection

Deep learning solution for detecting AI-generated images with robustness to real-world post-processing transformations (JPEG compression, blur, resize).

Course project for **IMSECU 2026** (Eurecom).

---

## Challenge Overview

- **Task**: Binary classification (Real vs. AI-generated images)
- **Primary Metric**: Robust ROC AUC (images with post-processing)
- **Secondary Metric**: Clean ROC AUC (original images)
- **Dataset**: ~277k training images, 10k validation images

---

## Approach

### Models implemented

This repository currently supports three training targets:

- **CLIPDetector**: CLIP ViT-B/16 backbone with a classifier head (baseline).
- **DINOv2Detector**: DINOv2 backbone (frozen) with a lightweight classifier head.
- **TransFusionNet (CLIP + DINOv2 fusion)**: region-aligned token fusion + spatial transformer classifier.

### TransFusionNet: region-aligned CLIP+DINOv2 token fusion

Instead of combining the final logits of each backbone, the fusion model operates directly on the **patch tokens** from the last hidden states:

1. **Extract tokens**
   - Use CLIP and DINOv2 patch tokens (not the backbones’ classifier outputs).

2. **Project into a shared feature space**
   - Two linear projectors map both token features into a common dimension:
     - `proj_dino: dim_dino → 512`
     - `proj_clip: dim_clip → 512`

3. **Spatial alignment (token grid resizing)**
   - Patch grids have different resolutions (different patch sizes), so token counts differ.
   - Tokens are reshaped into `(B, F, H, W)` grids and aligned to a shared `(Ht, Wt)` using **bicubic interpolation**:
     - This enables “same spatial index == same image region” fusion.

4. **Per-location stream fusion (2-token self-attention)**
   - For each location `p`, fuse the pair `[d_tok[p], c_tok[p]]` with multi-head attention over the _stream axis_ (length 2).
   - Intuition (per location):
     - `new_dino = α * dino + (1-α) * clip`
     - `new_clip = β * clip + (1-β) * dino`
   - Then residual + LayerNorm and a mean over the 2 streams produce a single fused token per location.

5. **Spatial modeling + classification**
   - A learnable `[CLS]` token is prepended to the fused spatial tokens.
   - A Transformer encoder models global context across locations.
   - Final prediction comes from the transformed CLS embedding (linear head).

---

## Repository Structure

```
ntire2026-detection/
├── data/                    # Dataset (not tracked)
│   ├── train/              # 6 shards (~277k images)
│   └── val/                # Validation sets
├── src/                     # Source code
│   ├── dataset.py          # Data loading & augmentation
│   ├── models.py           # Model architectures
│   ├── train.py            # Training pipeline
│   └── inference.py        # Prediction & submission
├── notebooks/               # Jupyter notebooks
├── checkpoints/             # Trained models (not tracked)
└── submissions/             # Submission files (not tracked)
```

---

## Setup

### Requirements

- Python 3.13+
- PyTorch 2.9+ with MPS support (Apple Silicon)
- 24GB RAM minimum

### Installation

```bash
pip install -r requirements.txt
```

---

## Hardware

Developed and trained on:

- **MacBook Pro M4 Pro**
- 14-core CPU, 20-core GPU
- 16-core Neural Engine
- 24GB unified memory

---

## Results

_To be updated with final metrics_

---

## References

Based on recent SOTA approaches:

- "Raising the Bar of AI-generated Image Detection with CLIP" (CVPR 2024W)
- "A Bias-Free Training Paradigm for More General AI-generated Image Detection" (CVPR 2025)

---

## Authors

**Antonello Di Pede**
**Dario Gosmar**
**Andrea Gaudino**
**Sean Kim**
