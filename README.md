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

### Model Architecture
- **Ensemble approach** combining:
  - **CLIP ViT-B/16**: Semantic high-level features
  - **DINOv2 ViT-B/14**: Self-supervised robust features
  
### Key Strategy
- **Aggressive augmentation** during training to simulate real-world degradations:
  - JPEG compression (40-95% quality)
  - Gaussian blur
  - Downscale/upscale transformations
  - Gaussian noise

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

*To be updated with final metrics*

---

## References

Based on recent SOTA approaches:
- "Raising the Bar of AI-generated Image Detection with CLIP" (CVPR 2024W)
- "A Bias-Free Training Paradigm for More General AI-generated Image Detection" (CVPR 2025)

---

## Authors

**Antonello Di Pede** - Eurecom IMSECU 2026
**Dario Gosmar** - Eurecom IMSECU 2026
**Andrea Gaudino** - Eurecom IMSECU 2026