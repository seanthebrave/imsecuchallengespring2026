# ImSecu2026 Challenge - Development Progress

**Team:** Antonello Di Pede, Dario Gosmar, Andrea Gaudino  
**Course:** IMSECU 2026 - Eurecom  
**Started:** February 13, 2026

---

## 🎯 Challenge Overview

### What is the goal?
Build an AI system that can tell if an image is **real** (from a camera) or **AI-generated** (created by tools like DALL-E, Stable Diffusion).

### Why is it hard?
Images in the real world get compressed (JPEG), resized, blurred. The model must still work even when images are degraded.

### How do we measure success?
- **ROC AUC**: Score from 0 to 1 (higher = better)
  - 0.5 = Random guessing
  - 0.9+ = Excellent
  - 1.0 = Perfect (impossible)
- **Accuracy**: Percentage of correct predictions

### The Data

**Provided by Challenge:**
- **Training**: 277,643 images (100k real, 177k fake)
  - Split into 6 files (shards)
  - Has labels (0=real, 1=fake)
- **Validation Eurecom**: 2,000 face images (no public labels)
- **Validation Official**: 10,000 images (no public labels)

**Our Split for Development:**
- We split the 277k training set:
  - 90% (250k) → Training
  - 10% (27k) → Internal validation (to monitor AUC during training)

---

## 🛠️ What We Built

### Our Approach: CLIP Model
We use a pre-trained AI model called **CLIP** (from OpenAI):
- Already knows how to "see" images (trained on 400M images)
- We add a small "classifier" on top
- We train only the classifier (fast!)

**Why CLIP?**
- Naturally robust to JPEG compression, blur, etc.
- Very good at distinguishing real vs fake
- Fast to train

### Technical Setup
- **Computer**: MacBook M4 Pro (24GB RAM, GPU)
- **Framework**: PyTorch with Metal (Apple GPU)
- **Libraries**: CLIP, Albumentations (for augmentation)

---

## 📅 Development Timeline

### Day 1: Setup & Infrastructure (Feb 13)

**What we did:**
1. Created project structure
2. Downloaded 277k training images
3. Built data loading system
4. Created CLIP model architecture

**Key files created:**
- `src/dataset.py` - Loads and transforms images
- `src/models.py` - CLIP detector model
- `src/train.py` - Training pipeline
- `src/inference.py` - Make predictions on new images

**Technical details:**
- Images cropped to 448×448 pixels (compatible with CLIP)
- Aggressive augmentation: JPEG compression (40-95%), blur, resize, noise
- This simulates real-world degradation

---

### Day 2: Medium Training & Validation (Feb 13-14)

**What we did:**
1. Trained CLIP on 50,000 images (1 shard)
2. Trained for 10 epochs (~6 hours)
3. Evaluated performance

**Results:**

| Metric | Value | Meaning |
|--------|-------|---------|
| **ROC AUC** | 0.973 | Excellent discrimination on unseen data |
| **Accuracy** | 91.74% | 92 out of 100 images classified correctly |
| **Precision** | 92.6% | When model says "fake", it's correct 92.6% of time |
| **Recall** | 94.7% | Detects 95% of all fake images |
| **F1 Score** | 0.936 | Balanced performance |

**Important Note on Methodology:**
Initially, we calculated metrics on the same 10% validation set used during training. 
This creates optimistic bias (data leakage at hyperparameter level). 

**Corrected Approach:**
- Training: Shard 0 (45k train + 5k validation for early stopping)
- **True Test**: 10% of Shard 1 (completely unseen, never used in any decision)
- This gives **unbiased performance estimates**

**Key Finding:** 
No overfitting detected! Test AUC (0.973) is actually HIGHER than training validation AUC (0.946).
Model generalizes excellently to completely new data.

**Confusion Matrix (True Test Set):**
```
                Predicted
              Real    Fake
Real         1552     243   (86.5% correct)
Fake          170    3035   (94.7% correct)
```

### Day 3-4: Full Training & TTA Experiments (Feb 15-16)

**What we did:**
1. Completed full CLIP training on 277k images (6 epochs, ~21 hours)
2. Generated CodaBench and Kaggle submissions
3. Identified robust AUC improvement strategy

**Full Training Results:**

| Epoch | Train Loss | Val AUC | Time/Epoch |
|-------|-----------|---------|------------|
| 1 | 0.3242 | 0.9740 | 3.5h |
| 2 | 0.2719 | 0.9815 | 3.5h |
| 3 | 0.2500 | 0.9849 | 3.5h |
| 4 | 0.2358 | 0.9865 | 3.5h |
| 5 | 0.2280 | 0.9874 | 3.5h |
| **6** | **0.2244** | **0.9877** | **3.5h** |

**Key Findings:**
- Loss decreased steadily with no overfitting
- Validation AUC improved every epoch
- Training completed in 21 hours
- Best model: epoch 6 with AUC 0.9877

---

## 📊 Model Behavior

### Prediction Distribution

**Before training (random model):**
- All predictions between 0.56-0.79
- Couldn't tell real from fake
- Predicted everything as "probably fake"

**After medium training:**
- Predictions span 0.004 to 0.999 (full range!)
- Clear separation:
  - Real images → low scores (0.0-0.3)
  - Fake images → high scores (0.7-1.0)
- Some uncertain cases in middle (0.4-0.6)

**After FULL training:**
- ROC AUC : 0.9877
- Train Loss: 0.2244

### How the Model Works

**Input:** An image (any size)  
**Processing:**
1. Resize to 512px (keeping proportions)
2. Crop to 448×448 center
3. Normalize colors
4. Extract features with CLIP (frozen, pre-trained)
5. Classify with our trained head

**Output:** Number between 0 and 1
- `0.05` → 5% fake = **REAL**
- `0.52` → 52% fake = **UNCERTAIN**
- `0.98` → 98% fake = **FAKE**

---

## 💻 Project Structure
```
ntire2026-detection/
├── data/                           # Dataset (277k images, not in git)
│   ├── train/                     # Training data (6 shards)
│   │   ├── shard_0/              # 50k images + labels.csv
│   │   ├── shard_1/              # 50k images + labels.csv
│   │   └── ...
│   └── val/                       # Validation data
│       ├── eurecom/              # 2k face images
│       └── official/             # 10k challenge images
│
├── src/                           # Source code
│   ├── dataset.py                # Load images, apply augmentation
│   ├── models.py                 # CLIP detector architecture
│   ├── train.py                  # Training loop, validation
│   └── inference.py              # Make predictions, generate CSV
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_setup_check.ipynb      # Verify PyTorch + GPU
│   ├── 02_test_dataset.ipynb     # Test data loading
│   ├── 03_test_model.ipynb       # Test CLIP model
│   ├── 04_visualize_training.ipynb  # Plot loss/AUC curves
│   ├── 05_test_inference.ipynb   # Test predictions
│   ├── 06_medium_train.ipynb     # Train on 50k images
│   └── 07_internal_validation_accuracy.ipynb  # Calculate metrics
│
├── checkpoints/                   # Saved models (not in git)
│   └── clip_medium.pth           # Best model (AUC 0.946)
│
└── submissions/                   # Prediction CSVs (not in git)
    └── medium_predictions.csv    # 2k predictions
```

---

## 🔬 Technical Deep Dive

### Data Augmentation Strategy

**Why augmentation?**
Images in real life get compressed when shared on social media, screenshots, etc. The model must work on degraded images.

**Our augmentation pipeline (70% of images):**
1. **JPEG Compression** (40-95% quality)
   - Simulates saving/sharing images
2. **Gaussian Blur** (3-9px radius)
   - Simulates out-of-focus, motion blur
3. **Downscale** (30-70% of original)
   - Simulates resize operations
4. **Gaussian Noise**
   - Simulates camera sensor noise

**Why this works:**
- Model learns that artifacts persist even after degradation
- More robust to real-world scenarios
- Critical for "Robust ROC AUC" metric

### Model Architecture
```
Input Image (448×448×3)
         ↓
CLIP Vision Encoder (FROZEN)
  - ViT-B/16 architecture
  - 149.6M parameters
  - Pre-trained on 400M images
         ↓
Feature Vector (768 dimensions)
         ↓
Classifier Head (TRAINABLE)
  - Linear(768 → 256)
  - ReLU activation
  - Dropout(0.3)
  - Linear(256 → 1)
         ↓
Output: Probability of fake (0-1)
```

### Loss Function BCEWithLogits

**Why freeze CLIP?**
- CLIP already knows how to extract good features
- Training only 197k parameters (vs 149M)
- Much faster training (~6 hours vs days)
- Less prone to overfitting

### Training Configuration

**Hyperparameters:**
- Batch size: 16 (effective: 32 with gradient accumulation)
- Learning rate: 1e-4
- Optimizer: AdamW (weight decay 0.01)
- Scheduler: Cosine annealing
- Loss: Binary Cross-Entropy with Logits
- Epochs: 6

**Hardware utilization:**
- Device: MPS (Apple M4 GPU)
- Speed: ~1.35 iterations/second
- Memory: ~8-10GB RAM usage
- Time: ~3h 35 minutes per epoch

### Robust vs Clean AUC Gap Analysis

**The Problem:**
Our model achieves 96.24% Clean AUC but only 85.21% Robust AUC - an 11% gap. This means the model performs excellently on pristine images but struggles when images undergo real-world transformations (JPEG compression, blur, resizing).

**Why This Happens:**

Current training approach:
```
Training images:   70% with augmentation (JPEG, blur, resize)
Validation images: 100% clean (center crop only)
```

**Issue:** Model is validated on clean images, so optimization focuses on Clean AUC rather than Robust AUC. Even though training sees degraded images, the validation metric doesn't reward robustness.


### Proposed Solution: Aggressive Augmentation Strategy

**Current Augmentation (Moderate):**
- 70% of images augmented
- JPEG quality: 40-95%
- Blur radius: 3-9 pixels
- Downscale: 30-70% of original

**Proposed Augmentation (Aggressive):**
- 95% of images augmented
- JPEG quality: 20-90% (much more degraded)
- Blur radius: 5-15 pixels (stronger blur)
- Downscale: 20-60% of original (more aggressive)
- Cascade transformations: JPEG + blur together
- Validation with light augmentation (50% probability)
---

## 🎯 Next Steps

### Full CLIP Training With Massive Argumentation
- Train on all 277k images (6 shards)
- Expected: 94-95% accuracy
- Time: ~19 hours (6 epochs)

---

## 📚 References

### Papers
- **CLIP**: "Learning Transferable Visual Models From Natural Language Supervision" (OpenAI, 2021)
- **Raising the Bar**: "Raising the Bar of AI-generated Image Detection with CLIP" (CVPR 2024 Workshop)
- **B-Free**: "A Bias-Free Training Paradigm for More General AI-generated Image Detection" (CVPR 2025)

### Resources
- [PyTorch Documentation](https://pytorch.org/docs)
- [Albumentations Library](https://albumentations.ai/)
- [CLIP GitHub](https://github.com/openai/CLIP)

---

**Last Updated:** February 15, 2026  
**Current Best Model:** `clip_full_epoch6.pth` (AUC 0.9877)
**Next Milestone:** Re-training with aggressive augmentation for Robust AUC improvement
