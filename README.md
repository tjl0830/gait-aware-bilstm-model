# GaitAware-BiLSTM

Binary gait classification system using BiLSTM autoencoder and MediaPipe pose estimation.

**Real-World Accuracy: 90%** (9/10 videos) | **Abnormal Detection: 100%** | **Normal Detection: 85.7%**

---

## Overview

Detects abnormal gait patterns using:

- **MediaPipe** for ankle landmark extraction (2 points)
- **BiLSTM Autoencoder** for unsupervised anomaly detection
- **Threshold-based classification** (error < 0.182 = Normal)
- **Data Augmentation** (5 techniques, 5x data expansion)

**Key Results:**

- Normal gait error: ~0.13 ± 0.05
- Abnormal gait error: ~0.26 ± 0.01
- Clear separation with high confidence
- Training data: 345 windows (from 32 videos + augmentation)

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Test on videos in test_videos/ folder
python scripts/04_test_inference.py
```

Results saved to `results/` folder with JSON metrics and visualizations.

---

## Training Pipeline

```bash
# 1. Extract ankle landmarks from videos
python scripts/01_extract_features.py

# 2. Normalize and create sliding windows (WITH AUGMENTATION)
python scripts/02_prepare_data.py

# 3. Train BiLSTM autoencoder on normal gait
python scripts/03_train_autoencoder.py

# 4. Test on new videos
python scripts/04_test_inference.py
```

**Training time:** ~10 minutes on CPU (with early stopping)
**Data augmentation:** 5 techniques (flip, rotation, noise, jitter, time scale)

---

## How It Works

```
Video → MediaPipe (extract ankles) → Normalize → BiLSTM Autoencoder → Error
                                                                        ↓
                                                    Error < 0.182 → Normal
                                                    Error ≥ 0.182 → Abnormal
```

Model learns normal gait patterns from 345 augmented training windows. High reconstruction error indicates abnormal gait.

**Data Augmentation Applied:**

1. Horizontal flip (gait symmetry)
2. Rotation ±3° (camera angles)
3. Gaussian noise σ=0.02 (detection errors)
4. Temporal jitter ±5 frames (phase shifts)
5. Time scaling ±10% (walking speed)

---

## Project Structure

```
 scripts/              # Python pipeline (4 scripts)
 data/                 # Processed features and training data
 models/               # Trained BiLSTM models + thresholds
 results/              # Test results (JSON + visualizations)
 test_videos/          # Sample test videos
 GPJATK-left-to-right/ # Training videos (32 normal gait)
```

---

## Documentation

- **[AUGMENTATION_RESULTS.md](AUGMENTATION_RESULTS.md)** - ⭐ Data augmentation validation & model comparison
- **[AUGMENTATION_SUMMARY.md](AUGMENTATION_SUMMARY.md)** - Augmentation implementation details
- **[technical-details.md](technical-details.md)** - Complete system architecture, model details, feature engineering
- **[guide-for-team.md](guide-for-team.md)** - Non-technical explanation for team members

---

## Requirements

- Python 3.8 - 3.11
- TensorFlow 2.10.0
- MediaPipe 0.10.0
- 4GB+ RAM (CPU only, no GPU required)

See `requirements.txt` for full dependencies.

---

## Future Work

Ready for mobile integration:

- Convert model to TensorFlow.js
- Use MediaPipe JavaScript library
- Deploy on React Native mobile app

---

**Author:** @zalzon | **Status:** Production-Ready | **Last Updated:** November 10, 2025
