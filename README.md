# GaitAware-BiLSTM 🚶‍♂️

**Production-Ready Abnormal Gait Detection System**

## Overview

GaitAware-BiLSTM is a binary gait classification system that detects abnormal gait patterns in videos using:

- **MediaPipe BlazePose** for landmark extraction (8 landmarks: hip, knee, ankle, foot).
- **BiLSTM Autoencoder** for unsupervised anomaly detection.
- **Reconstruction error threshold** for binary classification (normal vs abnormal).

The model is trained only on normal gait data and detects anomalies when reconstruction error exceeds the learned threshold.

## 🎯 Key Features

- ✅ **100% Test Accuracy** (9/9 videos: 3 abnormal, 6 normal).
- ✅ **16-Feature Model** (8 landmarks: Hip, Knee, Ankle, Foot).
- ✅ **Data Augmentation** (5 techniques, 5x data expansion).
- ✅ **Real-Time Capable** (~30 FPS processing).
- ✅ **Production-Ready** with logging, config, and error handling.
- ✅ **Robust Training** with 5-fold cross-validation.

## 📊 Performance Metrics

| Metric                  | Value                    |
| ----------------------- | ------------------------ |
| **Overall Accuracy**    | 100% (9/9 videos)        |
| **Abnormal Detection**  | 100% (3/3 videos)        |
| **Normal Detection**    | 100% (6/6 videos)        |
| **Threshold**           | 0.1750 (95th percentile) |
| **Normal Gait Error**   | 0.1236 ± 0.0045          |
| **Abnormal Gait Error** | 0.2490 ± 0.0107          |
| **Separation Factor**   | 2.0× clear distinction   |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/zalzon/gaitaware-bilstm.git
cd gaitaware-bilstm

# Install dependencies
pip install -r requirements.txt
```

### Run Inference

```bash
# Test on videos in test_videos/ folder
python scripts/04_test_inference.py
```

Results will be saved to the `results/` folder.

## Training Pipeline

### 1. Extract Features

```bash
python scripts/pipeline/01_extract_features.py
```

Extracts 16 features (8 landmarks × 2 coordinates) from videos using MediaPipe.

### 2. Prepare Training Data

```bash
python scripts/pipeline/02_prepare_training_data.py
```

Creates 60-frame sliding windows with 50% overlap and applies data augmentation.

### 3. Train Model

```bash
# Standard training
python scripts/pipeline/03_train_model.py

# K-Fold cross-validation
python scripts/pipeline/03b_train_with_kfold.py
```

### 4. Evaluate

```bash
python scripts/pipeline/04_evaluate_model.py
```

## Data Augmentation

The system uses 5 augmentation techniques to expand training data by 5×:

1. **Horizontal Flip** - Swaps left/right landmarks (leverages gait symmetry).
2. **Rotation** (±3°) - Simulates different camera angles.
3. **Gaussian Noise** (σ=0.02) - Adds detection error robustness.
4. **Temporal Jitter** (±5 frames) - Shifts gait cycle phase.
5. **Time Scaling** (±10%) - Simulates different walking speeds.

Result: 345 training windows from 32 original videos.

## Model Architecture

Input: (60 frames, 16 features)

**Encoder:**

- Bidirectional LSTM (64 units) + Dropout(0.2)
- Bidirectional LSTM (32 units) + Dropout(0.2)
- Dense (32 units) [Latent Space]

**Decoder:**

- RepeatVector (60)
- Bidirectional LSTM (32 units) + Dropout(0.2)
- Bidirectional LSTM (64 units) + Dropout(0.2)
- TimeDistributed Dense (16 units)

**Parameters:** 169,520
**Loss:** MSE (Mean Squared Error)
**Optimizer:** Adam (LR 0.001)

## 📂 Project Structure

```
gaitaware-bilstm/
├── config/
│   └── config.yaml          # All system parameters
├── data/
│   ├── raw/                 # Extracted features
│   ├── processed/           # Training data
│   └── archive/             # Old versions
├── models/                  # Saved models
├── results/                 # Test results and visualizations
├── scripts/                 # Pipeline scripts
└── README.md                # Project documentation
```

## How It Works

Video → MediaPipe (extract ankles) → Normalize → BiLSTM Autoencoder → Error → Classification.
