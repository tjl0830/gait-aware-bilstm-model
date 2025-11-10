# GaitAware-BiLSTM

Binary gait classification system using BiLSTM autoencoder and MediaPipe pose estimation.

**Test Accuracy: 100%** (9/9 videos) | **Abnormal Detection: 100%** | **Normal Detection: 100%**

---

## Overview

Detects abnormal gait patterns using:
- **MediaPipe** for ankle landmark extraction (2 points)
- **BiLSTM Autoencoder** for unsupervised anomaly detection
- **Threshold-based classification** (error < 0.251 = Normal)

**Key Results:**
- Normal gait error: ~0.17
- Abnormal gait error: ~0.40
- Clear separation with no overlap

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

# 2. Normalize and create sliding windows
python scripts/02_prepare_data.py

# 3. Train BiLSTM autoencoder on normal gait
python scripts/03_train_autoencoder.py

# 4. Test on new videos
python scripts/04_test_inference.py
```

**Training time:** ~20 minutes on CPU

---

## How It Works

```
Video  MediaPipe (extract ankles)  Normalize  BiLSTM Autoencoder  Error
                                                                        
                                                    Error < 0.251  Normal
                                                    Error  0.251  Abnormal
```

Model learns normal gait patterns. High reconstruction error indicates abnormal gait.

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

- **[technical-details.md](technical-details.md)** - Complete system architecture, model details, feature engineering
- **[guide-for-team.md](guide-for-team.md)** - Non-technical explanation for team members

---

## Requirements

- Python 3.8 - 3.11
- TensorFlow  2.10.0
- MediaPipe  0.10.0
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
