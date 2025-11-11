# GaitAware-BiLSTM 🚶‍♂️# GaitAware-BiLSTM

**Production-Ready Abnormal Gait Detection System**Binary gait classification system using BiLSTM autoencoder and MediaPipe pose estimation.

[![Accuracy](https://img.shields.io/badge/Accuracy-100%25-brightgreen)]()**Real-World Accuracy: 90%** (9/10 videos) | **Abnormal Detection: 100%** | **Normal Detection: 85.7%**

[![Python](https://img.shields.io/badge/Python-3.8+-blue)]()

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)]()---

Detects abnormal gait patterns using BiLSTM autoencoders and MediaPipe pose estimation.## Overview

---Detects abnormal gait patterns using:

## 🎯 Key Features- **MediaPipe** for ankle landmark extraction (2 points)

- **BiLSTM Autoencoder** for unsupervised anomaly detection

- ✅ **100% Test Accuracy** (9/9 videos: 3 abnormal, 6 normal)- **Threshold-based classification** (error < 0.182 = Normal)

- ✅ **16-Feature Model** (8 landmarks: Hip, Knee, Ankle, Foot)- **Data Augmentation** (5 techniques, 5x data expansion)

- ✅ **Real-Time Capable** (~30 FPS processing)

- ✅ **Production-Ready** with logging, config, and error handling**Key Results:**

- ✅ **Robust Training** with 5-fold cross-validation

- ✅ **Data Augmentation** (5x expansion)- Normal gait error: ~0.13 ± 0.05

- Abnormal gait error: ~0.26 ± 0.01

---- Clear separation with high confidence

- Training data: 345 windows (from 32 videos + augmentation)

## 📊 Performance Metrics

---

### Production Model (v1.0.0)

| Metric | Value |## Quick Start

|--------|-------|

| **Overall Accuracy** | 100% (9/9 videos) |```bash

| **Abnormal Detection** | 100% (3/3 videos) |# Install dependencies

| **Normal Detection** | 100% (6/6 videos) |pip install -r requirements.txt

| **Threshold** | 0.1750 (95th percentile) |

| **Normal Gait Error** | 0.1236 ± 0.0045 |# Test on videos in test_videos/ folder

| **Abnormal Gait Error** | 0.2490 ± 0.0107 |python scripts/04_test_inference.py

| **Separation Factor** | 2.0× clear distinction |```

---Results saved to `results/` folder with JSON metrics and visualizations.

## 🚀 Quick Start---

### Installation## Training Pipeline

````bash

git clone https://github.com/zalzon/gaitaware-bilstm.git```bash

cd gaitaware-bilstm# 1. Extract ankle landmarks from videos

pip install -r requirements.txtpython scripts/01_extract_features.py

````

# 2. Normalize and create sliding windows (WITH AUGMENTATION)

### Quick Testpython scripts/02_prepare_data.py

````bash

python scripts/pipeline/04_evaluate_model.py# 3. Train BiLSTM autoencoder on normal gait

```python scripts/03_train_autoencoder.py



Results saved to `results/test_results/` and `results/visualizations/`# 4. Test on new videos

python scripts/04_test_inference.py

---```



## 📂 Project Structure**Training time:** ~10 minutes on CPU (with early stopping)

**Data augmentation:** 5 techniques (flip, rotation, noise, jitter, time scale)

````

gaitaware-bilstm/---

├── config/config.yaml # All system parameters

├── data/## How It Works

│ ├── raw/ # Extracted features

│ ├── processed/ # Training data```

│ └── archive/ # Old versionsVideo → MediaPipe (extract ankles) → Normalize → BiLSTM Autoencoder → Error

├── models/ ↓

│ ├── production/ # Production model Error < 0.182 → Normal

│ └── archive/ # Model history Error ≥ 0.182 → Abnormal

├── scripts/```

│ ├── pipeline/ # Main processing pipeline

│ ├── utils/ # Logging, config, augmentationModel learns normal gait patterns from 345 augmented training windows. High reconstruction error indicates abnormal gait.

│ └── analysis/ # Analysis tools

├── results/ # Test results & visualizations**Data Augmentation Applied:**

├── logs/ # Application logs

└── docs/ # Documentation1. Horizontal flip (gait symmetry)

````2. Rotation ±3° (camera angles)

3. Gaussian noise σ=0.02 (detection errors)

---4. Temporal jitter ±5 frames (phase shifts)

5. Time scaling ±10% (walking speed)

## 🔄 Full Pipeline

---

### 1. Feature Extraction

```bash## Project Structure

python scripts/pipeline/01_extract_features.py

````

Extracts 8 landmarks (16 features) using MediaPipe BlazePose. scripts/ # Python pipeline (4 scripts)

data/ # Processed features and training data

### 2. Data Preparation models/ # Trained BiLSTM models + thresholds

````bash results/              # Test results (JSON + visualizations)

python scripts/pipeline/02_prepare_training_data.py test_videos/          # Sample test videos

``` GPJATK-left-to-right/ # Training videos (32 normal gait)

Creates 60-frame windows with 5× data augmentation.```



### 3. Model Training---

```bash

# Standard training## Documentation

python scripts/pipeline/03_train_model.py

- **[AUGMENTATION_RESULTS.md](AUGMENTATION_RESULTS.md)** - ⭐ Data augmentation validation & model comparison

# K-Fold cross-validation- **[AUGMENTATION_SUMMARY.md](AUGMENTATION_SUMMARY.md)** - Augmentation implementation details

python scripts/pipeline/03b_train_with_kfold.py- **[technical-details.md](technical-details.md)** - Complete system architecture, model details, feature engineering

```- **[guide-for-team.md](guide-for-team.md)** - Non-technical explanation for team members



### 4. Evaluation---

```bash

python scripts/pipeline/04_evaluate_model.py## Requirements

````

- Python 3.8 - 3.11

---- TensorFlow 2.10.0

- MediaPipe 0.10.0

## ⚙️ Configuration- 4GB+ RAM (CPU only, no GPU required)

All parameters in `config/config.yaml`:See `requirements.txt` for full dependencies.

````yaml---

model:

  latent_dim: 32## Future Work

  dropout_rate: 0.2

Ready for mobile integration:

training:

  epochs: 100- Convert model to TensorFlow.js

  batch_size: 32- Use MediaPipe JavaScript library

  - Deploy on React Native mobile app

data_preparation:

  window_size: 60---

  use_augmentation: true

```**Author:** @zalzon | **Status:** Production-Ready | **Last Updated:** November 10, 2025


Access in code:
```python
from utils.config import get_config
config = get_config()
epochs = config.get('training.epochs')
````

---

## 📝 Logging

Centralized logging with file and console output:

```python
from utils.logger import setup_logger
logger = setup_logger(__name__)
logger.info("Processing started")
```

Logs saved to `logs/` directory.

---

## 🔬 Data Augmentation

5 techniques for robust training:

- Horizontal flip
- Time scaling (0.9×, 1.1×)
- Gaussian noise
- Time shift
- Rotation (±5°)

Result: **345 training windows** (from 72 original)

---

## 📈 Model Details

### Architecture

```
Encoder: Input(60,16) → BiLSTM(64) → BiLSTM(32) → Dense(32)
Decoder: RepeatVector → BiLSTM(32) → BiLSTM(64) → Dense(16)
```

### Training

- Parameters: 169,520
- Optimizer: Adam (LR 0.001)
- Early stopping: Patience 15
- Best epoch: 75/90

---

## 📚 Documentation

- **[Setup Guide](docs/SETUP.md)** - Installation and configuration
- **[Architecture](docs/ARCHITECTURE.md)** - Technical details
- **[Model Info](models/production/MODEL_INFO.md)** - Model specifications

---

## 🚀 Production Deployment

### Load Production Model

```python
from tensorflow import keras
import json

# Load model and threshold
model = keras.models.load_model('models/production/best_model_16landmarks.keras')
with open('models/production/threshold.json', 'r') as f:
    threshold = json.load(f)['threshold']

# Predict
reconstruction = model.predict(normalized_windows)
errors = np.mean(np.square(normalized_windows - reconstruction), axis=(1, 2))
is_abnormal = errors >= threshold
```

---

## 🤝 Contributing

Contributions welcome! Please fork and submit PR.

---

## 📄 License

MIT License

---

## 🙏 Acknowledgments

- MediaPipe (pose estimation)
- TensorFlow (deep learning)
- GPJATK Dataset

---

**Last Updated**: November 11, 2025 | **Version**: 1.0.0 | **Status**: Production Ready ✅
