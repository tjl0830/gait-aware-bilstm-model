# GaitAware-BiLSTM# GaitAware-BiLSTM 🚶‍♂️# GaitAware-BiLSTM



Abnormal gait detection system using BiLSTM autoencoder and MediaPipe pose estimation.**Production-Ready Abnormal Gait Detection System**Binary gait classification system using BiLSTM autoencoder and MediaPipe pose estimation.



## Overview[![Accuracy](https://img.shields.io/badge/Accuracy-100%25-brightgreen)]()**Real-World Accuracy: 90%** (9/10 videos) | **Abnormal Detection: 100%** | **Normal Detection: 85.7%**



This system detects abnormal gait patterns in videos using:[![Python](https://img.shields.io/badge/Python-3.8+-blue)]()

- **MediaPipe BlazePose** for landmark extraction (8 landmarks: hip, knee, ankle, foot)

- **BiLSTM Autoencoder** for unsupervised anomaly detection[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)]()---

- **Reconstruction error threshold** for binary classification (normal vs abnormal)

Detects abnormal gait patterns using BiLSTM autoencoders and MediaPipe pose estimation.## Overview

The model is trained only on normal gait data and detects anomalies when reconstruction error exceeds the learned threshold.

---Detects abnormal gait patterns using:

## Performance

## 🎯 Key Features- **MediaPipe** for ankle landmark extraction (2 points)

| Metric | Value |

|--------|-------|- **BiLSTM Autoencoder** for unsupervised anomaly detection

| Test Accuracy | 100% (9/9 videos) |

| Abnormal Detection | 100% (3/3 videos) |- ✅ **100% Test Accuracy** (9/9 videos: 3 abnormal, 6 normal)- **Threshold-based classification** (error < 0.182 = Normal)

| Normal Detection | 100% (6/6 videos) |

| Normal Gait Error | 0.124 ± 0.005 |- ✅ **16-Feature Model** (8 landmarks: Hip, Knee, Ankle, Foot)- **Data Augmentation** (5 techniques, 5x data expansion)

| Abnormal Gait Error | 0.249 ± 0.011 |

| Threshold | 0.175 (95th percentile) |- ✅ **Real-Time Capable** (~30 FPS processing)



**5-Fold Cross-Validation Results:**- ✅ **Production-Ready** with logging, config, and error handling**Key Results:**

- Train Loss: 0.0545 ± 0.0028

- Val Loss: 0.0594 ± 0.0095- ✅ **Robust Training** with 5-fold cross-validation

- Train MAE: 0.1535 ± 0.0020

- Val MAE: 0.1573 ± 0.0084- ✅ **Data Augmentation** (5x expansion)- Normal gait error: ~0.13 ± 0.05



## Quick Start- Abnormal gait error: ~0.26 ± 0.01



### Installation---- Clear separation with high confidence



```bash- Training data: 345 windows (from 32 videos + augmentation)

git clone https://github.com/zalzon/gaitaware-bilstm.git

cd gaitaware-bilstm## 📊 Performance Metrics

pip install -r requirements.txt

```---



### Run Inference### Production Model (v1.0.0)



```bash| Metric | Value |## Quick Start

python scripts/pipeline/04_evaluate_model.py

```|--------|-------|



Results will be saved to `results/` folder.| **Overall Accuracy** | 100% (9/9 videos) |```bash



## Training Pipeline| **Abnormal Detection** | 100% (3/3 videos) |# Install dependencies



### 1. Extract Features| **Normal Detection** | 100% (6/6 videos) |pip install -r requirements.txt

```bash

python scripts/pipeline/01_extract_features.py| **Threshold** | 0.1750 (95th percentile) |

```

Extracts 16 features (8 landmarks × 2 coordinates) from videos using MediaPipe.| **Normal Gait Error** | 0.1236 ± 0.0045 |# Test on videos in test_videos/ folder



### 2. Prepare Training Data| **Abnormal Gait Error** | 0.2490 ± 0.0107 |python scripts/04_test_inference.py

```bash

python scripts/pipeline/02_prepare_training_data.py| **Separation Factor** | 2.0× clear distinction |```

```

Creates 60-frame sliding windows with 50% overlap and applies data augmentation.---Results saved to `results/` folder with JSON metrics and visualizations.



### 3. Train Model## 🚀 Quick Start---

```bash

# Standard training### Installation## Training Pipeline

python scripts/pipeline/03_train_model.py

````bash

# K-Fold cross-validation

python scripts/pipeline/03b_train_with_kfold.pygit clone https://github.com/zalzon/gaitaware-bilstm.git```bash

```

cd gaitaware-bilstm# 1. Extract ankle landmarks from videos

### 4. Evaluate

```bashpip install -r requirements.txtpython scripts/01_extract_features.py

python scripts/pipeline/04_evaluate_model.py

```````



## Data Augmentation# 2. Normalize and create sliding windows (WITH AUGMENTATION)



The system uses 5 augmentation techniques to expand training data by 5×:### Quick Testpython scripts/02_prepare_data.py



1. **Horizontal Flip** - Swaps left/right landmarks (leverages gait symmetry)````bash

2. **Rotation** (±3°) - Simulates different camera angles

3. **Gaussian Noise** (σ=0.02) - Adds detection error robustnesspython scripts/pipeline/04_evaluate_model.py# 3. Train BiLSTM autoencoder on normal gait

4. **Temporal Jitter** (±5 frames) - Shifts gait cycle phase

5. **Time Scaling** (±10%) - Simulates different walking speeds```python scripts/03_train_autoencoder.py



Result: 345 training windows from 32 original videos



## Model ArchitectureResults saved to `results/test_results/` and `results/visualizations/`# 4. Test on new videos



```python scripts/04_test_inference.py

Input: (60 frames, 16 features)

---```

Encoder:

  - Bidirectional LSTM (64 units) + Dropout(0.2)

  - Bidirectional LSTM (32 units) + Dropout(0.2)

  - Dense (32 units) [Latent Space]## 📂 Project Structure**Training time:** ~10 minutes on CPU (with early stopping)



Decoder:**Data augmentation:** 5 techniques (flip, rotation, noise, jitter, time scale)

  - RepeatVector (60)

  - Bidirectional LSTM (32 units) + Dropout(0.2)````

  - Bidirectional LSTM (64 units) + Dropout(0.2)

  - TimeDistributed Dense (16 units)gaitaware-bilstm/---



Output: Reconstructed (60 frames, 16 features)├── config/config.yaml # All system parameters

```

├── data/## How It Works

**Parameters:** 169,520  

**Loss:** MSE (Mean Squared Error)  │ ├── raw/ # Extracted features

**Optimizer:** Adam (LR 0.001)

│ ├── processed/ # Training data```

## Project Structure

│ └── archive/ # Old versionsVideo → MediaPipe (extract ankles) → Normalize → BiLSTM Autoencoder → Error

```

gaitaware-bilstm/├── models/ ↓

├── config/

│   └── config.yaml              # Configuration file│ ├── production/ # Production model Error < 0.182 → Normal

├── data/

│   ├── raw/                     # Extracted features│ └── archive/ # Model history Error ≥ 0.182 → Abnormal

│   ├── processed/               # Training data

│   └── archive/                 # Archived data├── scripts/```

├── models/

│   ├── production/              # Production model & threshold│ ├── pipeline/ # Main processing pipeline

│   │   ├── best_model_16landmarks.keras

│   │   ├── threshold.json│ ├── utils/ # Logging, config, augmentationModel learns normal gait patterns from 345 augmented training windows. High reconstruction error indicates abnormal gait.

│   │   └── MODEL_INFO.md

│   └── archive/                 # Training history│ └── analysis/ # Analysis tools

├── scripts/

│   ├── pipeline/                # Main processing scripts├── results/ # Test results & visualizations**Data Augmentation Applied:**

│   │   ├── 01_extract_features.py

│   │   ├── 02_prepare_training_data.py├── logs/ # Application logs

│   │   ├── 03_train_model.py

│   │   ├── 03b_train_with_kfold.py└── docs/ # Documentation1. Horizontal flip (gait symmetry)

│   │   └── 04_evaluate_model.py

│   ├── utils/                   # Utilities````2. Rotation ±3° (camera angles)

│   │   ├── augmentation.py

│   │   ├── config.py3. Gaussian noise σ=0.02 (detection errors)

│   │   └── logger.py

│   └── analysis/                # Analysis tools---4. Temporal jitter ±5 frames (phase shifts)

├── results/                     # Test results & visualizations

├── logs/                        # Application logs5. Time scaling ±10% (walking speed)

├── test_videos/                 # Test videos

├── GPJATK-left-to-right/       # Training videos (normal gait)## 🔄 Full Pipeline

└── requirements.txt

```---



## Configuration### 1. Feature Extraction



All parameters are in `config/config.yaml`:```bash## Project Structure



```yamlpython scripts/pipeline/01_extract_features.py

model:

  latent_dim: 32````

  dropout_rate: 0.2

Extracts 8 landmarks (16 features) using MediaPipe BlazePose. scripts/ # Python pipeline (4 scripts)

training:

  epochs: 100data/ # Processed features and training data

  batch_size: 32

  learning_rate: 0.001### 2. Data Preparation models/ # Trained BiLSTM models + thresholds



data_preparation:````bash results/              # Test results (JSON + visualizations)

  window_size: 60

  overlap: 0.5python scripts/pipeline/02_prepare_training_data.py test_videos/          # Sample test videos

  use_augmentation: true

  num_augmentations: 4``` GPJATK-left-to-right/ # Training videos (32 normal gait)

```

Creates 60-frame windows with 5× data augmentation.```

## Requirements



- Python 3.8+

- TensorFlow 2.10.0### 3. Model Training---

- MediaPipe 0.10.0

- OpenCV 4.7.0```bash

- NumPy, SciPy, scikit-learn, h5py

# Standard training## Documentation

See `requirements.txt` for complete list.

python scripts/pipeline/03_train_model.py

## Documentation

- **[AUGMENTATION_RESULTS.md](AUGMENTATION_RESULTS.md)** - ⭐ Data augmentation validation & model comparison

- **[technical-details.md](technical-details.md)** - Detailed technical documentation

- **[guide-for-team.md](guide-for-team.md)** - Non-technical team guide# K-Fold cross-validation- **[AUGMENTATION_SUMMARY.md](AUGMENTATION_SUMMARY.md)** - Augmentation implementation details

- **[models/production/MODEL_INFO.md](models/production/MODEL_INFO.md)** - Production model info

python scripts/pipeline/03b_train_with_kfold.py- **[technical-details.md](technical-details.md)** - Complete system architecture, model details, feature engineering

## License

```- **[guide-for-team.md](guide-for-team.md)** - Non-technical explanation for team members

MIT License



## Authors

### 4. Evaluation---

**GaitAware Team** - Abnormal Gait Detection Research Project

```bash

---

python scripts/pipeline/04_evaluate_model.py## Requirements

**Status:** Production Ready ✅ | **Last Updated:** November 11, 2025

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
