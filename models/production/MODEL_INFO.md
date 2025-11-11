# Production Model Information

## Model Version

**Version:** 1.0.0  
**Date:** November 11, 2025  
**Status:** ✅ Production Ready

## Performance Metrics

- **Overall Accuracy:** 100% (9/9 test videos)
- **Normal Detection:** 100% (6/6 videos)
- **Abnormal Detection:** 100% (3/3 videos)
- **Threshold:** 0.174969

## Model Architecture

- **Type:** BiLSTM Autoencoder
- **Input Shape:** (60, 16) - 60 frames × 16 features
- **Features:** 8 landmarks (Hip, Knee, Ankle, Foot Index) × 2 coordinates
- **Total Parameters:** 169,520
- **Latent Dimension:** 32

## Reconstruction Errors

- **Normal Gait:** Mean 0.1236 ± 0.0045
- **Abnormal Gait:** Mean 0.2490 ± 0.0107
- **Clear Separation:** 2× difference between normal and abnormal

## Training Details

- **Training Data:** 345 windows (with 5× augmentation)
- **Validation Data:** 50 windows
- **Test Data:** 55 windows
- **Epochs:** 90 (early stopping at epoch 75)
- **Best Validation Loss:** 0.05624
- **Training Date:** November 11, 2025

## Files

- `best_model_16landmarks.keras` - Best model weights
- `threshold.json` - Anomaly detection threshold
- `model_summary.json` - Detailed training statistics

## Usage

```python
from tensorflow import keras
import json

# Load model
model = keras.models.load_model('models/production/best_model_16landmarks.keras')

# Load threshold
with open('models/production/threshold.json', 'r') as f:
    threshold_data = json.load(f)
    threshold = threshold_data['threshold']

# Predict
reconstruction = model.predict(normalized_windows)
errors = np.mean(np.square(normalized_windows - reconstruction), axis=(1, 2))
is_abnormal = errors >= threshold
```

## Version History

- **v1.0.0** (Nov 11, 2025) - Initial production release
  - 16-feature model (8 landmarks)
  - 100% accuracy on test set
  - Trained with 5× data augmentation
