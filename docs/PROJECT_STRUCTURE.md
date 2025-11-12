# GaitAware-BiLSTM Project Structure

## Overview

This document describes the complete project organization and explains what each component does.

---

## 📁 Directory Structure

gaitaware-bilstm/
├── config/
│ └── config.yaml # System configuration (paths, hyperparameters)
│
├── data/
│ ├── raw/ # Extracted features from videos (HDF5 format)
│ └── processed/ # Preprocessed training data with augmentation
│ └── training*data_16landmarks.h5 # Main training dataset (16 features)
│
├── docs/
│ ├── figures/ # Documentation figures and diagrams
│ ├── PROJECT_STRUCTURE.md # This file
│ ├── guide-for-team.md # Team collaboration guide
│ ├── README.md # Additional documentation
│ └── technical-details.md # Technical specifications
│
├── logs/ # Application logs
│
├── models/
│ ├── production/ # Production-ready models
│ │ ├── best_model_16landmarks.keras # Main trained model (USE THIS)
│ │ ├── threshold.json # Classification threshold
│ │ └── model_summary.json # Model metadata
│ └── (old timestamped models removed)
│
├── results/
│ ├── validation/ # K-Fold cross-validation results
│ │ └── kfold_results*_.json # Statistical validation metrics
│ │
│ ├── test_results/ # Test video evaluation results
│ │ ├── final_test_results.json # Main test results
│ │ └── _.png # Test visualizations
│ │
│ ├── explainability/ # Model explainability visualizations
│ │ ├── feature*importance.png # Which landmarks matter most
│ │ ├── reconstruction_comparison*_.png # Original vs reconstructed
│ │ └── latent*space_visualization.png # Clustering analysis
│ │
│ └── visualizations/ # Additional plots and figures
│
├── scripts/
│ ├── pipeline/ # Main processing pipeline (run in order)
│ │ ├── 01_extract_features.py # Extract landmarks from videos
│ │ ├── 02_prepare_training_data.py # Create windows + augmentation
│ │ ├── 03_train_model.py # Train production model
│ │ ├── 04_validate_with_kfold.py # K-Fold validation (statistics only)
│ │ ├── 05_test_model.py # Test on videos
│ │ ├── 06_generate_plots.py # Generate additional plots
│ │ └── 07_visualize_detections.py # Visualize detections on videos
│ │
│ ├── analysis/ # Explainability and analysis scripts
│ │ ├── 01_feature_importance.py # Which features are most important
│ │ ├── 02_reconstruction_comparison.py # Compare original vs reconstructed
│ │ └── 03_latent_space_visualization.py # Visualize learned representations
│ │
│ └── utils/ # Utility modules
│ ├── augmentation.py # Data augmentation techniques
│ ├── config.py # Configuration loader
│ └── logger.py # Logging setup
│
├── test_videos/ # Test video files
│ ├── clip_normal*_.avi # Normal gait videos
│ └── clip*abnormal*\*.mp4 # Abnormal gait videos
│
├── .gitignore # Git ignore rules
├── README.md # Main project documentation
└── requirements.txt # Python dependencies

---

## 🚀 Pipeline Flow

### Phase 1: Data Preparation

Raw Videos
↓
01_extract_features.py → Extracts 8 landmarks (16 features)
↓
data/raw/features.h5
↓
02_prepare_training_data.py → Creates windows + 5x augmentation
↓
data/processed/training_data_16landmarks.h5

### Phase 2: Model Training & Validation

Training Data
↓
03*train_model.py → Trains ONE production model
↓
models/production/best_model_16landmarks.keras PRODUCTION MODEL
↓
04_validate_with_kfold.py → Validates robustness (5-fold CV)
↓
results/validation/kfold_results*\*.json (statistics only, no models)

**Key Point:** `04_validate_with_kfold.py` does NOT save models. It only calculates statistics to prove the model is robust.

### Phase 3: Testing & Evaluation

Test Videos + Production Model
↓
05_test_model.py → Tests on unseen videos
↓
results/test_results/final_test_results.json

### Phase 4: Explainability (NEW)

Production Model + Data
↓
analysis/01_feature_importance.py → Which landmarks matter
↓
analysis/02_reconstruction_comparison.py → Why it classifies
↓
analysis/03_latent_space_visualization.py → Learned patterns
↓
results/explainability/\*.png

---

## 🎯 Key Files to Know

### For Development

- **`scripts/pipeline/03_train_model.py`** - Train your production model
- **`scripts/pipeline/05_test_model.py`** - Test on new videos
- **`models/production/best_model_16landmarks.keras`** - Your trained model

### For Research/Thesis

- **`results/validation/kfold_results_*.json`** - Validation statistics
- **`results/test_results/final_test_results.json`** - Test performance
- **`results/explainability/`** - All explainability visualizations
- **`README.md`** - Project overview

### For Collaboration

- **`config/config.yaml`** - Change paths and hyperparameters here
- **`requirements.txt`** - Python dependencies
- **`docs/guide-for-team.md`** - Team guidelines

---

## 📊 Results Organization

### Validation Results

Location: `results/validation/`

- K-Fold cross-validation statistics
- Proves model robustness
- Mean ± Std metrics across 5 folds

### Test Results

Location: `results/test_results/`

- Real-world performance on test videos
- Confusion matrices
- Per-video detailed results

### Explainability

Location: `results/explainability/`

- Feature importance analysis
- Reconstruction comparisons
- Latent space visualizations

---

## 🔄 Typical Workflow

### Initial Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Check configuration
# Edit config/config.yaml if needed
```

### Full Pipeline (First Time)

```bash
# 1. Extract features
python scripts/pipeline/01_extract_features.py

# 2. Prepare training data
python scripts/pipeline/02_prepare_training_data.py

# 3. Train production model
python scripts/pipeline/03_train_model.py

# 4. Validate with K-Fold (optional but recommended)
python scripts/pipeline/04_validate_with_kfold.py

# 5. Test on videos
python scripts/pipeline/05_test_model.py

# 6. Generate explainability visualizations
python scripts/analysis/01_feature_importance.py
python scripts/analysis/02_reconstruction_comparison.py
python scripts/analysis/03_latent_space_visualization.py
```

### Quick Testing (After Training)

```bash
# Just test on new videos
python scripts/pipeline/05_test_model.py
```

---

## 🎓 For Thesis/Publication

Include these results:

1. **Model Architecture** (from `models/production/model_summary.json`)
2. **Training Performance** (from `scripts/pipeline/03_train_model.py` outputs)
3. **K-Fold Validation** (from `results/validation/kfold_results_*.json`)
   - Proves robustness across different data splits
4. **Test Performance** (from `results/test_results/final_test_results.json`)
   - Real-world accuracy: 100% (9/9 videos)
5. **Explainability** (from `results/explainability/`)
   - Feature importance
   - Reconstruction examples
   - Latent space clustering

---

## 🔧 Configuration

Edit `config/config.yaml` to change:

- Data paths
- Model hyperparameters (latent_dim, dropout, etc.)
- Training parameters (epochs, batch_size, learning_rate)
- Augmentation settings

---

## 📝 Naming Conventions

### Scripts

- `01_`, `02_`, etc. - Run in numerical order
- `pipeline/` - Main processing pipeline
- `analysis/` - Analysis and explainability scripts
- `utils/` - Reusable utility functions

### Data Files

- `*_16landmarks.h5` - Uses 16 features (8 landmarks × 2 coordinates)
- `kfold_results_YYYYMMDD_HHMMSS.json` - Timestamped results
- `best_model_*.keras` - Production model

### Result Files

- `validation/` - Cross-validation results
- `test_results/` - Test video results
- `explainability/` - Interpretability visualizations

---

## ⚠️ Important Notes

1. **Production Model**: Always use `models/production/best_model_16landmarks.keras` for inference
2. **K-Fold Purpose**: Only for validation statistics, does NOT produce inference models
3. **Test Videos**: Keep separate from training data (never train on test videos)
4. **Data Augmentation**: Already included in `training_data_16landmarks.h5` (5x expansion)

---

## 🆘 Troubleshooting

### "Model not found" error

- Check that you've run `03_train_model.py` first
- Verify `models/production/best_model_16landmarks.keras` exists

### "Data file not found" error

- Run the pipeline in order (01 → 02 → 03)
- Check paths in `config/config.yaml`

### "No features extracted" from video

- Check video format (MP4, AVI supported)
- Ensure person is visible in video
- Check MediaPipe landmark detection

---

## 📚 Additional Resources

- **Main README.md** - Project overview and quick start
- **technical-details.md** - Detailed technical specifications
- **guide-for-team.md** - Collaboration guidelines

---

Last Updated: November 12, 2025
Version: 2.0 (After reorganization)
