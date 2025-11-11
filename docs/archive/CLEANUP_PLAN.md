# Project Cleanup & Reorganization Plan
**Date:** November 11, 2025

## 📋 Current Issues

### 1. **Data Files - Mixed Versions**
- ❌ `gpjatk_features.h5` (4 features) - OLD
- ❌ `gpjatk_features_16f.h5` (16 features) - CURRENT
- ❌ `gpjatk_training_data.h5` (4 features) - OLD
- ❌ `gpjatk_training_data_16f.h5` (16 features) - CURRENT
- ❌ `gpjatk_training_data_backup.h5` - BACKUP (unclear purpose)

### 2. **Model Files - Too Many Versions**
- ❌ 7 different model versions (14+ files)
- ❌ Mix of 4-feature and 16-feature models
- ❌ No clear naming: which is production-ready?

### 3. **Documentation - Redundant**
- ❌ `AUGMENTATION_RESULTS.md` - Temporary analysis
- ❌ `AUGMENTATION_SUMMARY.md` - Temporary analysis
- ❌ `EXECUTIVE_SUMMARY.md` - Outdated?
- ❌ `PROJECT_STATUS.md` - Outdated?
- ❌ `guide-for-team.md` - Needs update
- ❌ `technical-details.md` - Needs update

### 4. **Scripts - Inconsistent Naming**
- ❌ `01_extract_features.py` - 4 features (OLD)
- ❌ `01_extract_features_16f.py` - 16 features (CURRENT)
- ❌ Mix of utility scripts with main pipeline
- ❌ No clear distinction between utils and main pipeline

### 5. **Results - Multiple Test Runs**
- ❌ 5 different test result files
- ❌ Which one is the final result?

---

## 🎯 Proposed New Structure

```
gaitaware-bilstm/
│
├── 📁 config/                          # NEW: Configuration files
│   ├── config.yaml                     # Main configuration
│   └── paths.yaml                      # Path configurations
│
├── 📁 data/
│   ├── 📁 raw/                         # NEW: Separate raw features
│   │   └── features_16landmarks.h5     # Renamed for clarity
│   ├── 📁 processed/                   # NEW: Processed training data
│   │   └── training_data_16landmarks.h5
│   └── 📁 archive/                     # NEW: Old/backup data
│       ├── features_4landmarks.h5      # Archived 4-feature version
│       └── training_data_4landmarks.h5
│
├── 📁 models/
│   ├── 📁 production/                  # NEW: Production-ready models
│   │   ├── best_model_16landmarks.keras
│   │   ├── threshold.json
│   │   └── model_info.json            # NEW: Model metadata
│   ├── 📁 archive/                     # NEW: Old model versions
│   │   └── [all old models here]
│   └── README.md                       # NEW: Model version history
│
├── 📁 results/
│   ├── 📁 test_results/                # NEW: Test results
│   │   └── final_test_20251111.json
│   ├── 📁 visualizations/              # NEW: All plots
│   │   └── final_results_20251111.png
│   └── 📁 archive/                     # NEW: Old results
│
├── 📁 scripts/
│   ├── 📁 pipeline/                    # NEW: Main processing pipeline
│   │   ├── 01_extract_features.py     # Renamed (16 landmarks by default)
│   │   ├── 02_prepare_training_data.py
│   │   ├── 03_train_model.py
│   │   ├── 04_evaluate_model.py       # Renamed from test_inference
│   │   ├── 05_generate_plots.py
│   │   └── 06_visualize_detections.py
│   ├── 📁 utils/                       # NEW: Utility modules
│   │   ├── augmentation.py
│   │   ├── feature_extraction.py      # NEW: Extracted from pipeline
│   │   ├── data_processing.py         # NEW: Extracted from pipeline
│   │   └── visualization.py           # NEW: Extracted from pipeline
│   └── 📁 analysis/                    # NEW: Analysis scripts
│       ├── compare_models.py
│       └── validate_data.py
│
├── 📁 docs/                            # NEW: All documentation
│   ├── README.md                       # Main documentation
│   ├── SETUP.md                        # Setup instructions
│   ├── ARCHITECTURE.md                 # System architecture
│   ├── API.md                          # API documentation
│   └── 📁 archive/                     # Old docs
│       ├── AUGMENTATION_RESULTS.md
│       └── PROJECT_STATUS.md
│
├── 📁 test_videos/
│   ├── [normal videos]
│   └── 📁 out_of_domain/
│       └── README.md
│
├── 📁 logs/                            # NEW: Application logs
│   └── .gitkeep
│
├── .gitignore
├── requirements.txt
└── README.md                           # Project overview
```

---

## ✅ Cleanup Actions

### Phase 1: Archive Old Data (SAFE - No deletion)
- [ ] Move `data/gpjatk_features.h5` → `data/archive/features_4landmarks.h5`
- [ ] Move `data/gpjatk_training_data.h5` → `data/archive/training_data_4landmarks.h5`
- [ ] Move `data/gpjatk_training_data_backup.h5` → `data/archive/backup_training_data.h5`
- [ ] Rename `data/gpjatk_features_16f.h5` → `data/raw/features_16landmarks.h5`
- [ ] Rename `data/gpjatk_training_data_16f.h5` → `data/processed/training_data_16landmarks.h5`

### Phase 2: Organize Models
- [ ] Create `models/production/` folder
- [ ] Copy best 16-feature model to production:
  - `bilstm_autoencoder_20251111_224830_best.keras` → `best_model_16landmarks.keras`
  - Copy threshold and summary files
- [ ] Move all old models to `models/archive/`
- [ ] Create `models/production/model_info.json` with metadata

### Phase 3: Clean Documentation
- [ ] Create `docs/` folder
- [ ] Move to docs/:
  - `README.md` → `docs/README.md` (keep copy in root)
  - `technical-details.md` → `docs/ARCHITECTURE.md` (update)
  - `guide-for-team.md` → `docs/SETUP.md` (update)
- [ ] Move to `docs/archive/`:
  - `AUGMENTATION_RESULTS.md`
  - `AUGMENTATION_SUMMARY.md`
  - `EXECUTIVE_SUMMARY.md`
  - `PROJECT_STATUS.md`

### Phase 4: Reorganize Scripts
- [ ] Create `scripts/pipeline/` folder
- [ ] Rename and move main pipeline:
  - `01_extract_features_16f.py` → `pipeline/01_extract_features.py`
  - `02_prepare_data.py` → `pipeline/02_prepare_training_data.py`
  - `03_train_autoencoder.py` → `pipeline/03_train_model.py`
  - `04_test_inference.py` → `pipeline/04_evaluate_model.py`
  - `05_generate_detailed_plots.py` → `pipeline/05_generate_plots.py`
  - `06_visualize_detection.py` → `pipeline/06_visualize_detections.py`
- [ ] Create `scripts/utils/` folder
- [ ] Move utilities:
  - `augmentation.py` → `utils/augmentation.py`
- [ ] Create `scripts/analysis/` folder
- [ ] Move analysis scripts:
  - `compare_models.py` → `analysis/compare_models.py`
  - Others to analysis/

### Phase 5: Organize Results
- [ ] Create subdirectories in results/
- [ ] Move latest test results to `results/test_results/`
- [ ] Move visualizations to `results/visualizations/`
- [ ] Archive old results to `results/archive/`

### Phase 6: Create New Folders
- [ ] Create `config/` folder (for Step 4)
- [ ] Create `logs/` folder (for Step 3)

---

## ⚠️ Safety Measures

### Before Starting:
1. ✅ Commit current state to git
2. ✅ Create backup of entire project
3. ✅ Document which files are in use

### During Cleanup:
1. ✅ MOVE files, don't delete
2. ✅ Test after each phase
3. ✅ Update import statements
4. ✅ Update config paths

### After Cleanup:
1. ✅ Test full pipeline end-to-end
2. ✅ Verify model still loads
3. ✅ Verify inference still works

---

## 📝 Files to Update After Reorganization

### Import Statements:
- `02_prepare_training_data.py` - update augmentation import
- `03_train_model.py` - update data paths
- `04_evaluate_model.py` - update model paths

### Path References:
- All scripts referencing `data/gpjatk_*` files
- All scripts referencing `models/bilstm_*` files

---

## 🎯 Benefits After Cleanup

1. ✅ **Clear separation**: Production vs Archive
2. ✅ **Consistent naming**: No more version suffixes
3. ✅ **Logical structure**: Easy to navigate
4. ✅ **Ready for expansion**: Config, logs, docs folders prepared
5. ✅ **Professional**: Production-ready project structure
6. ✅ **Maintainable**: Clear where to add new features

---

## 📅 Execution Order

1. **Git commit current state** (backup)
2. **Phase 1**: Archive old data (safest)
3. **Phase 2**: Organize models
4. **Phase 5**: Organize results
5. **Phase 3**: Clean documentation
6. **Phase 4**: Reorganize scripts (requires updates)
7. **Phase 6**: Create new folders
8. **Test everything**
9. **Update remaining steps** (3-7) with new structure

