"""
Data Validation Script - Verify Augmented Training Data
=======================================================

This script thoroughly validates the augmented training data to ensure:
1. Data shape is correct
2. Augmentation was applied properly
3. Features are in valid ranges
4. No data corruption
5. Train/val/test splits are correct

Author: GaitAware Team
Date: November 11, 2025
"""

import h5py
import numpy as np
import json
from pathlib import Path

def validate_training_data(data_file='data/gpjatk_training_data.h5'):
    """
    Comprehensive validation of training data.
    """
    print("=" * 80)
    print("VALIDATING AUGMENTED TRAINING DATA")
    print("=" * 80)
    
    if not Path(data_file).exists():
        print(f"❌ ERROR: File not found: {data_file}")
        return False
    
    issues_found = []
    warnings = []
    
    with h5py.File(data_file, 'r') as f:
        print("\n📁 FILE STRUCTURE:")
        print(f"   Groups: {list(f.keys())}")
        
        # Check metadata
        print("\n📊 METADATA:")
        window_size = f.attrs['window_size']
        num_features = f.attrs['num_features']
        augmentation_enabled = f.attrs.get('augmentation_enabled', False)
        num_augmentations = f.attrs.get('num_augmentations', 0)
        
        print(f"   Window size: {window_size}")
        print(f"   Features: {num_features}")
        print(f"   Feature names: {f.attrs['feature_names']}")
        print(f"   Augmentation: {'ENABLED' if augmentation_enabled else 'DISABLED'}")
        if augmentation_enabled:
            print(f"   Augmentations per video: {num_augmentations}")
        
        # Load datasets
        train_windows = f['train/windows'][:]
        val_windows = f['val/windows'][:]
        test_windows = f['test/windows'][:]
        
        train_names = f['train/video_names'][:]
        val_names = f['val/video_names'][:]
        test_names = f['test/video_names'][:]
        
        print("\n📈 DATASET SIZES:")
        print(f"   Train: {train_windows.shape} - {len(train_names)} names")
        print(f"   Val:   {val_windows.shape} - {len(val_names)} names")
        print(f"   Test:  {test_windows.shape} - {len(test_names)} names")
        print(f"   Total: {len(train_windows) + len(val_windows) + len(test_windows)} windows")
        
        # Validation 1: Shape correctness
        print("\n✓ VALIDATION 1: Shape Correctness")
        expected_shape = (window_size, num_features)
        
        if train_windows.shape[1:] == expected_shape:
            print(f"   ✅ Train shape correct: (n, {window_size}, {num_features})")
        else:
            issues_found.append(f"Train shape incorrect: {train_windows.shape}")
            print(f"   ❌ Train shape: {train_windows.shape[1:]} (expected {expected_shape})")
        
        if val_windows.shape[1:] == expected_shape:
            print(f"   ✅ Val shape correct: (n, {window_size}, {num_features})")
        else:
            issues_found.append(f"Val shape incorrect: {val_windows.shape}")
            print(f"   ❌ Val shape: {val_windows.shape[1:]} (expected {expected_shape})")
        
        if test_windows.shape[1:] == expected_shape:
            print(f"   ✅ Test shape correct: (n, {window_size}, {num_features})")
        else:
            issues_found.append(f"Test shape incorrect: {test_windows.shape}")
            print(f"   ❌ Test shape: {test_windows.shape[1:]} (expected {expected_shape})")
        
        # Validation 2: Feature value ranges
        print("\n✓ VALIDATION 2: Feature Value Ranges")
        all_data = np.concatenate([train_windows, val_windows, test_windows], axis=0)
        
        print(f"   Min value: {np.min(all_data):.6f}")
        print(f"   Max value: {np.max(all_data):.6f}")
        print(f"   Mean value: {np.mean(all_data):.6f}")
        print(f"   Std value: {np.std(all_data):.6f}")
        
        # Check for NaN or Inf
        if np.any(np.isnan(all_data)):
            issues_found.append("NaN values detected in data!")
            print(f"   ❌ NaN values found: {np.sum(np.isnan(all_data))}")
        else:
            print("   ✅ No NaN values")
        
        if np.any(np.isinf(all_data)):
            issues_found.append("Inf values detected in data!")
            print(f"   ❌ Inf values found: {np.sum(np.isinf(all_data))}")
        else:
            print("   ✅ No Inf values")
        
        # Note: After normalization, data won't be in [0,1] range
        # It will be centered around 0 with std ~1
        if np.abs(np.mean(all_data)) < 0.1:
            print("   ✅ Data appears normalized (mean near 0)")
        else:
            warnings.append(f"Data mean is {np.mean(all_data):.6f}, expected near 0")
            print(f"   ⚠️  Data mean: {np.mean(all_data):.6f} (expected near 0 for normalized data)")
        
        # Validation 3: Augmentation verification
        if augmentation_enabled:
            print("\n✓ VALIDATION 3: Augmentation Verification")
            
            # Decode video names
            train_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in train_names]
            val_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in val_names]
            test_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in test_names]
            
            all_names = train_names_decoded + val_names_decoded + test_names_decoded
            
            # Count original vs augmented
            original_count = sum(1 for name in all_names if '_aug' not in name)
            augmented_count = sum(1 for name in all_names if '_aug' in name)
            
            print(f"   Original windows: {original_count}")
            print(f"   Augmented windows: {augmented_count}")
            
            expected_ratio = num_augmentations + 1  # 1 original + N augmented
            actual_ratio = (original_count + augmented_count) / max(original_count, 1)
            
            print(f"   Expected expansion: {expected_ratio}x")
            print(f"   Actual expansion: {actual_ratio:.1f}x")
            
            if abs(actual_ratio - expected_ratio) < 0.5:
                print("   ✅ Augmentation ratio correct")
            else:
                warnings.append(f"Augmentation ratio seems off: {actual_ratio:.1f}x vs expected {expected_ratio}x")
                print(f"   ⚠️  Augmentation ratio: {actual_ratio:.1f}x (expected {expected_ratio}x)")
            
            # Sample some augmented names
            aug_names = [name for name in all_names if '_aug' in name][:5]
            if aug_names:
                print(f"   Sample augmented names:")
                for name in aug_names:
                    print(f"      - {name}")
        
        # Validation 4: No data leakage
        print("\n✓ VALIDATION 4: Data Leakage Check")
        
        train_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in train_names]
        val_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in val_names]
        test_names_decoded = [name.decode('utf-8') if isinstance(name, bytes) else name for name in test_names]
        
        # Check for duplicates across sets
        train_set = set(train_names_decoded)
        val_set = set(val_names_decoded)
        test_set = set(test_names_decoded)
        
        train_val_overlap = train_set & val_set
        train_test_overlap = train_set & test_set
        val_test_overlap = val_set & test_set
        
        if len(train_val_overlap) > 0:
            issues_found.append(f"Data leakage: {len(train_val_overlap)} windows in both train and val")
            print(f"   ❌ Train-Val overlap: {len(train_val_overlap)} windows")
        else:
            print("   ✅ No train-val overlap")
        
        if len(train_test_overlap) > 0:
            issues_found.append(f"Data leakage: {len(train_test_overlap)} windows in both train and test")
            print(f"   ❌ Train-Test overlap: {len(train_test_overlap)} windows")
        else:
            print("   ✅ No train-test overlap")
        
        if len(val_test_overlap) > 0:
            issues_found.append(f"Data leakage: {len(val_test_overlap)} windows in both val and test")
            print(f"   ❌ Val-Test overlap: {len(val_test_overlap)} windows")
        else:
            print("   ✅ No val-test overlap")
        
        # Validation 5: Distribution analysis
        print("\n✓ VALIDATION 5: Distribution Analysis")
        
        print(f"   Train set statistics:")
        print(f"      Mean: {np.mean(train_windows):.6f}")
        print(f"      Std:  {np.std(train_windows):.6f}")
        print(f"      Min:  {np.min(train_windows):.6f}")
        print(f"      Max:  {np.max(train_windows):.6f}")
        
        print(f"   Val set statistics:")
        print(f"      Mean: {np.mean(val_windows):.6f}")
        print(f"      Std:  {np.std(val_windows):.6f}")
        
        print(f"   Test set statistics:")
        print(f"      Mean: {np.mean(test_windows):.6f}")
        print(f"      Std:  {np.std(test_windows):.6f}")
        
        # Check if distributions are similar
        mean_diff_val = abs(np.mean(train_windows) - np.mean(val_windows))
        mean_diff_test = abs(np.mean(train_windows) - np.mean(test_windows))
        
        if mean_diff_val < 0.5 and mean_diff_test < 0.5:
            print("   ✅ Train/Val/Test distributions are similar")
        else:
            warnings.append(f"Train/Val/Test distributions differ significantly")
            print(f"   ⚠️  Distributions differ (train-val: {mean_diff_val:.3f}, train-test: {mean_diff_test:.3f})")
    
    # Final summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    if len(issues_found) == 0:
        print("✅ ALL VALIDATIONS PASSED!")
        if len(warnings) > 0:
            print(f"\n⚠️  {len(warnings)} warnings found:")
            for warning in warnings:
                print(f"   - {warning}")
        else:
            print("✅ No warnings")
        print("\n🎉 Data is ready for training!")
        return True
    else:
        print(f"❌ {len(issues_found)} CRITICAL ISSUES FOUND:")
        for issue in issues_found:
            print(f"   - {issue}")
        if len(warnings) > 0:
            print(f"\n⚠️  {len(warnings)} warnings:")
            for warning in warnings:
                print(f"   - {warning}")
        print("\n⚠️  Please fix issues before training!")
        return False


if __name__ == "__main__":
    success = validate_training_data()
    
    if success:
        print("\n" + "=" * 80)
        print("NEXT STEPS:")
        print("=" * 80)
        print("1. Train model with augmented data:")
        print("   python scripts/03_train_autoencoder.py")
        print("\n2. Compare with old model performance")
        print("\n3. Test on abnormal videos:")
        print("   python scripts/04_test_inference.py")
        print("=" * 80)
