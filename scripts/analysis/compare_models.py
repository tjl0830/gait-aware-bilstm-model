"""
Model Comparison: Original vs Augmented
=======================================

Compare performance between:
- OLD MODEL: Trained on 72 windows (no augmentation)
- NEW MODEL: Trained on 345 windows (with augmentation)
"""

import json
from pathlib import Path

print("=" * 80)
print("MODEL COMPARISON: ORIGINAL vs AUGMENTED")
print("=" * 80)

# Load old model summary
old_model_path = Path("models/bilstm_autoencoder_20251110_163715_summary.json")
new_model_path = Path("models/bilstm_autoencoder_20251111_221625_summary.json")

if not old_model_path.exists():
    print("\n❌ Old model summary not found!")
    print("   Looking for: models/bilstm_autoencoder_20251110_163715_summary.json")
    exit(1)

if not new_model_path.exists():
    print("\n❌ New model summary not found!")
    print("   Training may not be complete yet.")
    exit(1)

with open(old_model_path, 'r') as f:
    old_model = json.load(f)

with open(new_model_path, 'r') as f:
    new_model = json.load(f)

print("\n📊 TRAINING DATA COMPARISON")
print("=" * 80)
print(f"{'Metric':<30} {'OLD (No Aug)':<20} {'NEW (With Aug)':<20} {'Change':<15}")
print("-" * 80)

old_train = old_model['data']['train_size']
new_train = new_model['data']['train_size']
train_increase = ((new_train / old_train) - 1) * 100

old_val = old_model['data']['val_size']
new_val = new_model['data']['val_size']

old_test = old_model['data']['test_size']
new_test = new_model['data']['test_size']

print(f"{'Train Size':<30} {old_train:<20} {new_train:<20} {train_increase:>+.1f}%")
print(f"{'Val Size':<30} {old_val:<20} {new_val:<20}")
print(f"{'Test Size':<30} {old_test:<20} {new_test:<20}")

print("\n📉 TRAINING PERFORMANCE")
print("=" * 80)
print(f"{'Metric':<30} {'OLD':<20} {'NEW':<20} {'Change':<15}")
print("-" * 80)

old_epochs = old_model['training']['epochs']
new_epochs = new_model['training']['epochs']
print(f"{'Epochs Trained':<30} {old_epochs:<20} {new_epochs:<20}")

old_final_train = old_model['training']['final_train_loss']
new_final_train = new_model['training']['final_train_loss']
train_loss_change = ((new_final_train / old_final_train) - 1) * 100
print(f"{'Final Train Loss':<30} {old_final_train:<20.6f} {new_final_train:<20.6f} {train_loss_change:>+.1f}%")

old_final_val = old_model['training']['final_val_loss']
new_final_val = new_model['training']['final_val_loss']
val_loss_change = ((new_final_val / old_final_val) - 1) * 100
print(f"{'Final Val Loss':<30} {old_final_val:<20.6f} {new_final_val:<20.6f} {val_loss_change:>+.1f}%")

old_best_val = old_model['training']['best_val_loss']
new_best_val = new_model['training']['best_val_loss']
best_val_change = ((new_best_val / old_best_val) - 1) * 100
print(f"{'Best Val Loss':<30} {old_best_val:<20.6f} {new_best_val:<20.6f} {best_val_change:>+.1f}%")

print("\n🎯 THRESHOLD & ERROR ANALYSIS")
print("=" * 80)
print(f"{'Metric':<30} {'OLD':<20} {'NEW':<20} {'Change':<15}")
print("-" * 80)

old_threshold = old_model['threshold']['threshold']
new_threshold = new_model['threshold']['threshold']
threshold_change = ((new_threshold / old_threshold) - 1) * 100
print(f"{'Threshold (95th %)':<30} {old_threshold:<20.6f} {new_threshold:<20.6f} {threshold_change:>+.1f}%")

old_train_err = old_model['threshold']['train_errors_mean']
new_train_err = new_model['threshold']['train_errors_mean']
train_err_change = ((new_train_err / old_train_err) - 1) * 100
print(f"{'Train Error Mean':<30} {old_train_err:<20.6f} {new_train_err:<20.6f} {train_err_change:>+.1f}%")

old_val_err = old_model['threshold']['val_errors_mean']
new_val_err = new_model['threshold']['val_errors_mean']
val_err_change = ((new_val_err / old_val_err) - 1) * 100
print(f"{'Val Error Mean':<30} {old_val_err:<20.6f} {new_val_err:<20.6f} {val_err_change:>+.1f}%")

old_test_err = old_model['threshold']['test_errors_mean']
new_test_err = new_model['threshold']['test_errors_mean']
test_err_change = ((new_test_err / old_test_err) - 1) * 100
print(f"{'Test Error Mean':<30} {old_test_err:<20.6f} {new_test_err:<20.6f} {test_err_change:>+.1f}%")

# Test set normal rate
old_normal_rate = old_model['threshold']['test_normal_rate']
new_normal_rate = new_model['threshold']['test_normal_rate']
print(f"{'Test Normal Rate':<30} {old_normal_rate:<20.1f}% {new_normal_rate:<20.1f}%")

print("\n💡 ANALYSIS")
print("=" * 80)

if new_best_val < old_best_val:
    print("✅ IMPROVEMENT: New model has LOWER validation loss (better)")
    improvement = (1 - new_best_val / old_best_val) * 100
    print(f"   Validation loss improved by {improvement:.1f}%")
else:
    print("⚠️  WARNING: New model has HIGHER validation loss")
    degradation = (new_best_val / old_best_val - 1) * 100
    print(f"   Validation loss increased by {degradation:.1f}%")

if new_test_err < old_test_err:
    print("✅ IMPROVEMENT: New model has LOWER test error (better)")
    improvement = (1 - new_test_err / old_test_err) * 100
    print(f"   Test error improved by {improvement:.1f}%")
else:
    print("⚠️  CAUTION: New model has HIGHER test error")
    degradation = (new_test_err / old_test_err - 1) * 100
    print(f"   Test error increased by {degradation:.1f}%")

print("\n🔍 KEY OBSERVATIONS:")
print(f"1. Training data increased by {train_increase:.0f}% (augmentation working)")
print(f"2. Model trained for {new_epochs} epochs (early stopped at best performance)")
print(f"3. Threshold is now {new_threshold:.4f} (vs {old_threshold:.4f} before)")
print(f"4. Test normal rate: {new_normal_rate:.1f}% (all test data is normal gait)")

print("\n📋 NEXT STEP:")
print("=" * 80)
print("Test on ABNORMAL gait videos to compare detection accuracy:")
print("   python scripts/04_test_inference.py")
print("\nThis will show if augmentation improves abnormal gait detection!")
print("=" * 80)
