"""
Quick Comparison: Original vs Augmented Training Data
====================================================

This script shows the impact of data augmentation on training data.
"""

import json

print("=" * 80)
print("DATA AUGMENTATION IMPACT COMPARISON")
print("=" * 80)

# Load backup (original) summary
try:
    with open('data/gpjatk_training_data_summary.json', 'r') as f:
        current = json.load(f)
    
    print("\n📊 CURRENT DATA (With Augmentation):")
    print(f"   Augmentation: {'ENABLED' if current.get('augmentation_enabled', False) else 'DISABLED'}")
    print(f"   Augmentations per video: {current.get('num_augmentations', 0)}")
    print(f"   Total videos processed: {len(current['video_window_counts'])}")
    print(f"   Total training windows: {current['total_windows']}")
    print(f"   Train set: {current['train_size']} windows")
    print(f"   Val set: {current['val_size']} windows")
    print(f"   Test set: {current['test_size']} windows")
    
    # Calculate original (without augmentation)
    if current.get('augmentation_enabled', False):
        num_aug = current.get('num_augmentations', 0)
        original_videos = len(current['video_window_counts']) // (num_aug + 1)
        expansion_factor = num_aug + 1
        
        print(f"\n📉 ORIGINAL DATA (Without Augmentation):")
        print(f"   Original videos: {original_videos}")
        print(f"   Estimated windows: ~{current['total_windows'] // expansion_factor}")
        
        print(f"\n🚀 IMPROVEMENT:")
        print(f"   Data expansion: {expansion_factor}x")
        print(f"   Additional windows: +{current['total_windows'] - (current['total_windows'] // expansion_factor)}")
        print(f"   Benefit: Better generalization, reduced overfitting")
    else:
        print("\n⚠️  Augmentation is currently DISABLED")
        print("   Enable it in scripts/02_prepare_data.py:")
        print("   USE_AUGMENTATION = True")
    
except FileNotFoundError:
    print("❌ Training data summary not found!")
    print("   Run: python scripts/02_prepare_data.py")

print("\n" + "=" * 80)
print("📈 EXPECTED TRAINING IMPROVEMENTS:")
print("=" * 80)
print("✅ More robust model (sees variations)")
print("✅ Better generalization to unseen data")
print("✅ Less overfitting (more training samples)")
print("✅ Handles camera angle variations")
print("✅ Robust to detection noise")
print("=" * 80)
