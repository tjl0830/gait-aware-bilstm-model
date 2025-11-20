"""
Cleanup Script - Remove All Generated Files Before Retraining
==============================================================

This script removes all generated files to ensure a clean start:
- Raw features (data/raw/)
- Processed training data (data/processed/)
- All model files (models/)
- Old results (results/)
- Logs

Run this before executing the pipeline from scratch.
"""

import os
import shutil
from pathlib import Path

def clean_directory(path, description):
    """Remove all files in a directory but keep the directory"""
    path = Path(path)
    if path.exists():
        print(f"\n🗑️  Cleaning {description}: {path}")
        if path.is_dir():
            file_count = 0
            for item in path.iterdir():
                if item.is_file():
                    print(f"   - Removing: {item.name}")
                    item.unlink()
                    file_count += 1
                elif item.is_dir() and item.name != '.gitkeep':
                    print(f"   - Removing folder: {item.name}/")
                    shutil.rmtree(item)
                    file_count += 1
            print(f"   ✅ Removed {file_count} items")
        else:
            print(f"   ⚠️  Not a directory, skipping")
    else:
        print(f"\n✅ {description} doesn't exist: {path}")

def main():
    print("=" * 70)
    print("🧹 CLEANUP SCRIPT - REMOVE ALL GENERATED FILES")
    print("=" * 70)
    print("\nThis will remove:")
    print("  - data/raw/ (extracted features)")
    print("  - data/processed/ (training data)")
    print("  - models/ (trained models)")
    print("  - results/ (test results)")
    print("  - logs/ (training logs)")
    
    response = input("\n⚠️  Are you sure you want to continue? (yes/no): ")
    if response.lower() != 'yes':
        print("\n❌ Cleanup cancelled.")
        return
    
    print("\n" + "=" * 70)
    print("Starting cleanup...")
    print("=" * 70)
    
    # Clean data directories
    clean_directory("data/raw", "Raw features")
    clean_directory("data/processed", "Processed training data")
    
    # Clean models (but keep production folder structure)
    models_path = Path("models")
    if models_path.exists():
        print(f"\n🗑️  Cleaning models: {models_path}")
        for item in models_path.rglob('*'):
            if item.is_file() and item.suffix in ['.keras', '.h5', '.json', '.png']:
                print(f"   - Removing: {item.relative_to(models_path)}")
                item.unlink()
        print(f"   ✅ Model files removed (kept folder structure)")
    
    # Clean results
    clean_directory("results/test_results", "Test results")
    clean_directory("results/visualizations", "Visualizations")
    clean_directory("results/validation", "Validation results")
    clean_directory("results/explainability", "Explainability results")
    clean_directory("results/deployment", "Deployment results")
    
    # Remove top-level result files
    results_path = Path("results")
    if results_path.exists():
        for item in results_path.iterdir():
            if item.is_file():
                print(f"   - Removing: {item.name}")
                item.unlink()
    
    # Clean logs
    clean_directory("logs", "Training logs")
    
    print("\n" + "=" * 70)
    print("✅ CLEANUP COMPLETE!")
    print("=" * 70)
    print("\n📋 Directories cleaned:")
    print("   ✅ data/raw/")
    print("   ✅ data/processed/")
    print("   ✅ models/")
    print("   ✅ results/")
    print("   ✅ logs/")
    
    print("\n🚀 Ready to run pipeline from scratch:")
    print("   1. python scripts/pipeline/01_extract_features.py")
    print("   2. python scripts/pipeline/02_prepare_training_data.py")
    print("   3. python scripts/pipeline/03_train_model.py")
    print("   4. python scripts/pipeline/04_validate_with_kfold.py")
    print("   5. python scripts/pipeline/05_test_model.py")

if __name__ == '__main__':
    main()
