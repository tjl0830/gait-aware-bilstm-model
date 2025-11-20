"""
Pre-Flight Verification Script
===============================

Checks all configurations before running the pipeline to ensure:
- All paths are correct
- Scripts are configured for 16 features
- Dependencies are installed
- Input data exists

Run this BEFORE executing the pipeline.
"""

import sys
import os
from pathlib import Path

def check_mark(condition):
    return "✅" if condition else "❌"

def main():
    print("=" * 70)
    print("🔍 PRE-FLIGHT VERIFICATION")
    print("=" * 70)
    
    all_checks_passed = True
    
    # Check 1: Input folder exists
    print("\n📂 Checking input data...")
    input_folder = Path("GPJATK-left-to-right")
    if input_folder.exists():
        video_files = list(input_folder.glob("*.avi"))
        print(f"   {check_mark(True)} Input folder exists: {input_folder}")
        print(f"   {check_mark(len(video_files) > 0)} Found {len(video_files)} video files")
        if len(video_files) == 0:
            print(f"      ⚠️  No .avi files found!")
            all_checks_passed = False
    else:
        print(f"   {check_mark(False)} Input folder NOT found: {input_folder}")
        all_checks_passed = False
    
    # Check 2: Output directories
    print("\n📁 Checking output directories...")
    required_dirs = [
        "data",
        "data/raw",
        "data/processed",
        "models",
        "models/production",
        "results"
    ]
    for dir_path in required_dirs:
        path = Path(dir_path)
        exists = path.exists()
        print(f"   {check_mark(exists)} {dir_path}/")
        if not exists:
            print(f"      → Will be created automatically")
    
    # Check 3: Python dependencies
    print("\n📦 Checking Python dependencies...")
    required_packages = [
        "tensorflow",
        "numpy",
        "cv2",
        "mediapipe",
        "h5py",
        "sklearn",
        "matplotlib",
        "seaborn"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == "cv2":
                __import__("cv2")
            else:
                __import__(package)
            print(f"   {check_mark(True)} {package}")
        except ImportError:
            print(f"   {check_mark(False)} {package} - NOT INSTALLED")
            missing_packages.append(package if package != "cv2" else "opencv-python")
            all_checks_passed = False
    
    if missing_packages:
        print(f"\n   ⚠️  Install missing packages:")
        print(f"      pip install {' '.join(missing_packages)}")
    
    # Check 4: TensorFlow/Keras version
    print("\n🔧 Checking TensorFlow/Keras version...")
    try:
        import tensorflow as tf
        tf_version = tf.__version__
        keras_version = tf.keras.__version__
        print(f"   ✅ TensorFlow: {tf_version}")
        print(f"   ✅ Keras: {keras_version}")
        
        # Check if Keras 3.x
        keras_major = int(keras_version.split('.')[0])
        if keras_major >= 3:
            print(f"   ℹ️  Using Keras 3.x - model will be saved as .h5 for TFjs")
    except Exception as e:
        print(f"   ❌ Error checking versions: {e}")
        all_checks_passed = False
    
    # Check 5: Script configurations
    print("\n⚙️  Checking script configurations...")
    
    # Check 01_extract_features.py
    try:
        with open("scripts/pipeline/01_extract_features.py", 'r', encoding='utf-8') as f:
            content = f.read()
            has_16_features = 'features_16landmarks' in content
            has_8_landmarks = '8 landmarks' in content.lower() or '8 Landmarks' in content
            print(f"   {check_mark(has_16_features and has_8_landmarks)} 01_extract_features.py (16 features, 8 landmarks)")
    except Exception as e:
        print(f"   ❌ Error reading 01_extract_features.py: {e}")
        all_checks_passed = False
    
    # Check 02_prepare_training_data.py
    try:
        with open("scripts/pipeline/02_prepare_training_data.py", 'r', encoding='utf-8') as f:
            content = f.read()
            has_dynamic_features = 'num_features = features.shape[1]' in content
            has_16_input = 'features_16landmarks' in content
            print(f"   {check_mark(has_dynamic_features and has_16_input)} 02_prepare_training_data.py (dynamic features)")
    except Exception as e:
        print(f"   ❌ Error reading 02_prepare_training_data.py: {e}")
        all_checks_passed = False
    
    # Check 03_train_model.py
    try:
        with open("scripts/pipeline/03_train_model.py", 'r', encoding='utf-8') as f:
            content = f.read()
            saves_h5 = "save_format='h5'" in content
            has_16_input = 'training_data_16landmarks' in content
            num_features_dynamic = 'num_features = f.attrs' in content
            print(f"   {check_mark(saves_h5 and has_16_input and num_features_dynamic)} 03_train_model.py (saves .h5, 16 features)")
    except Exception as e:
        print(f"   ❌ Error reading 03_train_model.py: {e}")
        all_checks_passed = False
    
    # Check 6: Data pipeline flow
    print("\n🔄 Checking data pipeline flow...")
    pipeline_steps = [
        ("01_extract_features.py", "data/raw/features_16landmarks.h5"),
        ("02_prepare_training_data.py", "data/processed/training_data_16landmarks.h5"),
        ("03_train_model.py", "models/bilstm_autoencoder_*_final.h5")
    ]
    
    for script, output in pipeline_steps:
        script_path = Path(f"scripts/pipeline/{script}")
        exists = script_path.exists()
        print(f"   {check_mark(exists)} {script} → {output}")
    
    # Summary
    print("\n" + "=" * 70)
    if all_checks_passed:
        print("✅ ALL CHECKS PASSED!")
        print("=" * 70)
        print("\n🚀 Ready to run pipeline:")
        print("   1. python scripts/cleanup.py  (optional - clean old data)")
        print("   2. python scripts/pipeline/01_extract_features.py")
        print("   3. python scripts/pipeline/02_prepare_training_data.py")
        print("   4. python scripts/pipeline/03_train_model.py")
        print("\n💡 The .h5 model file can be directly converted to TensorFlow.js!")
    else:
        print("❌ SOME CHECKS FAILED!")
        print("=" * 70)
        print("\n⚠️  Please fix the issues above before running the pipeline.")
    
    return 0 if all_checks_passed else 1

if __name__ == '__main__':
    sys.exit(main())
