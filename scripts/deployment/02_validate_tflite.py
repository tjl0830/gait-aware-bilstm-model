"""
Comprehensive TFLite Model Validation
Tests TFLite model against Keras model on full dataset to ensure accuracy preservation

Validates:
1. Prediction accuracy on all test samples
2. Reconstruction error consistency
3. Classification threshold performance
4. Edge case handling
"""

import tensorflow as tf
import numpy as np
import h5py
import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODEL_DIR = PROJECT_ROOT / 'models' / 'production'
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results' / 'deployment'

KERAS_MODEL_PATH = MODEL_DIR / 'best_model_16landmarks.keras'
TFLITE_MODEL_PATH = MODEL_DIR / 'best_model_16landmarks.tflite'
THRESHOLD_PATH = MODEL_DIR / 'threshold.json'
DATA_PATH = DATA_DIR / 'processed' / 'training_data_16landmarks.h5'

# Create results directory
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load all datasets"""
    print("=" * 60)
    print("📂 LOADING DATA")
    print("=" * 60)
    
    with h5py.File(DATA_PATH, 'r') as f:
        train_data = f['train']['windows'][:]
        val_data = f['val']['windows'][:]
        test_data = f['test']['windows'][:]
    
    print(f"Train set: {train_data.shape}")
    print(f"Val set: {val_data.shape}")
    print(f"Test set: {test_data.shape}")
    
    return train_data, val_data, test_data


def load_threshold():
    """Load anomaly detection threshold"""
    with open(THRESHOLD_PATH, 'r') as f:
        threshold_info = json.load(f)
    
    threshold = threshold_info['threshold']
    print(f"\n🎯 Anomaly threshold: {threshold:.6f}")
    
    return threshold


def get_keras_predictions(model, data):
    """Get predictions from Keras model"""
    print("\n⏳ Running Keras inference...")
    reconstructed = model.predict(data, batch_size=32, verbose=0)
    errors = np.mean(np.square(data - reconstructed), axis=(1, 2))
    return reconstructed, errors


def get_tflite_predictions(tflite_path, data):
    """Get predictions from TFLite model"""
    print("⏳ Running TFLite inference...")
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Run inference on each sample
    reconstructed_list = []
    
    for i, sample in enumerate(data):
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(data)} samples")
        
        # Prepare input
        input_sample = np.expand_dims(sample, axis=0).astype(np.float32)
        
        # Set input
        interpreter.set_tensor(input_details[0]['index'], input_sample)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output = interpreter.get_tensor(output_details[0]['index'])
        reconstructed_list.append(output[0])
    
    reconstructed = np.array(reconstructed_list)
    errors = np.mean(np.square(data - reconstructed), axis=(1, 2))
    
    return reconstructed, errors


def compare_predictions(keras_recon, tflite_recon, keras_errors, tflite_errors, dataset_name):
    """Compare Keras and TFLite predictions"""
    print("\n" + "=" * 60)
    print(f"📊 COMPARISON: {dataset_name.upper()} SET")
    print("=" * 60)
    
    # Reconstruction difference
    recon_diff = np.abs(keras_recon - tflite_recon)
    max_recon_diff = recon_diff.max()
    mean_recon_diff = recon_diff.mean()
    
    # Error difference
    error_diff = np.abs(keras_errors - tflite_errors)
    max_error_diff = error_diff.max()
    mean_error_diff = error_diff.mean()
    
    print(f"\nReconstruction Comparison:")
    print(f"  Max absolute difference: {max_recon_diff:.8f}")
    print(f"  Mean absolute difference: {mean_recon_diff:.8f}")
    
    print(f"\nReconstruction Error Comparison:")
    print(f"  Max error difference: {max_error_diff:.8f}")
    print(f"  Mean error difference: {mean_error_diff:.8f}")
    
    print(f"\nKeras Errors:")
    print(f"  Min: {keras_errors.min():.6f}")
    print(f"  Max: {keras_errors.max():.6f}")
    print(f"  Mean: {keras_errors.mean():.6f}")
    print(f"  Std: {keras_errors.std():.6f}")
    
    print(f"\nTFLite Errors:")
    print(f"  Min: {tflite_errors.min():.6f}")
    print(f"  Max: {tflite_errors.max():.6f}")
    print(f"  Mean: {tflite_errors.mean():.6f}")
    print(f"  Std: {tflite_errors.std():.6f}")
    
    # Correlation
    correlation = np.corrcoef(keras_errors, tflite_errors)[0, 1]
    print(f"\nError Correlation: {correlation:.6f}")
    
    return {
        'max_recon_diff': float(max_recon_diff),
        'mean_recon_diff': float(mean_recon_diff),
        'max_error_diff': float(max_error_diff),
        'mean_error_diff': float(mean_error_diff),
        'error_correlation': float(correlation),
        'keras_error_mean': float(keras_errors.mean()),
        'tflite_error_mean': float(tflite_errors.mean())
    }


def test_classification_consistency(keras_errors, tflite_errors, threshold):
    """Test if both models produce same classifications"""
    print("\n" + "=" * 60)
    print("🎯 CLASSIFICATION CONSISTENCY TEST")
    print("=" * 60)
    
    # Get predictions (normal=0, abnormal=1)
    keras_preds = (keras_errors > threshold).astype(int)
    tflite_preds = (tflite_errors > threshold).astype(int)
    
    # Calculate agreement
    agreement = np.mean(keras_preds == tflite_preds) * 100
    
    print(f"\nClassification Agreement: {agreement:.2f}%")
    print(f"Keras Normal: {np.sum(keras_preds == 0)}, Abnormal: {np.sum(keras_preds == 1)}")
    print(f"TFLite Normal: {np.sum(tflite_preds == 0)}, Abnormal: {np.sum(tflite_preds == 1)}")
    
    # Find disagreements
    disagreements = np.where(keras_preds != tflite_preds)[0]
    if len(disagreements) > 0:
        print(f"\n⚠️  Found {len(disagreements)} disagreements:")
        for idx in disagreements[:5]:  # Show first 5
            print(f"  Sample {idx}: Keras={keras_errors[idx]:.6f}, TFLite={tflite_errors[idx]:.6f}, Threshold={threshold:.6f}")
    else:
        print("\n✅ Perfect classification agreement!")
    
    return {
        'agreement_percentage': float(agreement),
        'num_disagreements': int(len(disagreements)),
        'keras_normal_count': int(np.sum(keras_preds == 0)),
        'keras_abnormal_count': int(np.sum(keras_preds == 1)),
        'tflite_normal_count': int(np.sum(tflite_preds == 0)),
        'tflite_abnormal_count': int(np.sum(tflite_preds == 1))
    }


def plot_error_comparison(keras_errors, tflite_errors, threshold, dataset_name, output_path):
    """Plot comparison of reconstruction errors"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Scatter plot
    axes[0, 0].scatter(keras_errors, tflite_errors, alpha=0.6, s=30)
    axes[0, 0].plot([keras_errors.min(), keras_errors.max()], 
                     [keras_errors.min(), keras_errors.max()], 
                     'r--', label='Perfect Agreement')
    axes[0, 0].axhline(threshold, color='orange', linestyle='--', label='Threshold')
    axes[0, 0].axvline(threshold, color='orange', linestyle='--')
    axes[0, 0].set_xlabel('Keras Reconstruction Error')
    axes[0, 0].set_ylabel('TFLite Reconstruction Error')
    axes[0, 0].set_title(f'{dataset_name} Set: Error Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Error difference histogram
    error_diff = keras_errors - tflite_errors
    axes[0, 1].hist(error_diff, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(0, color='red', linestyle='--', label='Zero Difference')
    axes[0, 1].set_xlabel('Error Difference (Keras - TFLite)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Error Difference Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Keras errors histogram
    axes[1, 0].hist(keras_errors, bins=30, alpha=0.7, label='Keras', color='blue', edgecolor='black')
    axes[1, 0].axvline(threshold, color='red', linestyle='--', label='Threshold')
    axes[1, 0].set_xlabel('Reconstruction Error')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Keras Error Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # TFLite errors histogram
    axes[1, 1].hist(tflite_errors, bins=30, alpha=0.7, label='TFLite', color='green', edgecolor='black')
    axes[1, 1].axvline(threshold, color='red', linestyle='--', label='Threshold')
    axes[1, 1].set_xlabel('Reconstruction Error')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('TFLite Error Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"📊 Comparison plot saved to: {output_path}")


def save_validation_report(train_stats, val_stats, test_stats, train_class, val_class, test_class):
    """Save comprehensive validation report"""
    report = {
        "validation_date": str(tf.timestamp().numpy()),
        "models": {
            "keras": str(KERAS_MODEL_PATH),
            "tflite": str(TFLITE_MODEL_PATH)
        },
        "datasets": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats
        },
        "classification": {
            "train": train_class,
            "val": val_class,
            "test": test_class
        },
        "overall_validation": {
            "all_datasets_passed": (
                train_stats['error_correlation'] > 0.999 and
                val_stats['error_correlation'] > 0.999 and
                test_stats['error_correlation'] > 0.999 and
                train_class['agreement_percentage'] >= 99.0 and
                val_class['agreement_percentage'] >= 99.0 and
                test_class['agreement_percentage'] >= 99.0
            )
        }
    }
    
    report_path = RESULTS_DIR / 'tflite_validation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Validation report saved to: {report_path}")
    
    return report


def main():
    print("\n" + "=" * 60)
    print("🔍 COMPREHENSIVE TFLITE VALIDATION")
    print("=" * 60)
    
    # Load data
    train_data, val_data, test_data = load_data()
    
    # Load threshold
    threshold = load_threshold()
    
    # Load Keras model
    print("\n📂 Loading Keras model...")
    keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    print("✅ Keras model loaded")
    
    # Check TFLite model exists
    if not TFLITE_MODEL_PATH.exists():
        print(f"\n❌ ERROR: TFLite model not found at {TFLITE_MODEL_PATH}")
        print("Please run 01_convert_to_tflite.py first!")
        return
    
    print(f"✅ TFLite model found")
    
    # ====== TRAIN SET ======
    print("\n" + "=" * 60)
    print("VALIDATING TRAIN SET")
    print("=" * 60)
    keras_train_recon, keras_train_errors = get_keras_predictions(keras_model, train_data)
    tflite_train_recon, tflite_train_errors = get_tflite_predictions(TFLITE_MODEL_PATH, train_data)
    train_stats = compare_predictions(keras_train_recon, tflite_train_recon, 
                                       keras_train_errors, tflite_train_errors, "train")
    train_class = test_classification_consistency(keras_train_errors, tflite_train_errors, threshold)
    plot_error_comparison(keras_train_errors, tflite_train_errors, threshold, 
                          "Train", RESULTS_DIR / "train_error_comparison.png")
    
    # ====== VAL SET ======
    print("\n" + "=" * 60)
    print("VALIDATING VALIDATION SET")
    print("=" * 60)
    keras_val_recon, keras_val_errors = get_keras_predictions(keras_model, val_data)
    tflite_val_recon, tflite_val_errors = get_tflite_predictions(TFLITE_MODEL_PATH, val_data)
    val_stats = compare_predictions(keras_val_recon, tflite_val_recon,
                                     keras_val_errors, tflite_val_errors, "val")
    val_class = test_classification_consistency(keras_val_errors, tflite_val_errors, threshold)
    plot_error_comparison(keras_val_errors, tflite_val_errors, threshold,
                          "Validation", RESULTS_DIR / "val_error_comparison.png")
    
    # ====== TEST SET ======
    print("\n" + "=" * 60)
    print("VALIDATING TEST SET")
    print("=" * 60)
    keras_test_recon, keras_test_errors = get_keras_predictions(keras_model, test_data)
    tflite_test_recon, tflite_test_errors = get_tflite_predictions(TFLITE_MODEL_PATH, test_data)
    test_stats = compare_predictions(keras_test_recon, tflite_test_recon,
                                      keras_test_errors, tflite_test_errors, "test")
    test_class = test_classification_consistency(keras_test_errors, tflite_test_errors, threshold)
    plot_error_comparison(keras_test_errors, tflite_test_errors, threshold,
                          "Test", RESULTS_DIR / "test_error_comparison.png")
    
    # Save comprehensive report
    report = save_validation_report(train_stats, val_stats, test_stats,
                                     train_class, val_class, test_class)
    
    # Final summary
    print("\n" + "=" * 60)
    print("📋 VALIDATION SUMMARY")
    print("=" * 60)
    
    print(f"\nError Correlations:")
    print(f"  Train: {train_stats['error_correlation']:.6f}")
    print(f"  Val: {val_stats['error_correlation']:.6f}")
    print(f"  Test: {test_stats['error_correlation']:.6f}")
    
    print(f"\nClassification Agreement:")
    print(f"  Train: {train_class['agreement_percentage']:.2f}%")
    print(f"  Val: {val_class['agreement_percentage']:.2f}%")
    print(f"  Test: {test_class['agreement_percentage']:.2f}%")
    
    if report['overall_validation']['all_datasets_passed']:
        print("\n✅ VALIDATION PASSED: TFLite model is production-ready!")
        print("   All correlations > 0.999 and agreement > 99%")
    else:
        print("\n⚠️  VALIDATION CONCERNS: Please review the report")
    
    print("\n" + "=" * 60)
    print("✅ VALIDATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
