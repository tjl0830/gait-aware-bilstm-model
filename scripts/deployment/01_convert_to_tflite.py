"""
Convert Keras BiLSTM Autoencoder to TensorFlow Lite Format
Carefully converts the trained model while preserving input/output specifications

Input: models/production/best_model_16landmarks.keras
Output: models/production/best_model_16landmarks.tflite
"""

import tensorflow as tf
import numpy as np
import json
from pathlib import Path
import h5py

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODEL_DIR = PROJECT_ROOT / 'models' / 'production'
DATA_DIR = PROJECT_ROOT / 'data'

KERAS_MODEL_PATH = MODEL_DIR / 'best_model_16landmarks.keras'
TFLITE_MODEL_PATH = MODEL_DIR / 'best_model_16landmarks.tflite'
MODEL_SUMMARY_PATH = MODEL_DIR / 'model_summary.json'
DATA_PATH = DATA_DIR / 'processed' / 'training_data_16landmarks.h5'


def load_model_specs():
    """Load model specifications from summary JSON"""
    with open(MODEL_SUMMARY_PATH, 'r') as f:
        specs = json.load(f)
    
    print("=" * 60)
    print("📋 MODEL SPECIFICATIONS")
    print("=" * 60)
    print(f"Sequence Length: {specs['architecture']['sequence_length']}")
    print(f"Number of Features: {specs['architecture']['num_features']}")
    print(f"Latent Dimension: {specs['architecture']['latent_dim']}")
    print(f"Input Shape: (batch, {specs['architecture']['sequence_length']}, {specs['architecture']['num_features']})")
    print(f"Output Shape: (batch, {specs['architecture']['sequence_length']}, {specs['architecture']['num_features']})")
    print("=" * 60)
    
    return specs


def load_test_sample():
    """Load a single test sample for validation"""
    with h5py.File(DATA_PATH, 'r') as f:
        test_data = f['test']['windows'][:]
    
    # Take first sample
    sample = test_data[0:1]  # Shape: (1, 60, 16)
    
    print(f"\n✅ Loaded test sample: {sample.shape}")
    print(f"   Min value: {sample.min():.6f}")
    print(f"   Max value: {sample.max():.6f}")
    print(f"   Mean: {sample.mean():.6f}")
    print(f"   Std: {sample.std():.6f}")
    
    return sample


def test_keras_model(model, sample):
    """Test Keras model on sample"""
    print("\n" + "=" * 60)
    print("🔍 TESTING KERAS MODEL")
    print("=" * 60)
    
    # Get prediction
    keras_output = model.predict(sample, verbose=0)
    
    # Calculate reconstruction error
    mse = np.mean(np.square(sample - keras_output))
    mae = np.mean(np.abs(sample - keras_output))
    
    print(f"✅ Keras Model Prediction Shape: {keras_output.shape}")
    print(f"   Output Min: {keras_output.min():.6f}")
    print(f"   Output Max: {keras_output.max():.6f}")
    print(f"   Output Mean: {keras_output.mean():.6f}")
    print(f"   Output Std: {keras_output.std():.6f}")
    print(f"\n   Reconstruction MSE: {mse:.6f}")
    print(f"   Reconstruction MAE: {mae:.6f}")
    
    return keras_output, mse, mae


def convert_to_tflite(model, specs):
    """
    Convert Keras model to TensorFlow Lite with careful validation
    
    Args:
        model: Loaded Keras model
        specs: Model specifications dict
    
    Returns:
        tflite_model: Converted TFLite model (bytes)
    """
    print("\n" + "=" * 60)
    print("🔄 CONVERTING TO TENSORFLOW LITE")
    print("=" * 60)
    
    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # CRITICAL: BiLSTM models need TensorFlow ops support
    # This is required because LSTM operations use TensorList which needs special handling
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,  # Standard TFLite ops
        tf.lite.OpsSet.SELECT_TF_OPS      # Enable TensorFlow ops (needed for LSTM)
    ]
    converter._experimental_lower_tensor_list_ops = False
    
    print("⚠️  Note: Model will use SELECT_TF_OPS (required for BiLSTM)")
    print("   This means TensorFlow Lite Flex delegate is needed for inference")
    
    # No quantization to preserve accuracy
    converter.optimizations = []
    
    # Convert
    print("⏳ Converting... (this may take a moment)")
    tflite_model = converter.convert()
    
    # Get model size
    model_size_kb = len(tflite_model) / 1024
    print(f"✅ Conversion successful!")
    print(f"   TFLite model size: {model_size_kb:.2f} KB")
    
    return tflite_model


def test_tflite_model(tflite_model_bytes, sample):
    """Test TFLite model on sample"""
    print("\n" + "=" * 60)
    print("🔍 TESTING TFLITE MODEL")
    print("=" * 60)
    
    # Create interpreter
    interpreter = tf.lite.Interpreter(model_content=tflite_model_bytes)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Input details:")
    print(f"   Name: {input_details[0]['name']}")
    print(f"   Shape: {input_details[0]['shape']}")
    print(f"   Dtype: {input_details[0]['dtype']}")
    
    print(f"Output details:")
    print(f"   Name: {output_details[0]['name']}")
    print(f"   Shape: {output_details[0]['shape']}")
    print(f"   Dtype: {output_details[0]['dtype']}")
    
    # Ensure input is float32
    sample_float32 = sample.astype(np.float32)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], sample_float32)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    tflite_output = interpreter.get_tensor(output_details[0]['index'])
    
    # Calculate reconstruction error
    mse = np.mean(np.square(sample - tflite_output))
    mae = np.mean(np.abs(sample - tflite_output))
    
    print(f"\n✅ TFLite Model Prediction Shape: {tflite_output.shape}")
    print(f"   Output Min: {tflite_output.min():.6f}")
    print(f"   Output Max: {tflite_output.max():.6f}")
    print(f"   Output Mean: {tflite_output.mean():.6f}")
    print(f"   Output Std: {tflite_output.std():.6f}")
    print(f"\n   Reconstruction MSE: {mse:.6f}")
    print(f"   Reconstruction MAE: {mae:.6f}")
    
    return tflite_output, mse, mae


def compare_outputs(keras_output, tflite_output, keras_mse, tflite_mse):
    """Compare Keras and TFLite outputs"""
    print("\n" + "=" * 60)
    print("📊 COMPARISON: KERAS vs TFLITE")
    print("=" * 60)
    
    # Calculate difference
    absolute_diff = np.abs(keras_output - tflite_output)
    max_diff = absolute_diff.max()
    mean_diff = absolute_diff.mean()
    
    print(f"Maximum absolute difference: {max_diff:.8f}")
    print(f"Mean absolute difference: {mean_diff:.8f}")
    print(f"\nReconstruction MSE difference: {abs(keras_mse - tflite_mse):.8f}")
    print(f"   Keras MSE: {keras_mse:.6f}")
    print(f"   TFLite MSE: {tflite_mse:.6f}")
    
    # Check if outputs are close enough
    tolerance = 1e-5  # Very strict tolerance
    if max_diff < tolerance:
        print(f"\n✅ VALIDATION PASSED: Outputs match within tolerance ({tolerance})")
        return True
    else:
        print(f"\n⚠️  WARNING: Outputs differ by {max_diff:.8f} (tolerance: {tolerance})")
        print(f"   This may affect inference accuracy!")
        return False


def save_tflite_model(tflite_model_bytes):
    """Save TFLite model to file"""
    print("\n" + "=" * 60)
    print("💾 SAVING TFLITE MODEL")
    print("=" * 60)
    
    with open(TFLITE_MODEL_PATH, 'wb') as f:
        f.write(tflite_model_bytes)
    
    print(f"✅ TFLite model saved to: {TFLITE_MODEL_PATH}")
    print(f"   File size: {TFLITE_MODEL_PATH.stat().st_size / 1024:.2f} KB")


def save_conversion_report(specs, keras_mse, tflite_mse, max_diff, validation_passed):
    """Save conversion report for documentation"""
    report = {
        "conversion_date": tf.timestamp().numpy(),
        "keras_model": str(KERAS_MODEL_PATH),
        "tflite_model": str(TFLITE_MODEL_PATH),
        "model_specs": {
            "sequence_length": specs['architecture']['sequence_length'],
            "num_features": specs['architecture']['num_features'],
            "latent_dim": specs['architecture']['latent_dim']
        },
        "validation": {
            "keras_mse": float(keras_mse),
            "tflite_mse": float(tflite_mse),
            "mse_difference": float(abs(keras_mse - tflite_mse)),
            "max_output_difference": float(max_diff),
            "validation_passed": validation_passed
        },
        "model_size_kb": TFLITE_MODEL_PATH.stat().st_size / 1024
    }
    
    report_path = MODEL_DIR / 'tflite_conversion_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"📄 Conversion report saved to: {report_path}")


def main():
    print("\n" + "=" * 60)
    print("🚀 KERAS TO TENSORFLOW LITE CONVERSION")
    print("=" * 60)
    
    # Load model specifications
    specs = load_model_specs()
    
    # Load Keras model
    print(f"\n📂 Loading Keras model from: {KERAS_MODEL_PATH}")
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    print(f"✅ Keras model loaded successfully")
    
    # Load test sample
    sample = load_test_sample()
    
    # Test Keras model
    keras_output, keras_mse, keras_mae = test_keras_model(model, sample)
    
    # Convert to TFLite
    tflite_model_bytes = convert_to_tflite(model, specs)
    
    # Test TFLite model
    tflite_output, tflite_mse, tflite_mae = test_tflite_model(tflite_model_bytes, sample)
    
    # Compare outputs
    validation_passed = compare_outputs(
        keras_output, 
        tflite_output, 
        keras_mse, 
        tflite_mse
    )
    
    # Save TFLite model
    save_tflite_model(tflite_model_bytes)
    
    # Save conversion report
    max_diff = np.abs(keras_output - tflite_output).max()
    save_conversion_report(specs, keras_mse, tflite_mse, max_diff, validation_passed)
    
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE")
    print("=" * 60)
    print(f"\nNext step: Run 02_validate_tflite.py to test on full dataset")


if __name__ == "__main__":
    main()
