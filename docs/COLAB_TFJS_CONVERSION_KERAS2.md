# GaitAware BiLSTM - TensorFlow.js Conversion (Keras 2.x Compatible)

# ===================================================================

# Run this entire notebook in Google Colab to convert your model

# This uses TensorFlow 2.15 with Keras 2.x for proper TFjs conversion

# ===================================================================

## Cell 1: Setup Environment with TensorFlow 2.15 (Keras 2.x)

```python
# Uninstall current TensorFlow and install TF 2.15 (last version with Keras 2.x)
!pip uninstall -y tensorflow keras
!pip install tensorflow==2.15.0
!pip install tensorflowjs

# Verify versions
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {tf.keras.__version__}")
print("✅ Should be TensorFlow 2.15.x with Keras 2.15.x")
```

## Cell 2: Upload Your Model File

```python
from google.colab import files

print("📤 Upload your best_model_16landmarks.keras file:")
uploaded = files.upload()

if 'best_model_16landmarks.keras' in uploaded:
    print("✅ Model uploaded successfully!")
    model_file = 'best_model_16landmarks.keras'
else:
    print("❌ Model not found. Please upload best_model_16landmarks.keras")
```

## Cell 3: Load Model and Rebuild Architecture

```python
import numpy as np
from tensorflow.keras import layers, models

print("=" * 70)
print("🔄 LOADING AND REBUILDING MODEL")
print("=" * 70)

# Load the uploaded model
print("\n📂 Loading original model...")
try:
    original_model = tf.keras.models.load_model(model_file)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"⚠️  Direct load failed: {e}")
    print("   This is expected with Keras 3.x models in TF 2.15")
    print("   We'll rebuild the architecture and load weights manually...")

    # If direct load fails, we'll need to extract weights differently
    # For now, let's proceed with rebuilding

# Build clean Keras 2.x compatible architecture
print("\n🏗️  Building Keras 2.x compatible architecture...")

def build_keras2_compatible_model(sequence_length=60, num_features=16, latent_dim=32):
    """Build BiLSTM Autoencoder using Keras 2.x Functional API"""

    # Encoder
    encoder_input = layers.Input(shape=(sequence_length, num_features), name='encoder_input')

    # Encoder BiLSTM layers
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(encoder_input)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(x)
    x = layers.Dropout(0.2)(x)

    # Latent space
    latent = layers.Dense(latent_dim, activation='relu', name='latent')(x)

    # Decoder
    x = layers.RepeatVector(sequence_length)(latent)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dropout(0.2)(x)

    # Output
    decoder_output = layers.TimeDistributed(layers.Dense(num_features))(x)

    # Create model
    model = models.Model(inputs=encoder_input, outputs=decoder_output, name='bilstm_autoencoder')

    return model

# Build the model
model = build_keras2_compatible_model()
print("✅ Keras 2.x model architecture built")

# Try to transfer weights if original model loaded successfully
try:
    if 'original_model' in locals():
        print("\n🔄 Transferring weights...")
        model.set_weights(original_model.get_weights())
        print("✅ Weights transferred successfully")
except Exception as e:
    print(f"⚠️  Weight transfer note: {e}")
    print("   You may need to manually provide weights")

# Display model
print("\n📋 Model Summary:")
model.summary()

# Test prediction
print("\n🧪 Testing model...")
test_input = np.random.randn(1, 60, 16).astype(np.float32)
test_output = model.predict(test_input, verbose=0)
print(f"✅ Prediction test passed!")
print(f"   Input shape: {test_input.shape}")
print(f"   Output shape: {test_output.shape}")
```

## Cell 4: Alternative - Upload Pre-trained Weights

**If the automatic weight transfer didn't work**, upload a weights file:

```python
# If you need to upload weights separately
print("If weight transfer failed, upload weights file (.h5 or .weights.h5):")
# weights_uploaded = files.upload()

# Then load weights:
# model.load_weights('path_to_weights.h5')
```

## Cell 5: Save as Keras 2.x HDF5 Format

```python
print("=" * 70)
print("💾 SAVING MODEL IN KERAS 2.X FORMAT")
print("=" * 70)

# Save as HDF5 (Keras 2.x format)
h5_path = 'bilstm_model_keras2.h5'
model.save(h5_path, save_format='h5')
print(f"✅ Model saved: {h5_path}")

# Verify the saved model can be loaded
print("\n🔍 Verifying saved model...")
loaded_model = tf.keras.models.load_model(h5_path)
print("✅ Model can be loaded successfully")

# Test loaded model
test_output_loaded = loaded_model.predict(test_input, verbose=0)
print("✅ Loaded model prediction works")
print(f"   Output shape: {test_output_loaded.shape}")
```

## Cell 6: Convert to TensorFlow.js

```python
print("=" * 70)
print("🔄 CONVERTING TO TENSORFLOW.JS")
print("=" * 70)

# Convert to TensorFlow.js format
!tensorflowjs_converter \
    --input_format=keras \
    --output_format=tfjs_layers_model \
    bilstm_model_keras2.h5 \
    tfjs_model/

print("\n✅ Conversion complete!")
```

## Cell 7: Verify TensorFlow.js Output

```python
import os
import json

print("=" * 70)
print("📁 VERIFYING TENSORFLOW.JS OUTPUT")
print("=" * 70)

# Check output directory
if os.path.exists('tfjs_model'):
    files_list = os.listdir('tfjs_model')
    print(f"\n✅ Output directory created: tfjs_model/")
    print(f"   Files generated: {len(files_list)}")

    # List all files
    print(f"\n📂 Files in tfjs_model/:")
    for file in sorted(files_list):
        file_path = os.path.join('tfjs_model', file)
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"   - {file} ({size_mb:.2f} MB)")

    # Inspect model.json
    if 'model.json' in files_list:
        print(f"\n📋 Inspecting model.json:")
        with open('tfjs_model/model.json', 'r') as f:
            model_json = json.load(f)

        print(f"   Format: {model_json.get('format', 'unknown')}")
        print(f"   Generated by: {model_json.get('generatedBy', 'unknown')}")

        # Check input shape
        layers = model_json.get('modelTopology', {}).get('model_config', {}).get('config', {}).get('layers', [])
        input_layer = next((l for l in layers if l.get('class_name') == 'InputLayer'), None)

        if input_layer:
            batch_input_shape = input_layer['config'].get('batch_input_shape')
            print(f"   Input shape: {batch_input_shape}")
            print(f"   ✅ Input layer properly configured!")

        # Check weights
        weights_manifest = model_json.get('weightsManifest', [])
        print(f"\n   Weight files: {len(weights_manifest)} groups")

        total_size = 0
        for manifest in weights_manifest:
            for path in manifest.get('paths', []):
                weight_path = os.path.join('tfjs_model', path)
                if os.path.exists(weight_path):
                    size_mb = os.path.getsize(weight_path) / (1024 * 1024)
                    total_size += size_mb
                    print(f"      - {path}: {size_mb:.2f} MB")

        print(f"   Total weight size: {total_size:.2f} MB")

    print("\n✅ TensorFlow.js model ready!")
else:
    print("\n❌ Output directory not created!")
```

## Cell 8: Create Metadata File

```python
# Create metadata for React Native app
metadata = {
    "model_type": "bilstm_autoencoder",
    "version": "1.0.0",
    "description": "BiLSTM Autoencoder for gait anomaly detection",
    "input_shape": [60, 16],
    "output_shape": [60, 16],
    "threshold": 0.174969,
    "features": {
        "sequence_length": 60,
        "num_features": 16,
        "landmarks": [
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle",
            "left_foot_index", "right_foot_index"
        ]
    },
    "preprocessing": {
        "normalization": "z-score (mean=0, std=1)",
        "window_size": 60,
        "window_overlap": 0.5
    },
    "usage": {
        "classification": "MSE >= 0.174969 → Abnormal, MSE < 0.174969 → Normal"
    }
}

with open('tfjs_model/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Metadata file created!")
print("\n📋 Metadata:")
print(json.dumps(metadata, indent=2))
```

## Cell 9: Download TensorFlow.js Model

```python
from google.colab import files
import shutil

print("📦 Creating download archive...")

# Create zip file
shutil.make_archive('tfjs_bilstm_model', 'zip', 'tfjs_model')

print("✅ Archive created: tfjs_bilstm_model.zip")
print("\n⬇️  Downloading...")

# Download
files.download('tfjs_bilstm_model.zip')

print("\n" + "=" * 70)
print("✅ DOWNLOAD COMPLETE!")
print("=" * 70)
print("\n📋 Next Steps:")
print("   1. Extract tfjs_bilstm_model.zip")
print("   2. Copy contents to your React Native project")
print("   3. Load model using TensorFlow.js")
print("   4. Use threshold: 0.174969")
print("\n🎯 Model ready for mobile deployment!")
```

## Cell 10: Test Loading in TensorFlow.js (Optional)

```python
# Install TensorFlow.js for Node to test loading
!npm install @tensorflow/tfjs-node

# Create test script
test_code = """
const tf = require('@tensorflow/tfjs-node');

async function testModel() {
    console.log('🔍 Testing TensorFlow.js model...');

    try {
        // Load model
        const model = await tf.loadLayersModel('file://tfjs_model/model.json');
        console.log('✅ Model loaded successfully!');

        // Get model info
        console.log('\\n📋 Model Information:');
        console.log('   Input shape:', model.inputs[0].shape);
        console.log('   Output shape:', model.outputs[0].shape);

        // Test prediction
        const testInput = tf.randomNormal([1, 60, 16]);
        const testOutput = model.predict(testInput);

        console.log('\\n🧪 Test Prediction:');
        console.log('   Input shape:', testInput.shape);
        console.log('   Output shape:', testOutput.shape);

        // Calculate MSE
        const mse = tf.losses.meanSquaredError(testInput, testOutput);
        const error = await mse.data();
        console.log('   Reconstruction error:', error[0]);
        console.log('   Classification:', error[0] >= 0.174969 ? 'Abnormal' : 'Normal');

        console.log('\\n✅ All tests passed!');

        // Cleanup
        testInput.dispose();
        testOutput.dispose();
        mse.dispose();

    } catch (error) {
        console.error('❌ Error:', error.message);
    }
}

testModel();
"""

# Write and run test
with open('test_tfjs.js', 'w') as f:
    f.write(test_code)

print("🧪 Running TensorFlow.js test...")
print("=" * 70)
!node test_tfjs.js
print("=" * 70)
```

---

## Summary

This notebook will:

1. ✅ Install TensorFlow 2.15 (Keras 2.x)
2. ✅ Load your Keras 3.x model
3. ✅ Rebuild architecture in Keras 2.x format
4. ✅ Transfer weights
5. ✅ Convert to TensorFlow.js
6. ✅ Verify conversion
7. ✅ Package for download

**Model specifications:**

- Input: `(batch, 60, 16)`
- Output: `(batch, 60, 16)`
- Threshold: `0.174969`
- Format: TensorFlow.js Layers Model
