# TensorFlow Lite Model - Mobile Integration Guide

## 📋 Overview

This document provides all specifications needed to integrate the BiLSTM Autoencoder model into the React Native mobile app (gait-aware).

**Model File**: `models/production/best_model_16landmarks.tflite` (781.67 KB)

## ✅ Validation Results

The TFLite model has been **rigorously validated** against the original Keras model:

| Dataset                 | Error Correlation | Classification Agreement | Status     |
| ----------------------- | ----------------- | ------------------------ | ---------- |
| **Train** (345 samples) | 1.000000          | 100.00%                  | ✅ PERFECT |
| **Val** (50 samples)    | 1.000000          | 100.00%                  | ✅ PERFECT |
| **Test** (55 samples)   | 1.000000          | 100.00%                  | ✅ PERFECT |

**Maximum output difference**: 0.00000763 (negligible)
**Classification threshold**: 0.174969

---

## 🔧 Model Specifications

### Input

- **Shape**: `(1, 60, 16)` or `(batch_size, 60, 16)`
- **Type**: `float32`
- **Name**: `serving_default_encoder_input:0`
- **Description**: Normalized gait sequence
  - **60 frames**: 2 seconds of video at 30 FPS
  - **16 features**: 8 landmarks × 2 coordinates (x, y)

### Output

- **Shape**: `(1, 60, 16)` or `(batch_size, 60, 16)`
- **Type**: `float32`
- **Name**: `StatefulPartitionedCall_1:0`
- **Description**: Reconstructed gait sequence

### Landmarks (8 key points)

1. Left Hip
2. Right Hip
3. Left Knee
4. Right Knee
5. Left Ankle
6. Right Ankle
7. Left Foot Index
8. Right Foot Index

Each landmark has 2 coordinates: `[x, y]` → Total: 8 × 2 = **16 features**

---

## ⚙️ Important: TensorFlow Lite Flex Delegate Required

**CRITICAL**: This model uses **BiLSTM layers** which require the **TensorFlow Lite Flex delegate**.

### What This Means:

- The model uses **SELECT_TF_OPS** (TensorFlow operations)
- Standard TFLite runtime is **NOT sufficient**
- You must enable the **Flex delegate** in your mobile app

### For React Native + Android:

```javascript
// Example: React Native TFLite integration
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-react-native";

// Load model with Flex delegate support
const model = await tf.loadGraphModel("path/to/best_model_16landmarks.tflite", {
  fromTFHub: false,
});
```

**Android Gradle Dependencies** (Add to `android/app/build.gradle`):

```gradle
dependencies {
    // TensorFlow Lite with Flex delegate
    implementation 'org.tensorflow:tensorflow-lite:2.14.0'
    implementation 'org.tensorflow:tensorflow-lite-select-tf-ops:2.14.0'
}
```

---

## 📊 Data Processing Pipeline

### 1. Video Capture (React Native)

```javascript
// Capture 2-second video clip at 30 FPS
const videoUri = await captureGaitVideo({
  duration: 2,
  fps: 30,
  resolution: "720p",
});
```

### 2. Pose Detection (MediaPipe BlazePose)

```javascript
// Use MediaPipe to extract pose landmarks
import { Pose } from "@mediapipe/pose";

const pose = new Pose({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`,
});

// Extract landmarks for each frame (60 frames total)
const landmarks = await extractLandmarksFromVideo(videoUri);
// landmarks shape: (60 frames, 33 landmarks, 3 coords)
```

### 3. Feature Extraction

```javascript
// Select only the 8 required landmarks (indices based on MediaPipe)
const REQUIRED_LANDMARKS = [
  23, // Left Hip
  24, // Right Hip
  25, // Left Knee
  26, // Right Knee
  27, // Left Ankle
  28, // Right Ankle
  31, // Left Foot Index
  32, // Right Foot Index
];

// Extract x, y coordinates (ignore z)
const features = landmarks.map((frame) =>
  REQUIRED_LANDMARKS.flatMap((idx) => [frame[idx].x, frame[idx].y])
);
// features shape: (60, 16)
```

### 4. Normalization

```javascript
// Normalize to zero mean, unit variance
function normalize(features) {
  const mean = features.flat().reduce((a, b) => a + b) / features.flat().length;
  const variance =
    features
      .flat()
      .map((x) => Math.pow(x - mean, 2))
      .reduce((a, b) => a + b) / features.flat().length;
  const std = Math.sqrt(variance);

  return features.map((frame) => frame.map((val) => (val - mean) / std));
}

const normalizedFeatures = normalize(features);
```

### 5. Model Inference

```javascript
// Convert to tensor (shape: [1, 60, 16])
const inputTensor = tf.tensor3d([normalizedFeatures], [1, 60, 16]);

// Run inference
const outputTensor = model.predict(inputTensor);

// Get reconstruction
const reconstruction = await outputTensor.array();
```

### 6. Anomaly Detection

```javascript
// Calculate reconstruction error (MSE)
const reconstructionError = calculateMSE(normalizedFeatures, reconstruction[0]);

// Classification
const THRESHOLD = 0.174969;
const isAbnormal = reconstructionError > THRESHOLD;
const confidence =
  (Math.abs(reconstructionError - THRESHOLD) / THRESHOLD) * 100;

console.log({
  status: isAbnormal ? "ABNORMAL" : "NORMAL",
  error: reconstructionError,
  threshold: THRESHOLD,
  confidence: confidence.toFixed(2) + "%",
});
```

---

## 📐 Mathematical Details

### Reconstruction Error Formula

```
MSE = (1 / (60 × 16)) × Σ(original - reconstructed)²
```

### Decision Rule

```javascript
if (MSE > 0.174969) {
  return "ABNORMAL GAIT DETECTED";
} else {
  return "NORMAL GAIT";
}
```

---

## 🔍 Testing & Validation

### Expected Behavior

- **Normal gait**: MSE typically < 0.15
- **Abnormal gait**: MSE typically > 0.20
- **Threshold (95th percentile)**: 0.174969

### Test Cases

Test the mobile integration with these scenarios:

1. **Normal walking**: Should produce MSE ~ 0.05-0.10
2. **Limping/abnormal**: Should produce MSE > 0.20
3. **Edge cases**: Poor lighting, partial occlusion (model should handle gracefully)

---

## 🚀 Deployment Checklist

- [ ] Add TFLite dependencies with Flex delegate to `build.gradle`
- [ ] Integrate MediaPipe BlazePose for pose detection
- [ ] Implement feature extraction (8 landmarks × 2 coords)
- [ ] Implement normalization (zero mean, unit variance)
- [ ] Load TFLite model with Flex delegate support
- [ ] Test on real devices (not just emulator)
- [ ] Validate against known test videos
- [ ] Handle edge cases (no pose detected, incomplete frames)
- [ ] Implement result visualization in UI

---

## 📱 React Native Integration Example

Complete example for `GaitAnalysisScreen.js`:

```javascript
import React, { useState } from "react";
import { View, Button, Text } from "react-native";
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-react-native";
import { Pose } from "@mediapipe/pose";

const GaitAnalysisScreen = () => {
  const [result, setResult] = useState(null);
  const [model, setModel] = useState(null);

  // Load model on mount
  useEffect(() => {
    const loadModel = async () => {
      await tf.ready();
      const loadedModel = await tf.loadGraphModel(
        "path/to/best_model_16landmarks.tflite"
      );
      setModel(loadedModel);
    };
    loadModel();
  }, []);

  const analyzeGait = async (videoUri) => {
    // 1. Extract landmarks from video
    const landmarks = await extractLandmarks(videoUri);

    // 2. Prepare input (60 frames, 16 features)
    const input = prepareFeaturesForModel(landmarks);

    // 3. Normalize
    const normalizedInput = normalize(input);

    // 4. Run inference
    const inputTensor = tf.tensor3d([normalizedInput], [1, 60, 16]);
    const outputTensor = model.predict(inputTensor);
    const reconstruction = await outputTensor.array();

    // 5. Calculate error
    const error = calculateMSE(normalizedInput, reconstruction[0]);

    // 6. Classify
    const isAbnormal = error > 0.174969;

    setResult({
      status: isAbnormal ? "ABNORMAL" : "NORMAL",
      error: error.toFixed(6),
      confidence: (Math.abs(error - 0.174969) / 0.174969) * 100,
    });
  };

  return (
    <View>
      <Button title="Analyze Gait" onPress={() => analyzeGait(videoUri)} />
      {result && (
        <View>
          <Text>Status: {result.status}</Text>
          <Text>Error: {result.error}</Text>
          <Text>Confidence: {result.confidence}%</Text>
        </View>
      )}
    </View>
  );
};

export default GaitAnalysisScreen;
```

---

## 🔗 Key Files

- **Model**: `models/production/best_model_16landmarks.tflite`
- **Threshold**: `models/production/threshold.json`
- **Conversion Report**: `models/production/tflite_conversion_report.json`
- **Validation Report**: `results/deployment/tflite_validation_report.json`
- **Validation Plots**: `results/deployment/*.png`

---

## 📞 Support & Next Steps

**Current Status**: ✅ TFLite model ready for mobile integration

**Next Steps**:

1. Copy `best_model_16landmarks.tflite` to React Native project
2. Set up MediaPipe in React Native
3. Implement data preprocessing pipeline
4. Test on real Android device
5. Optimize performance (batch processing, caching)

**Need Help?** Refer to:

- TensorFlow Lite documentation: https://www.tensorflow.org/lite
- MediaPipe BlazePose: https://google.github.io/mediapipe/solutions/pose
- React Native TFLite: https://www.npmjs.com/package/@tensorflow/tfjs-react-native

---

**Last Updated**: November 14, 2025
**Validation Status**: ✅ PASSED (100% accuracy preserved)
