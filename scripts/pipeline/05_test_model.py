"""
Test Inference Script for BiLSTM Gait Classifier
================================================

This script tests the trained BiLSTM autoencoder on new videos to:
1. Extract ankle landmarks using MediaPipe
2. Calculate reconstruction errors
3. Classify as Normal or Abnormal using the learned threshold
4. Generate comprehensive test results and visualizations

Author: Generated for Thesis Project
Date: November 10, 2025
"""

import os
import sys

# Suppress ALL warnings before any imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN messages
os.environ['GLOG_minloglevel'] = '3'  # Suppress GLOG messages
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'  # Disable GPU warnings
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'  # Suppress ABSL warnings

import warnings
warnings.filterwarnings('ignore')  # Suppress all Python warnings

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

# Redirect stderr temporarily to suppress C++ warnings
import contextlib
stderr = sys.stderr
sys.stderr = open(os.devnull, 'w')

import json
import numpy as np
import cv2
import h5py
import mediapipe as mp
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from tensorflow import keras
from scipy.ndimage import convolve1d

# Restore stderr
sys.stderr.close()
sys.stderr = stderr

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def extract_gait_landmarks(video_path, smoothing_window=5):
    """
    Extract 8 gait-related landmarks from a single video using MediaPipe BlazePose.
    
    Landmarks extracted (16 features total):
        - Hip (left & right)
        - Knee (left & right)
        - Ankle (left & right)
        - Foot Index (left & right)
    
    Args:
        video_path: Path to video file
        smoothing_window: Window size for smoothing (default: 5)
        
    Returns:
        numpy array of shape (num_frames, 16) or None if extraction fails
    """
    print(f"\n  Processing: {os.path.basename(video_path)}")
    
    # Initialize MediaPipe Pose with higher accuracy
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,  # Use better model for accuracy
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"    ❌ Failed to open video")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    features = []
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = pose.process(frame_rgb)
        
        if results.pose_landmarks:
            # Extract all 8 landmarks (16 features)
            left_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
            left_knee = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_KNEE]
            right_knee = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_KNEE]
            left_ankle = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]
            left_foot = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_FOOT_INDEX]
            right_foot = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX]
            
            features.append([
                left_hip.x, left_hip.y,
                right_hip.x, right_hip.y,
                left_knee.x, left_knee.y,
                right_knee.x, right_knee.y,
                left_ankle.x, left_ankle.y,
                right_ankle.x, right_ankle.y,
                left_foot.x, left_foot.y,
                right_foot.x, right_foot.y
            ])
        else:
            # No detection - append NaN
            features.append([np.nan] * 16)
        
        frame_idx += 1
    
    cap.release()
    pose.close()
    
    if len(features) == 0:
        print(f"    ❌ No features extracted")
        return None
    
    features = np.array(features)
    
    # Interpolate missing values (NaN)
    for i in range(16):
        col = features[:, i]
        if np.any(np.isnan(col)):
            # Find non-NaN indices
            valid_idx = ~np.isnan(col)
            if np.sum(valid_idx) > 0:
                # Interpolate
                features[:, i] = np.interp(
                    np.arange(len(col)),
                    np.arange(len(col))[valid_idx],
                    col[valid_idx]
                )
    
    # Apply smoothing
    if smoothing_window > 1:
        kernel = np.ones(smoothing_window) / smoothing_window
        for i in range(16):
            features[:, i] = convolve1d(features[:, i], kernel, mode='nearest')
    
    print(f"    ✅ Extracted {len(features)} frames ({fps:.1f} fps)")
    
    return features


def normalize_features(features, mean, std):
    """
    Normalize features using training statistics.
    
    Args:
        features: Raw features array
        mean: Mean from training data
        std: Standard deviation from training data
        
    Returns:
        Normalized features
    """
    return (features - mean) / std


def create_sliding_windows(features, window_size=60, overlap=0.5):
    """
    Create sliding windows from feature sequence.
    
    Args:
        features: Feature array of shape (num_frames, num_features)
        window_size: Size of each window (default: 60)
        overlap: Overlap between windows (default: 0.5)
        
    Returns:
        Array of windows with shape (num_windows, window_size, num_features)
    """
    num_frames, num_features = features.shape
    step_size = int(window_size * (1 - overlap))
    
    windows = []
    for start_idx in range(0, num_frames - window_size + 1, step_size):
        window = features[start_idx:start_idx + window_size]
        windows.append(window)
    
    return np.array(windows) if windows else None


def calculate_reconstruction_errors(model, data):
    """
    Calculate reconstruction error for each sample.
    
    Args:
        model: Trained autoencoder model
        data: Input data array
        
    Returns:
        Array of reconstruction errors (MSE per sample)
    """
    reconstructions = model.predict(data, verbose=0)
    errors = np.mean(np.square(data - reconstructions), axis=(1, 2))
    return errors


def test_videos(video_folder, model_path, threshold_path, training_data_path, output_folder='results'):
    """
    Test videos and generate comprehensive results.
    
    Args:
        video_folder: Folder containing test videos
        model_path: Path to trained model (.keras file)
        threshold_path: Path to threshold JSON file
        training_data_path: Path to training data (for normalization stats)
        output_folder: Folder to save results
    """
    print("\n" + "="*80)
    print("Testing BiLSTM Autoencoder on New Videos")
    print("="*80)
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load model and threshold
    print("\n📦 Loading model and threshold...")
    model = keras.models.load_model(model_path)
    with open(threshold_path, 'r') as f:
        threshold_data = json.load(f)
        threshold = threshold_data['threshold']
    print(f"  ✅ Model loaded: {model_path}")
    print(f"  ✅ Threshold: {threshold:.6f}")
    
    # Load training statistics for normalization
    print("\n📊 Loading normalization statistics...")
    with h5py.File(training_data_path, 'r') as f:
        window_size = f.attrs['window_size']
        # Calculate mean and std from training data
        train_data = np.array(f['train']['windows'])  # Load all training windows
        # Reshape to (num_samples * window_size, num_features)
        train_flat = train_data.reshape(-1, train_data.shape[-1])
        feature_mean = np.mean(train_flat, axis=0)
        feature_std = np.std(train_flat, axis=0)
    print(f"  ✅ Window size: {window_size}")
    print(f"  ✅ Feature mean: {feature_mean}")
    print(f"  ✅ Feature std: {feature_std}")
    
    # Get list of test videos
    video_files = sorted([f for f in os.listdir(video_folder) 
                         if f.endswith(('.mp4', '.avi'))])
    
    if len(video_files) == 0:
        print(f"\n❌ No video files found in {video_folder}")
        return
    
    print(f"\n🎬 Found {len(video_files)} test videos:")
    for vf in video_files:
        label = "ABNORMAL" if "abnormal" in vf.lower() else "NORMAL"
        print(f"  - {vf} ({label})")
    
    # Process each video
    print("\n" + "="*80)
    print("Extracting Features from Test Videos")
    print("="*80)
    
    results = []
    
    for video_file in video_files:
        video_path = os.path.join(video_folder, video_file)
        true_label = "Abnormal" if "abnormal" in video_file.lower() else "Normal"
        
        # Extract features (16 features from 8 landmarks)
        features = extract_gait_landmarks(video_path)
        
        if features is None:
            print(f"    ⚠️ Skipping {video_file} (feature extraction failed)")
            continue
        
        # Normalize features
        normalized_features = normalize_features(features, feature_mean, feature_std)
        
        # Create windows
        windows = create_sliding_windows(normalized_features, window_size=window_size, overlap=0.5)
        
        if windows is None or len(windows) == 0:
            print(f"    ⚠️ Skipping {video_file} (not enough frames for windowing)")
            continue
        
        print(f"    📊 Created {len(windows)} windows")
        
        # Calculate reconstruction errors
        errors = calculate_reconstruction_errors(model, windows)
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        min_error = np.min(errors)
        std_error = np.std(errors)
        
        # Classify based on mean error
        predicted_label = "Abnormal" if mean_error >= threshold else "Normal"
        is_correct = (predicted_label == true_label)
        
        # Count windows above/below threshold
        abnormal_windows = np.sum(errors >= threshold)
        normal_windows = np.sum(errors < threshold)
        abnormal_percentage = (abnormal_windows / len(errors)) * 100
        
        # Store results
        result = {
            'filename': video_file,
            'true_label': true_label,
            'predicted_label': predicted_label,
            'is_correct': is_correct,
            'num_frames': len(features),
            'num_windows': len(windows),
            'mean_error': float(mean_error),
            'max_error': float(max_error),
            'min_error': float(min_error),
            'std_error': float(std_error),
            'abnormal_windows': int(abnormal_windows),
            'normal_windows': int(normal_windows),
            'abnormal_percentage': float(abnormal_percentage),
            'all_errors': errors.tolist()
        }
        results.append(result)
        
        # Print results
        status = "✅ CORRECT" if is_correct else "❌ WRONG"
        print(f"    {status}")
        print(f"      True: {true_label:8s} | Predicted: {predicted_label:8s}")
        print(f"      Mean Error: {mean_error:.6f} (threshold: {threshold:.6f})")
        print(f"      Windows: {abnormal_windows}/{len(errors)} abnormal ({abnormal_percentage:.1f}%)")
    
    # Calculate overall statistics
    print("\n" + "="*80)
    print("Test Results Summary")
    print("="*80)
    
    total_videos = len(results)
    correct_predictions = sum(1 for r in results if r['is_correct'])
    accuracy = (correct_predictions / total_videos * 100) if total_videos > 0 else 0
    
    # Separate by true label
    normal_results = [r for r in results if r['true_label'] == 'Normal']
    abnormal_results = [r for r in results if r['true_label'] == 'Abnormal']
    
    normal_correct = sum(1 for r in normal_results if r['is_correct'])
    abnormal_correct = sum(1 for r in abnormal_results if r['is_correct'])
    
    normal_accuracy = (normal_correct / len(normal_results) * 100) if normal_results else 0
    abnormal_accuracy = (abnormal_correct / len(abnormal_results) * 100) if abnormal_results else 0
    
    print(f"\n📊 Overall Performance:")
    print(f"  Total videos: {total_videos}")
    print(f"  Correct predictions: {correct_predictions}/{total_videos}")
    print(f"  Overall Accuracy: {accuracy:.1f}%")
    print(f"\n  Normal videos: {len(normal_results)}")
    print(f"    Correct: {normal_correct}/{len(normal_results)} ({normal_accuracy:.1f}%)")
    print(f"\n  Abnormal videos: {len(abnormal_results)}")
    print(f"    Correct: {abnormal_correct}/{len(abnormal_results)} ({abnormal_accuracy:.1f}%)")
    
    # Calculate average errors by label
    if normal_results:
        normal_mean_errors = [r['mean_error'] for r in normal_results]
        print(f"\n  Normal gait - Mean Error: {np.mean(normal_mean_errors):.6f} ± {np.std(normal_mean_errors):.6f}")
    
    if abnormal_results:
        abnormal_mean_errors = [r['mean_error'] for r in abnormal_results]
        print(f"  Abnormal gait - Mean Error: {np.mean(abnormal_mean_errors):.6f} ± {np.std(abnormal_mean_errors):.6f}")
    
    # Save detailed results
    output_json = os.path.join(output_folder, f'test_results_{timestamp}.json')
    summary = {
        'timestamp': timestamp,
        'model_path': model_path,
        'threshold': float(threshold),
        'total_videos': total_videos,
        'correct_predictions': correct_predictions,
        'accuracy': float(accuracy),
        'normal_accuracy': float(normal_accuracy),
        'abnormal_accuracy': float(abnormal_accuracy),
        'results': results
    }
    
    with open(output_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  ✅ Detailed results saved to: {output_json}")
    
    # Generate visualizations
    print("\n" + "="*80)
    print("Generating Visualizations")
    print("="*80)
    
    # 1. Error distribution by true label
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Box plot of mean errors
    ax = axes[0, 0]
    plot_data = []
    plot_labels = []
    if normal_results:
        plot_data.append([r['mean_error'] for r in normal_results])
        plot_labels.append('Normal\n(True)')
    if abnormal_results:
        plot_data.append([r['mean_error'] for r in abnormal_results])
        plot_labels.append('Abnormal\n(True)')
    
    bp = ax.boxplot(plot_data, labels=plot_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], ['lightgreen', 'lightcoral']):
        patch.set_facecolor(color)
    ax.axhline(y=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    ax.set_ylabel('Mean Reconstruction Error', fontsize=12)
    ax.set_title('Mean Reconstruction Error by True Label', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Individual video results
    ax = axes[0, 1]
    for i, result in enumerate(results):
        color = 'green' if result['is_correct'] else 'red'
        marker = 'o' if result['true_label'] == 'Normal' else '^'
        label = f"{result['true_label']} (correct)" if i == 0 or result != results[i-1] else ""
        ax.scatter(i, result['mean_error'], c=color, marker=marker, s=100, alpha=0.7)
    
    ax.axhline(y=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    ax.set_xlabel('Video Index', fontsize=12)
    ax.set_ylabel('Mean Reconstruction Error', fontsize=12)
    ax.set_title('Per-Video Reconstruction Errors', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([r['filename'][:15] for r in results], rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Error histograms
    ax = axes[1, 0]
    all_normal_errors = []
    all_abnormal_errors = []
    
    for result in results:
        if result['true_label'] == 'Normal':
            all_normal_errors.extend(result['all_errors'])
        else:
            all_abnormal_errors.extend(result['all_errors'])
    
    if all_normal_errors:
        ax.hist(all_normal_errors, bins=30, alpha=0.6, color='green', label='Normal', density=True)
    if all_abnormal_errors:
        ax.hist(all_abnormal_errors, bins=30, alpha=0.6, color='red', label='Abnormal', density=True)
    
    ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    ax.set_xlabel('Reconstruction Error', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Distribution of All Window Errors', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Confusion matrix
    ax = axes[1, 1]
    
    # Calculate confusion matrix
    true_positives = sum(1 for r in abnormal_results if r['predicted_label'] == 'Abnormal')
    false_negatives = sum(1 for r in abnormal_results if r['predicted_label'] == 'Normal')
    true_negatives = sum(1 for r in normal_results if r['predicted_label'] == 'Normal')
    false_positives = sum(1 for r in normal_results if r['predicted_label'] == 'Abnormal')
    
    cm = np.array([[true_negatives, false_positives],
                   [false_negatives, true_positives]])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'],
                cbar_kws={'label': 'Count'})
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'Confusion Matrix\n(Accuracy: {accuracy:.1f}%)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    output_plot = os.path.join(output_folder, f'test_results_{timestamp}.png')
    plt.savefig(output_plot, dpi=150, bbox_inches='tight')
    print(f"  ✅ Visualization saved to: {output_plot}")
    
    plt.close()
    
    print("\n" + "="*80)
    print("✅ Testing Complete!")
    print("="*80)
    print(f"\n📁 Results saved to: {output_folder}/")
    print(f"  - {os.path.basename(output_json)} (detailed results)")
    print(f"  - {os.path.basename(output_plot)} (visualizations)")
    
    return summary


if __name__ == "__main__":
    # Configuration
    VIDEO_FOLDER = "test_videos"
    
    # ========================================
    # PRODUCTION MODEL (16 features: 8 landmarks)
    # ========================================
    # Use the latest trained model (use .keras format for Keras 3.x compatibility)
    MODEL_PATH = "models/bilstm_autoencoder_20251120_204203_final.keras"
    THRESHOLD_PATH = "models/bilstm_autoencoder_20251120_204203_threshold.json"
    TRAINING_DATA_PATH = "data/processed/training_data_16landmarks.h5"
    
    # ========================================
    # OLD MODELS - Available in models/archive/
    # ========================================
    # 16-feature model (timestamped version):
    # MODEL_PATH = "models/archive/bilstm_autoencoder_20251111_224830_best.keras"
    # THRESHOLD_PATH = "models/archive/bilstm_autoencoder_20251111_224830_threshold.json"
    # TRAINING_DATA_PATH = "data/processed/training_data_16landmarks.h5"
    
    # 4-feature models (ankle only):
    # MODEL_PATH = "models/archive/bilstm_autoencoder_20251111_221625_best.keras"
    # THRESHOLD_PATH = "models/archive/bilstm_autoencoder_20251111_221625_threshold.json"
    # TRAINING_DATA_PATH = "data/archive/training_data_4landmarks.h5"
    
    OUTPUT_FOLDER = "results"
    
    # Run testing
    test_videos(
        video_folder=VIDEO_FOLDER,
        model_path=MODEL_PATH,
        threshold_path=THRESHOLD_PATH,
        training_data_path=TRAINING_DATA_PATH,
        output_folder=OUTPUT_FOLDER
    )
