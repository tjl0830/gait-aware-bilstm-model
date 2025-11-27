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


def normalize_features(features):
    """
    Z-score normalization per video (per-feature standardization).
    
    Normalizes each feature (x, y coordinate) independently using:
    normalized = (value - mean) / std
    
    This preserves gait abnormalities while removing scale differences.
    
    Features layout (16 total):
    [left_hip_x, left_hip_y, right_hip_x, right_hip_y,
     left_knee_x, left_knee_y, right_knee_x, right_knee_y,
     left_ankle_x, left_ankle_y, right_ankle_x, right_ankle_y,
     left_foot_x, left_foot_y, right_foot_x, right_foot_y]
    
    Args:
        features: numpy array of shape (num_frames, 16)
    
    Returns:
        normalized_features: numpy array of same shape
    """
    # Calculate mean and std for each feature across all frames
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    
    # Avoid division by zero
    std[std == 0] = 1.0
    
    # Z-score normalization
    normalized = (features - mean) / std
    
    return normalized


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
        global_errors: Array of global reconstruction errors (MSE per sample)
        keypoint_errors: Array of per-keypoint errors (num_samples, 8 keypoints)
    """
    reconstructions = model.predict(data, verbose=0)
    
    # Global error
    global_errors = np.mean(np.square(data - reconstructions), axis=(1, 2))
    
    # Per-keypoint errors (8 keypoints, 2 features each)
    keypoint_errors = np.zeros((data.shape[0], 8))
    for i in range(8):
        keypoint_idx = i * 2
        keypoint_data = data[:, :, keypoint_idx:keypoint_idx+2]
        keypoint_recon = reconstructions[:, :, keypoint_idx:keypoint_idx+2]
        keypoint_errors[:, i] = np.mean(np.square(keypoint_data - keypoint_recon), axis=(1, 2))
    
    return global_errors, keypoint_errors


def test_videos(video_folder, model_path, threshold_path, output_folder='results'):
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
        keypoint_thresholds = threshold_data.get('keypoint_thresholds', {})
        keypoint_names = threshold_data.get('keypoint_names', 
                                           ['left_hip', 'right_hip', 'left_knee', 'right_knee',
                                            'left_ankle', 'right_ankle', 'left_foot', 'right_foot'])
    print(f"  ✅ Model loaded: {model_path}")
    print(f"  ✅ Global Threshold: {threshold:.6f}")
    if keypoint_thresholds:
        print(f"  ✅ Per-keypoint thresholds loaded")
    
    # # Load window size from training data
    # print("\n📊 Loading training configuration...")
    # with h5py.File(training_data_path, 'r') as f:
    #     window_size = f.attrs['window_size']
    # print(f"  ✅ Window size: {window_size}")
    # print(f"  ✅ Normalization: Hip-centered with limb length scaling")
    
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
        
        # Normalize features (hip-centered with limb length scaling)
        normalized_features = normalize_features(features)
        
        # Create windows
        windows = create_sliding_windows(normalized_features, window_size=60, overlap=0.5)
        
        if windows is None or len(windows) == 0:
            print(f"    ⚠️ Skipping {video_file} (not enough frames for windowing)")
            continue
        
        print(f"    📊 Created {len(windows)} windows")
        
        # Calculate reconstruction errors
        errors, keypoint_errors = calculate_reconstruction_errors(model, windows)
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        min_error = np.min(errors)
        std_error = np.std(errors)
        
        # Calculate per-keypoint statistics
        keypoint_mean_errors = np.mean(keypoint_errors, axis=0)
        keypoint_std_errors = np.std(keypoint_errors, axis=0)
        keypoint_max_errors = np.max(keypoint_errors, axis=0)
        
        # Classify based on mean error (global)
        predicted_label = "Abnormal" if mean_error >= threshold else "Normal"
        
        # Classify based on per-keypoint thresholds
        # Exclude hips from classification (they serve as reference/pivot, errors reflect camera position)
        keypoint_predictions = {}
        joints_for_classification = []  # Only knees, ankles, feet
        
        if keypoint_thresholds:
            for i, name in enumerate(keypoint_names):
                keypoint_thresh = keypoint_thresholds.get(name, threshold)
                is_abnormal = keypoint_mean_errors[i] >= keypoint_thresh
                keypoint_predictions[name] = {
                    'mean_error': float(keypoint_mean_errors[i]),
                    'std_error': float(keypoint_std_errors[i]),
                    'max_error': float(keypoint_max_errors[i]),
                    'threshold': float(keypoint_thresh),
                    'is_abnormal': bool(is_abnormal)
                }
                # Only consider non-hip joints for classification
                if 'hip' not in name.lower():
                    joints_for_classification.append(name)
        
        # Overall classification: abnormal if ANY non-hip keypoint is abnormal
        if keypoint_predictions and joints_for_classification:
            any_keypoint_abnormal = any(
                keypoint_predictions[name]['is_abnormal'] 
                for name in joints_for_classification
            )
            predicted_label_keypoint = "Abnormal" if any_keypoint_abnormal else "Normal"
        else:
            predicted_label_keypoint = predicted_label
        
        is_correct = (predicted_label == true_label)
        is_correct_keypoint = (predicted_label_keypoint == true_label)
        
        # Count windows above/below threshold
        abnormal_windows = np.sum(errors >= threshold)
        normal_windows = np.sum(errors < threshold)
        abnormal_percentage = (abnormal_windows / len(errors)) * 100
        
        # Store results
        result = {
            'filename': video_file,
            'true_label': true_label,
            'predicted_label': predicted_label,
            'predicted_label_keypoint': predicted_label_keypoint,
            'is_correct': is_correct,
            'is_correct_keypoint': is_correct_keypoint,
            'num_frames': len(features),
            'num_windows': len(windows),
            'mean_error': float(mean_error),
            'max_error': float(max_error),
            'min_error': float(min_error),
            'std_error': float(std_error),
            'abnormal_windows': int(abnormal_windows),
            'normal_windows': int(normal_windows),
            'abnormal_percentage': float(abnormal_percentage),
            'all_errors': errors.tolist(),
            'keypoint_errors': keypoint_predictions
        }
        results.append(result)
        
        # Print results
        status = "✅ CORRECT" if is_correct else "❌ WRONG"
        status_kp = "✅ CORRECT" if is_correct_keypoint else "❌ WRONG"
        print(f"    {status}")
        print(f"      True: {true_label:8s} | Predicted (global): {predicted_label:8s}")
        print(f"      Mean Error: {mean_error:.6f} (threshold: {threshold:.6f})")
        print(f"      Windows: {abnormal_windows}/{len(errors)} abnormal ({abnormal_percentage:.1f}%)")
        
        if keypoint_predictions:
            print(f"\n      Per-Keypoint Analysis {status_kp}: (excluding hips)")
            print(f"      Predicted (keypoint): {predicted_label_keypoint:8s}")
            for name in keypoint_names:
                # Skip hip joints in display
                if 'hip' in name.lower():
                    continue
                kp = keypoint_predictions[name]
                abnormal_marker = "⚠️ " if kp['is_abnormal'] else "✓ "
                print(f"        {abnormal_marker}{name:12s}: {kp['mean_error']:.6f} (threshold: {kp['threshold']:.6f})")
    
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
    
    # Generate per-joint visualizations (excluding hips)
    if keypoint_thresholds:
        print("\n  📊 Generating per-joint visualizations (excluding hips)...")
        # Filter out hip joints
        non_hip_joints = [name for name in keypoint_names if 'hip' not in name.lower()]
        fig, axes = plt.subplots(3, 2, figsize=(20, 12))
        axes = axes.flatten()
        
        for joint_idx, joint_name in enumerate(non_hip_joints):
            ax = axes[joint_idx]
            
            # Get threshold for this joint
            joint_threshold = keypoint_thresholds.get(joint_name, threshold)
            
            # Separate normal and abnormal videos
            normal_videos = [r for r in results if r['true_label'] == 'Normal']
            abnormal_videos = [r for r in results if r['true_label'] == 'Abnormal']
            
            # Plot normal videos
            normal_errors = []
            normal_labels = []
            for r in normal_videos:
                if 'keypoint_errors' in r and joint_name in r['keypoint_errors']:
                    error = r['keypoint_errors'][joint_name]['mean_error']
                    normal_errors.append(error)
                    normal_labels.append(r['filename'][:20])
            
            # Plot abnormal videos
            abnormal_errors = []
            abnormal_labels = []
            for r in abnormal_videos:
                if 'keypoint_errors' in r and joint_name in r['keypoint_errors']:
                    error = r['keypoint_errors'][joint_name]['mean_error']
                    abnormal_errors.append(error)
                    abnormal_labels.append(r['filename'][:20])
            
            # Create bar positions
            x_pos_normal = np.arange(len(normal_errors))
            x_pos_abnormal = np.arange(len(normal_errors), len(normal_errors) + len(abnormal_errors))
            
            # Plot bars
            if normal_errors:
                colors_normal = ['lightgreen' if e < joint_threshold else 'orange' for e in normal_errors]
                ax.bar(x_pos_normal, normal_errors, color=colors_normal, alpha=0.7, label='Normal videos')
            
            if abnormal_errors:
                colors_abnormal = ['lightcoral' if e >= joint_threshold else 'orange' for e in abnormal_errors]
                ax.bar(x_pos_abnormal, abnormal_errors, color=colors_abnormal, alpha=0.7, label='Abnormal videos')
            
            # Add threshold line
            ax.axhline(y=joint_threshold, color='red', linestyle='--', linewidth=2, 
                      label=f'Threshold: {joint_threshold:.4f}')
            
            # Styling
            ax.set_xlabel('Video', fontsize=10)
            ax.set_ylabel('Mean Reconstruction Error', fontsize=10)
            ax.set_title(f'{joint_name.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            
            # Set x-axis labels
            all_labels = normal_labels + abnormal_labels
            all_positions = list(x_pos_normal) + list(x_pos_abnormal)
            if all_labels:
                ax.set_xticks(all_positions)
                ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=7)
            
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add statistics text
            if normal_errors:
                normal_mean = np.mean(normal_errors)
                normal_std = np.std(normal_errors)
                ax.text(0.02, 0.98, f'Normal: μ={normal_mean:.3f}, σ={normal_std:.3f}',
                       transform=ax.transAxes, fontsize=8, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
            
            if abnormal_errors:
                abnormal_mean = np.mean(abnormal_errors)
                abnormal_std = np.std(abnormal_errors)
                ax.text(0.02, 0.85, f'Abnormal: μ={abnormal_mean:.3f}, σ={abnormal_std:.3f}',
                       transform=ax.transAxes, fontsize=8, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        
        plt.suptitle('Per-Joint Reconstruction Errors Across All Videos (Hips Excluded)', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        output_joint_plot = os.path.join(output_folder, f'test_results_{timestamp}_per_joint.png')
        plt.savefig(output_joint_plot, dpi=150, bbox_inches='tight')
        print(f"  ✅ Per-joint visualization saved to: {output_joint_plot}")
        plt.close()
    
    print("\n" + "="*80)
    print("✅ Testing Complete!")
    print("="*80)
    print(f"\n📁 Results saved to: {output_folder}/")
    print(f"  - {os.path.basename(output_json)} (detailed results)")
    print(f"  - {os.path.basename(output_plot)} (visualizations)")
    if keypoint_thresholds:
        print(f"  - test_results_{timestamp}_per_joint.png (per-joint analysis)")
    
    return summary


if __name__ == "__main__":
    # Configuration
    VIDEO_FOLDER = "test_videos"
    
    # ========================================
    # PRODUCTION MODEL (16 features: 8 landmarks)
    # ========================================
    # Use the latest trained model (use .keras format for Keras 3.x compatibility)
    MODEL_PATH = "models/bilstm_autoencoder_20251124_133914_final.keras" # use best/final
    THRESHOLD_PATH = "models/bilstm_autoencoder_20251123_143722_threshold.json"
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
        output_folder=OUTPUT_FOLDER
    )
