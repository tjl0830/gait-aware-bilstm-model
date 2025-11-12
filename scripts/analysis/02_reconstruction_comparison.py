"""
Reconstruction Comparison Visualization
========================================

Compares original vs reconstructed gait sequences for normal and abnormal gaits.
Highlights where the autoencoder fails to reconstruct (indicating abnormality).

Author: GaitAware Project
Date: November 12, 2025
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import h5py
import json
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import mediapipe as mp
from tensorflow import keras

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (18, 12)


def extract_single_window_from_video(video_path, window_size=60):
    """
    Extract one window of gait features from a video.
    
    Args:
        video_path: Path to video file
        window_size: Number of frames to extract
        
    Returns:
        numpy array of shape (window_size, 16) or None
    """
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(video_path)
    features = []
    
    while cap.isOpened() and len(features) < window_size:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        
        if results.pose_landmarks:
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
    
    cap.release()
    pose.close()
    
    if len(features) < window_size:
        return None
    
    return np.array(features[:window_size])


def normalize_window(window, train_data):
    """Normalize window using training data statistics."""
    train_flat = train_data.reshape(-1, train_data.shape[-1])
    mean = np.mean(train_flat, axis=0)
    std = np.std(train_flat, axis=0)
    return (window - mean) / std


def plot_reconstruction_comparison(original, reconstructed, title, feature_names):
    """
    Plot original vs reconstructed sequences for all features.
    
    Args:
        original: Original sequence (window_size, num_features)
        reconstructed: Reconstructed sequence (window_size, num_features)
        title: Plot title
        feature_names: List of feature names
    """
    window_size, num_features = original.shape
    
    # Calculate errors
    errors = np.abs(original - reconstructed)
    mean_error_per_feature = np.mean(errors, axis=0)
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(4, 4, hspace=0.4, wspace=0.3)
    
    # Plot each feature
    for i in range(num_features):
        row = i // 4
        col = i % 4
        ax = fig.add_subplot(gs[row, col])
        
        time_steps = np.arange(window_size)
        ax.plot(time_steps, original[:, i], 'b-', linewidth=2, label='Original', alpha=0.7)
        ax.plot(time_steps, reconstructed[:, i], 'r--', linewidth=2, label='Reconstructed', alpha=0.7)
        ax.fill_between(time_steps, original[:, i], reconstructed[:, i], 
                        alpha=0.3, color='yellow', label='Error')
        
        ax.set_title(f'{feature_names[i]}\n(MAE: {mean_error_per_feature[i]:.4f})', 
                    fontsize=10, fontweight='bold')
        ax.set_xlabel('Frame', fontsize=9)
        ax.set_ylabel('Normalized Value', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    return fig


def visualize_reconstruction_comparison(model_path, training_data_path, 
                                       normal_video_path, abnormal_video_path,
                                       output_dir='results/explainability'):
    """
    Create reconstruction comparison visualizations.
    
    Args:
        model_path: Path to trained model
        training_data_path: Path to training data
        normal_video_path: Path to normal gait video
        abnormal_video_path: Path to abnormal gait video
        output_dir: Output directory
    """
    print("\n" + "="*80)
    print("Reconstruction Comparison Visualization")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Feature names
    feature_names = [
        'L Hip X', 'L Hip Y', 'R Hip X', 'R Hip Y',
        'L Knee X', 'L Knee Y', 'R Knee X', 'R Knee Y',
        'L Ankle X', 'L Ankle Y', 'R Ankle X', 'R Ankle Y',
        'L Foot X', 'L Foot Y', 'R Foot X', 'R Foot Y'
    ]
    
    # Load model
    print("\n📦 Loading model...")
    model = keras.models.load_model(model_path)
    
    # Load training data for normalization
    print("\n📊 Loading training data...")
    with h5py.File(training_data_path, 'r') as f:
        train_data = np.array(f['train']['windows'])
    
    # Extract and process normal video
    print(f"\n🎬 Processing normal video: {os.path.basename(normal_video_path)}")
    normal_window = extract_single_window_from_video(normal_video_path, window_size=60)
    
    if normal_window is not None:
        normal_normalized = normalize_window(normal_window, train_data)
        normal_reconstructed = model.predict(normal_normalized[np.newaxis, ...], verbose=0)[0]
        
        normal_error = np.mean(np.square(normal_normalized - normal_reconstructed))
        print(f"  ✅ Reconstruction error: {normal_error:.6f}")
        
        # Plot normal comparison
        fig_normal = plot_reconstruction_comparison(
            normal_normalized, normal_reconstructed,
            f'Normal Gait Reconstruction (MSE: {normal_error:.6f})',
            feature_names
        )
        
        normal_output = os.path.join(output_dir, 'reconstruction_comparison_normal.png')
        fig_normal.savefig(normal_output, dpi=150, bbox_inches='tight')
        print(f"  ✅ Saved: {normal_output}")
        plt.close(fig_normal)
    else:
        print("  ❌ Failed to extract window from normal video")
    
    # Extract and process abnormal video
    print(f"\n🎬 Processing abnormal video: {os.path.basename(abnormal_video_path)}")
    abnormal_window = extract_single_window_from_video(abnormal_video_path, window_size=60)
    
    if abnormal_window is not None:
        abnormal_normalized = normalize_window(abnormal_window, train_data)
        abnormal_reconstructed = model.predict(abnormal_normalized[np.newaxis, ...], verbose=0)[0]
        
        abnormal_error = np.mean(np.square(abnormal_normalized - abnormal_reconstructed))
        print(f"  ✅ Reconstruction error: {abnormal_error:.6f}")
        
        # Plot abnormal comparison
        fig_abnormal = plot_reconstruction_comparison(
            abnormal_normalized, abnormal_reconstructed,
            f'Abnormal Gait Reconstruction (MSE: {abnormal_error:.6f})',
            feature_names
        )
        
        abnormal_output = os.path.join(output_dir, 'reconstruction_comparison_abnormal.png')
        fig_abnormal.savefig(abnormal_output, dpi=150, bbox_inches='tight')
        print(f"  ✅ Saved: {abnormal_output}")
        plt.close(fig_abnormal)
    else:
        print("  ❌ Failed to extract window from abnormal video")
    
    # Create summary comparison
    if normal_window is not None and abnormal_window is not None:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Feature-wise error comparison
        normal_feature_errors = np.mean(np.abs(normal_normalized - normal_reconstructed), axis=0)
        abnormal_feature_errors = np.mean(np.abs(abnormal_normalized - abnormal_reconstructed), axis=0)
        
        x = np.arange(len(feature_names))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, normal_feature_errors, width, label='Normal', alpha=0.8, color='green')
        axes[0, 0].bar(x + width/2, abnormal_feature_errors, width, label='Abnormal', alpha=0.8, color='red')
        axes[0, 0].set_xlabel('Feature', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Mean Absolute Error', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Feature-wise Reconstruction Error Comparison', fontsize=12, fontweight='bold')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(feature_names, rotation=45, ha='right', fontsize=8)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Overall error comparison
        axes[0, 1].bar(['Normal', 'Abnormal'], [normal_error, abnormal_error], 
                      color=['green', 'red'], alpha=0.8)
        axes[0, 1].set_ylabel('Mean Squared Error', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Overall Reconstruction Error', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        for i, (label, error) in enumerate(zip(['Normal', 'Abnormal'], [normal_error, abnormal_error])):
            axes[0, 1].text(i, error, f'{error:.6f}', ha='center', va='bottom', fontweight='bold')
        
        # Temporal error progression (normal)
        normal_temporal_errors = np.mean(np.abs(normal_normalized - normal_reconstructed), axis=1)
        axes[1, 0].plot(normal_temporal_errors, 'g-', linewidth=2)
        axes[1, 0].fill_between(range(len(normal_temporal_errors)), normal_temporal_errors, 
                               alpha=0.3, color='green')
        axes[1, 0].set_xlabel('Frame', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Mean Absolute Error', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Normal Gait - Error Over Time', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Temporal error progression (abnormal)
        abnormal_temporal_errors = np.mean(np.abs(abnormal_normalized - abnormal_reconstructed), axis=1)
        axes[1, 1].plot(abnormal_temporal_errors, 'r-', linewidth=2)
        axes[1, 1].fill_between(range(len(abnormal_temporal_errors)), abnormal_temporal_errors,
                               alpha=0.3, color='red')
        axes[1, 1].set_xlabel('Frame', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Mean Absolute Error', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Abnormal Gait - Error Over Time', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Normal vs Abnormal Gait Reconstruction Comparison', 
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        summary_output = os.path.join(output_dir, 'reconstruction_summary_comparison.png')
        plt.savefig(summary_output, dpi=150, bbox_inches='tight')
        print(f"\n  ✅ Summary saved: {summary_output}")
        plt.close()
    
    print("\n✅ Reconstruction comparison complete!")
    print("="*80)


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "models/production/best_model_16landmarks.keras"
    TRAINING_DATA_PATH = "data/processed/training_data_16landmarks.h5"
    NORMAL_VIDEO = "test_videos/clip_normal_1.avi"
    ABNORMAL_VIDEO = "test_videos/clip_abnormal_1.mp4"
    OUTPUT_DIR = "results/explainability"
    
    print("="*80)
    print("Reconstruction Comparison - GaitAware BiLSTM")
    print("="*80)
    print(f"Model: {MODEL_PATH}")
    print(f"Normal video: {NORMAL_VIDEO}")
    print(f"Abnormal video: {ABNORMAL_VIDEO}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*80)
    
    # Check files
    for file_path in [MODEL_PATH, TRAINING_DATA_PATH, NORMAL_VIDEO, ABNORMAL_VIDEO]:
        if not Path(file_path).exists():
            print(f"\n❌ ERROR: File not found: {file_path}")
            sys.exit(1)
    
    # Run visualization
    visualize_reconstruction_comparison(
        MODEL_PATH, TRAINING_DATA_PATH,
        NORMAL_VIDEO, ABNORMAL_VIDEO,
        OUTPUT_DIR
    )
