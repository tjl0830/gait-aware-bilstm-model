"""
Latent Space Visualization
===========================

Visualizes the learned latent representations of normal vs abnormal gaits
using dimensionality reduction (t-SNE and PCA).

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
from tensorflow import keras
from tensorflow.keras import models
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import cv2
import mediapipe as mp

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)


def extract_latent_representations(model, data):
    """
    Extract latent space representations from the encoder.
    
    Args:
        model: Trained autoencoder
        data: Input data
        
    Returns:
        Latent representations
    """
    # Create encoder model (input to latent layer)
    encoder = models.Model(
        inputs=model.input,
        outputs=model.get_layer('latent').output
    )
    
    latent_reps = encoder.predict(data, verbose=0)
    return latent_reps


def load_test_videos_features(video_folder, window_size=60):
    """
    Load features from test videos.
    
    Returns:
        normal_windows: List of windows from normal videos
        abnormal_windows: List of windows from abnormal videos
        normal_filenames: List of normal video filenames
        abnormal_filenames: List of abnormal video filenames
    """
    import glob
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    normal_windows = []
    abnormal_windows = []
    normal_filenames = []
    abnormal_filenames = []
    
    video_files = glob.glob(os.path.join(video_folder, '*.mp4')) + \
                  glob.glob(os.path.join(video_folder, '*.avi'))
    
    for video_path in video_files:
        filename = os.path.basename(video_path)
        is_abnormal = 'abnormal' in filename.lower()
        
        cap = cv2.VideoCapture(video_path)
        features = []
        
        while cap.isOpened():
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
        
        if len(features) >= window_size:
            # Create windows with 50% overlap
            features = np.array(features)
            step_size = window_size // 2
            
            for start_idx in range(0, len(features) - window_size + 1, step_size):
                window = features[start_idx:start_idx + window_size]
                
                if is_abnormal:
                    abnormal_windows.append(window)
                    abnormal_filenames.append(filename)
                else:
                    normal_windows.append(window)
                    normal_filenames.append(filename)
    
    pose.close()
    
    return (np.array(normal_windows) if normal_windows else None,
            np.array(abnormal_windows) if abnormal_windows else None,
            normal_filenames, abnormal_filenames)


def normalize_windows(windows, train_data):
    """Normalize windows using training data statistics."""
    train_flat = train_data.reshape(-1, train_data.shape[-1])
    mean = np.mean(train_flat, axis=0)
    std = np.std(train_flat, axis=0)
    return (windows - mean) / std


def visualize_latent_space(model_path, training_data_path, test_video_folder,
                          output_dir='results/explainability'):
    """
    Visualize latent space representations.
    
    Args:
        model_path: Path to trained model
        training_data_path: Path to training data
        test_video_folder: Folder with test videos
        output_dir: Output directory
    """
    print("\n" + "="*80)
    print("Latent Space Visualization")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("\n📦 Loading model...")
    model = keras.models.load_model(model_path)
    
    # Load training data
    print("\n📊 Loading training data...")
    with h5py.File(training_data_path, 'r') as f:
        train_data = np.array(f['train']['windows'])
        val_data = np.array(f['val']['windows'])
    
    # Sample training data (use subset for faster computation)
    train_sample_size = min(100, len(train_data))
    train_sample_indices = np.random.choice(len(train_data), train_sample_size, replace=False)
    train_sample = train_data[train_sample_indices]
    
    print(f"  Using {len(train_sample)} training samples")
    
    # Load test videos
    print(f"\n🎬 Loading test videos from {test_video_folder}...")
    normal_windows, abnormal_windows, normal_files, abnormal_files = \
        load_test_videos_features(test_video_folder)
    
    if normal_windows is None or abnormal_windows is None:
        print("  ❌ Failed to load test videos")
        return
    
    # Normalize test windows
    normal_windows_norm = normalize_windows(normal_windows, train_data)
    abnormal_windows_norm = normalize_windows(abnormal_windows, train_data)
    
    print(f"  ✅ Normal windows: {len(normal_windows_norm)}")
    print(f"  ✅ Abnormal windows: {len(abnormal_windows_norm)}")
    
    # Extract latent representations
    print("\n🔍 Extracting latent representations...")
    train_latent = extract_latent_representations(model, train_sample)
    normal_latent = extract_latent_representations(model, normal_windows_norm)
    abnormal_latent = extract_latent_representations(model, abnormal_windows_norm)
    
    print(f"  Train latent shape: {train_latent.shape}")
    print(f"  Normal latent shape: {normal_latent.shape}")
    print(f"  Abnormal latent shape: {abnormal_latent.shape}")
    
    # Combine all latent representations
    all_latent = np.vstack([train_latent, normal_latent, abnormal_latent])
    labels = ['Training (Normal)'] * len(train_latent) + \
             ['Test (Normal)'] * len(normal_latent) + \
             ['Test (Abnormal)'] * len(abnormal_latent)
    
    # Create visualization
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. PCA 2D
    print("\n📈 Computing PCA...")
    pca_2d = PCA(n_components=2, random_state=42)
    latent_pca_2d = pca_2d.fit_transform(all_latent)
    
    ax1 = fig.add_subplot(gs[0, 0])
    scatter1 = ax1.scatter(latent_pca_2d[:len(train_latent), 0], 
                          latent_pca_2d[:len(train_latent), 1],
                          c='blue', alpha=0.5, s=30, label='Training (Normal)')
    scatter2 = ax1.scatter(latent_pca_2d[len(train_latent):len(train_latent)+len(normal_latent), 0],
                          latent_pca_2d[len(train_latent):len(train_latent)+len(normal_latent), 1],
                          c='green', alpha=0.7, s=50, label='Test (Normal)', marker='s')
    scatter3 = ax1.scatter(latent_pca_2d[len(train_latent)+len(normal_latent):, 0],
                          latent_pca_2d[len(train_latent)+len(normal_latent):, 1],
                          c='red', alpha=0.7, s=50, label='Test (Abnormal)', marker='^')
    
    ax1.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11, fontweight='bold')
    ax1.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11, fontweight='bold')
    ax1.set_title('PCA 2D Projection of Latent Space', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. t-SNE 2D
    print("📈 Computing t-SNE...")
    tsne_2d = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000, verbose=0)
    latent_tsne_2d = tsne_2d.fit_transform(all_latent)
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(latent_tsne_2d[:len(train_latent), 0],
               latent_tsne_2d[:len(train_latent), 1],
               c='blue', alpha=0.5, s=30, label='Training (Normal)')
    ax2.scatter(latent_tsne_2d[len(train_latent):len(train_latent)+len(normal_latent), 0],
               latent_tsne_2d[len(train_latent):len(train_latent)+len(normal_latent), 1],
               c='green', alpha=0.7, s=50, label='Test (Normal)', marker='s')
    ax2.scatter(latent_tsne_2d[len(train_latent)+len(normal_latent):, 0],
               latent_tsne_2d[len(train_latent)+len(normal_latent):, 1],
               c='red', alpha=0.7, s=50, label='Test (Abnormal)', marker='^')
    
    ax2.set_xlabel('t-SNE Dimension 1', fontsize=11, fontweight='bold')
    ax2.set_ylabel('t-SNE Dimension 2', fontsize=11, fontweight='bold')
    ax2.set_title('t-SNE 2D Projection of Latent Space', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. PCA explained variance
    ax3 = fig.add_subplot(gs[0, 2])
    pca_full = PCA(random_state=42)
    pca_full.fit(all_latent)
    cumsum = np.cumsum(pca_full.explained_variance_ratio_)
    
    ax3.plot(range(1, len(cumsum) + 1), cumsum * 100, 'b-', linewidth=2)
    ax3.axhline(y=95, color='r', linestyle='--', label='95% variance')
    ax3.axhline(y=99, color='orange', linestyle='--', label='99% variance')
    ax3.set_xlabel('Number of Components', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Cumulative Explained Variance (%)', fontsize=11, fontweight='bold')
    ax3.set_title('PCA Explained Variance', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Distribution of latent dimensions (first 3 PCs)
    ax4 = fig.add_subplot(gs[1, 0])
    pca_3d = PCA(n_components=3, random_state=42)
    latent_pca_3d = pca_3d.fit_transform(all_latent)
    
    positions = [1, 2, 3]
    box_data = [
        [latent_pca_3d[:len(train_latent), i] for i in range(3)],
        [latent_pca_3d[len(train_latent):len(train_latent)+len(normal_latent), i] for i in range(3)],
        [latent_pca_3d[len(train_latent)+len(normal_latent):, i] for i in range(3)]
    ]
    
    bp1 = ax4.boxplot(box_data[0], positions=[p-0.25 for p in positions], widths=0.2,
                     patch_artist=True, boxprops=dict(facecolor='blue', alpha=0.5))
    bp2 = ax4.boxplot(box_data[1], positions=positions, widths=0.2,
                     patch_artist=True, boxprops=dict(facecolor='green', alpha=0.5))
    bp3 = ax4.boxplot(box_data[2], positions=[p+0.25 for p in positions], widths=0.2,
                     patch_artist=True, boxprops=dict(facecolor='red', alpha=0.5))
    
    ax4.set_xlabel('Principal Component', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Value', fontsize=11, fontweight='bold')
    ax4.set_title('Distribution of Top 3 Principal Components', fontsize=12, fontweight='bold')
    ax4.set_xticks(positions)
    ax4.set_xticklabels(['PC1', 'PC2', 'PC3'])
    ax4.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0]],
              ['Train', 'Test Normal', 'Test Abnormal'])
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Density plot of first PC
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(latent_pca_2d[:len(train_latent), 0], bins=20, alpha=0.5, 
            color='blue', label='Training', density=True)
    ax5.hist(latent_pca_2d[len(train_latent):len(train_latent)+len(normal_latent), 0],
            bins=20, alpha=0.5, color='green', label='Test Normal', density=True)
    ax5.hist(latent_pca_2d[len(train_latent)+len(normal_latent):, 0],
            bins=20, alpha=0.5, color='red', label='Test Abnormal', density=True)
    
    ax5.set_xlabel('PC1 Value', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax5.set_title('Distribution of First Principal Component', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Latent dimension statistics
    ax6 = fig.add_subplot(gs[1, 2])
    
    train_mean = np.mean(train_latent, axis=0)
    normal_mean = np.mean(normal_latent, axis=0)
    abnormal_mean = np.mean(abnormal_latent, axis=0)
    
    # Show top 10 dimensions
    top_dims = np.argsort(np.abs(abnormal_mean - normal_mean))[-10:][::-1]
    
    x = np.arange(len(top_dims))
    width = 0.25
    
    ax6.bar(x - width, train_mean[top_dims], width, label='Training', alpha=0.8, color='blue')
    ax6.bar(x, normal_mean[top_dims], width, label='Test Normal', alpha=0.8, color='green')
    ax6.bar(x + width, abnormal_mean[top_dims], width, label='Test Abnormal', alpha=0.8, color='red')
    
    ax6.set_xlabel('Latent Dimension', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Mean Activation', fontsize=11, fontweight='bold')
    ax6.set_title('Top 10 Discriminative Latent Dimensions', fontsize=12, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels([f'D{d}' for d in top_dims], fontsize=9)
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Latent Space Analysis - BiLSTM Autoencoder', 
                fontsize=16, fontweight='bold', y=0.995)
    
    # Save
    output_path = os.path.join(output_dir, 'latent_space_visualization.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Saved: {output_path}")
    
    # Save numerical results
    results = {
        'pca_explained_variance_ratio': pca_2d.explained_variance_ratio_.tolist(),
        'total_variance_2_components': float(np.sum(pca_2d.explained_variance_ratio_)),
        'latent_dimension': int(train_latent.shape[1]),
        'num_train_samples': int(len(train_latent)),
        'num_normal_test_samples': int(len(normal_latent)),
        'num_abnormal_test_samples': int(len(abnormal_latent))
    }
    
    results_path = os.path.join(output_dir, 'latent_space_analysis.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  ✅ Results saved: {results_path}")
    
    print("\n✅ Latent space visualization complete!")
    print("="*80)
    
    plt.close()


if __name__ == "__main__":
    MODEL_PATH = "models/production/best_model_16landmarks.keras"
    TRAINING_DATA_PATH = "data/processed/training_data_16landmarks.h5"
    TEST_VIDEO_FOLDER = "test_videos"
    OUTPUT_DIR = "results/explainability"
    
    print("="*80)
    print("Latent Space Visualization - GaitAware BiLSTM")
    print("="*80)
    print(f"Model: {MODEL_PATH}")
    print(f"Data: {TRAINING_DATA_PATH}")
    print(f"Test videos: {TEST_VIDEO_FOLDER}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*80)
    
    # Check files
    for path in [MODEL_PATH, TRAINING_DATA_PATH]:
        if not Path(path).exists():
            print(f"\n❌ ERROR: File not found: {path}")
            sys.exit(1)
    
    if not Path(TEST_VIDEO_FOLDER).exists():
        print(f"\n❌ ERROR: Folder not found: {TEST_VIDEO_FOLDER}")
        sys.exit(1)
    
    # Run visualization
    visualize_latent_space(MODEL_PATH, TRAINING_DATA_PATH, TEST_VIDEO_FOLDER, OUTPUT_DIR)
