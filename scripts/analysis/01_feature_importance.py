"""
Feature Importance Analysis for BiLSTM Autoencoder
===================================================

Analyzes which landmarks/features contribute most to abnormal gait detection.

Methods:
1. Reconstruction error by feature
2. Feature-wise variance analysis
3. Correlation with final classification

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

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)


# Feature names (16 features from 8 landmarks)
FEATURE_NAMES = [
    'Left Hip X', 'Left Hip Y',
    'Right Hip X', 'Right Hip Y',
    'Left Knee X', 'Left Knee Y',
    'Right Knee X', 'Right Knee Y',
    'Left Ankle X', 'Left Ankle Y',
    'Right Ankle X', 'Right Ankle Y',
    'Left Foot X', 'Left Foot Y',
    'Right Foot X', 'Right Foot Y'
]

LANDMARK_GROUPS = {
    'Hip': [0, 1, 2, 3],
    'Knee': [4, 5, 6, 7],
    'Ankle': [8, 9, 10, 11],
    'Foot': [12, 13, 14, 15]
}


def calculate_feature_wise_errors(model, data):
    """
    Calculate reconstruction error for each feature independently.
    
    Args:
        model: Trained autoencoder
        data: Input data (num_samples, sequence_length, num_features)
        
    Returns:
        Array of shape (num_features,) with mean error per feature
    """
    reconstructions = model.predict(data, verbose=0)
    
    # Calculate error for each feature across all samples and timesteps
    feature_errors = np.mean(np.abs(data - reconstructions), axis=(0, 1))
    
    return feature_errors


def analyze_feature_importance(model_path, training_data_path, output_dir='results/explainability'):
    """
    Analyze and visualize feature importance.
    
    Args:
        model_path: Path to trained model
        training_data_path: Path to training data HDF5
        output_dir: Output directory for plots
    """
    print("\n" + "="*80)
    print("Feature Importance Analysis")
    print("="*80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("\n📦 Loading model...")
    model = keras.models.load_model(model_path)
    print(f"  ✅ Model loaded: {model_path}")
    
    # Load data
    print("\n📊 Loading training data...")
    with h5py.File(training_data_path, 'r') as f:
        train_data = np.array(f['train']['windows'])
        val_data = np.array(f['val']['windows'])
        test_data = np.array(f['test']['windows'])
    
    print(f"  Train: {train_data.shape}")
    print(f"  Val: {val_data.shape}")
    print(f"  Test: {test_data.shape}")
    
    # Calculate feature-wise errors
    print("\n🔍 Calculating feature-wise reconstruction errors...")
    train_feature_errors = calculate_feature_wise_errors(model, train_data)
    val_feature_errors = calculate_feature_wise_errors(model, val_data)
    test_feature_errors = calculate_feature_wise_errors(model, test_data)
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Feature-wise errors (bar plot)
    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(len(FEATURE_NAMES))
    width = 0.25
    
    ax1.bar(x - width, train_feature_errors, width, label='Train', alpha=0.8, color='blue')
    ax1.bar(x, val_feature_errors, width, label='Val', alpha=0.8, color='orange')
    ax1.bar(x + width, test_feature_errors, width, label='Test', alpha=0.8, color='green')
    
    ax1.set_xlabel('Features', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax1.set_title('Feature-wise Reconstruction Errors', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(FEATURE_NAMES, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Landmark group comparison
    ax2 = fig.add_subplot(gs[1, 0])
    group_errors = {}
    for group_name, indices in LANDMARK_GROUPS.items():
        group_errors[group_name] = np.mean(train_feature_errors[indices])
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    ax2.bar(group_errors.keys(), group_errors.values(), color=colors, alpha=0.8)
    ax2.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax2.set_title('Error by Landmark Group (Training Set)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (group, error) in enumerate(group_errors.items()):
        ax2.text(i, error, f'{error:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: X vs Y coordinate comparison
    ax3 = fig.add_subplot(gs[1, 1])
    x_coords_errors = train_feature_errors[::2]  # Even indices (X coords)
    y_coords_errors = train_feature_errors[1::2]  # Odd indices (Y coords)
    
    x_pos = np.arange(len(x_coords_errors))
    ax3.bar(x_pos - 0.2, x_coords_errors, 0.4, label='X coordinates', alpha=0.8, color='skyblue')
    ax3.bar(x_pos + 0.2, y_coords_errors, 0.4, label='Y coordinates', alpha=0.8, color='coral')
    
    ax3.set_xlabel('Landmark', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax3.set_title('X vs Y Coordinate Errors', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(['Hip L', 'Hip R', 'Knee L', 'Knee R', 
                         'Ankle L', 'Ankle R', 'Foot L', 'Foot R'], 
                        rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Feature correlation heatmap
    ax4 = fig.add_subplot(gs[2, 0])
    
    # Calculate feature correlations from reconstruction errors
    all_data = np.concatenate([train_data, val_data, test_data], axis=0)
    all_reconstructions = model.predict(all_data, verbose=0)
    all_errors = np.abs(all_data - all_reconstructions)
    
    # Average over time dimension
    error_per_sample_feature = np.mean(all_errors, axis=1)  # (num_samples, num_features)
    
    # Calculate correlation matrix
    correlation_matrix = np.corrcoef(error_per_sample_feature.T)
    
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0,
                xticklabels=FEATURE_NAMES, yticklabels=FEATURE_NAMES,
                ax=ax4, cbar_kws={'label': 'Correlation'})
    ax4.set_title('Feature Error Correlation Matrix', fontsize=14, fontweight='bold')
    plt.setp(ax4.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    plt.setp(ax4.get_yticklabels(), rotation=0, fontsize=8)
    
    # Plot 5: Top 5 most important features
    ax5 = fig.add_subplot(gs[2, 1])
    
    # Importance = average error across all sets
    avg_errors = (train_feature_errors + val_feature_errors + test_feature_errors) / 3
    sorted_indices = np.argsort(avg_errors)[::-1][:5]
    
    top_features = [FEATURE_NAMES[i] for i in sorted_indices]
    top_errors = [avg_errors[i] for i in sorted_indices]
    
    colors_top = ['#FF4136', '#FF851B', '#FFDC00', '#2ECC40', '#0074D9']
    ax5.barh(top_features, top_errors, color=colors_top, alpha=0.8)
    ax5.set_xlabel('Average MAE', fontsize=12, fontweight='bold')
    ax5.set_title('Top 5 Most Important Features', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (feature, error) in enumerate(zip(top_features, top_errors)):
        ax5.text(error, i, f' {error:.4f}', va='center', fontweight='bold')
    
    plt.suptitle('Feature Importance Analysis - BiLSTM Autoencoder', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # Save plot
    output_path = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Visualization saved: {output_path}")
    
    # Save numerical results
    results = {
        'feature_names': FEATURE_NAMES,
        'train_errors': train_feature_errors.tolist(),
        'val_errors': val_feature_errors.tolist(),
        'test_errors': test_feature_errors.tolist(),
        'average_errors': avg_errors.tolist(),
        'landmark_group_errors': {k: float(v) for k, v in group_errors.items()},
        'top_5_features': [
            {'feature': FEATURE_NAMES[i], 'error': float(avg_errors[i])}
            for i in sorted_indices[:5]
        ]
    }
    
    results_path = os.path.join(output_dir, 'feature_importance.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  ✅ Results saved: {results_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("Summary: Top 5 Most Important Features")
    print("="*80)
    for i, idx in enumerate(sorted_indices[:5], 1):
        print(f"  {i}. {FEATURE_NAMES[idx]}: {avg_errors[idx]:.6f}")
    
    print("\n" + "="*80)
    print("Summary: Landmark Group Importance")
    print("="*80)
    sorted_groups = sorted(group_errors.items(), key=lambda x: x[1], reverse=True)
    for group, error in sorted_groups:
        print(f"  {group}: {error:.6f}")
    
    print("\n✅ Feature importance analysis complete!")
    print("="*80)
    
    plt.close()


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "models/production/best_model_16landmarks.keras"
    TRAINING_DATA_PATH = "data/processed/training_data_16landmarks.h5"
    OUTPUT_DIR = "results/explainability"
    
    print("="*80)
    print("Feature Importance Analysis - GaitAware BiLSTM")
    print("="*80)
    print(f"Model: {MODEL_PATH}")
    print(f"Data: {TRAINING_DATA_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*80)
    
    # Check files exist
    if not Path(MODEL_PATH).exists():
        print(f"\n❌ ERROR: Model not found: {MODEL_PATH}")
        sys.exit(1)
    
    if not Path(TRAINING_DATA_PATH).exists():
        print(f"\n❌ ERROR: Training data not found: {TRAINING_DATA_PATH}")
        sys.exit(1)
    
    # Run analysis
    analyze_feature_importance(MODEL_PATH, TRAINING_DATA_PATH, OUTPUT_DIR)
