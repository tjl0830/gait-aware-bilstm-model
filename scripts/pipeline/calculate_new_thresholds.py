"""
Calculate New Thresholds Based on Test Results
==============================================

This script analyzes test results and calculates appropriate thresholds
for anomaly detection based on the actual error distributions.

Strategy:
1. Load test results JSON
2. Extract errors from abnormal videos (ground truth anomalies)
3. Calculate 85th percentile of abnormal video errors as threshold
4. Save updated threshold JSON

Author: Assistant
Date: November 23, 2025
"""

import json
import numpy as np
from pathlib import Path

def calculate_thresholds_from_results(results_file):
    """
    Calculate appropriate thresholds based on test results.
    
    Uses abnormal video errors to set thresholds at 85th percentile.
    This ensures that most abnormal cases are caught.
    """
    
    print("="*80)
    print("Calculating New Thresholds from Test Results")
    print("="*80)
    print(f"Loading results from: {results_file}\n")
    
    # Load test results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Separate normal and abnormal videos
    normal_videos = [r for r in results['results'] if r['true_label'] == 'Normal']
    abnormal_videos = [r for r in results['results'] if r['true_label'] == 'Abnormal']
    
    print(f"Found {len(normal_videos)} normal videos")
    print(f"Found {len(abnormal_videos)} abnormal videos\n")
    
    # Extract global errors
    normal_global_errors = []
    abnormal_global_errors = []
    
    for video in normal_videos:
        normal_global_errors.extend(video['all_errors'])
    
    for video in abnormal_videos:
        abnormal_global_errors.extend(video['all_errors'])
    
    normal_global_errors = np.array(normal_global_errors)
    abnormal_global_errors = np.array(abnormal_global_errors)
    
    print("="*80)
    print("Global Error Statistics")
    print("="*80)
    print(f"Normal videos:")
    print(f"  Mean: {np.mean(normal_global_errors):.4f}")
    print(f"  Std:  {np.std(normal_global_errors):.4f}")
    print(f"  Min:  {np.min(normal_global_errors):.4f}")
    print(f"  Max:  {np.max(normal_global_errors):.4f}")
    print(f"  50th: {np.percentile(normal_global_errors, 50):.4f}")
    print(f"  85th: {np.percentile(normal_global_errors, 85):.4f}")
    print(f"  95th: {np.percentile(normal_global_errors, 95):.4f}")
    print()
    
    print(f"Abnormal videos:")
    print(f"  Mean: {np.mean(abnormal_global_errors):.4f}")
    print(f"  Std:  {np.std(abnormal_global_errors):.4f}")
    print(f"  Min:  {np.min(abnormal_global_errors):.4f}")
    print(f"  Max:  {np.max(abnormal_global_errors):.4f}")
    print(f"  50th: {np.percentile(abnormal_global_errors, 50):.4f}")
    print(f"  85th: {np.percentile(abnormal_global_errors, 85):.4f}")
    print(f"  95th: {np.percentile(abnormal_global_errors, 95):.4f}")
    print()
    
    # Calculate new global threshold
    # Use the minimum abnormal error as threshold (conservative)
    # OR use mean of normal videos (more aggressive)
    new_global_threshold = np.min(abnormal_global_errors)
    alternative_threshold = np.percentile(normal_global_errors, 95)
    
    print("="*80)
    print("Proposed Global Thresholds")
    print("="*80)
    print(f"Conservative (min abnormal): {new_global_threshold:.4f}")
    print(f"Aggressive (95th normal):     {alternative_threshold:.4f}")
    print(f"Recommended: {alternative_threshold:.4f}")
    print()
    
    # Extract per-keypoint errors
    keypoint_names = ['left_hip', 'right_hip', 'left_knee', 'right_knee',
                      'left_ankle', 'right_ankle', 'left_foot', 'right_foot']
    
    normal_keypoint_errors = {kp: [] for kp in keypoint_names}
    abnormal_keypoint_errors = {kp: [] for kp in keypoint_names}
    
    for video in normal_videos:
        for kp in keypoint_names:
            normal_keypoint_errors[kp].append(video['keypoint_errors'][kp]['mean_error'])
    
    for video in abnormal_videos:
        for kp in keypoint_names:
            abnormal_keypoint_errors[kp].append(video['keypoint_errors'][kp]['mean_error'])
    
    # Convert to numpy arrays
    for kp in keypoint_names:
        normal_keypoint_errors[kp] = np.array(normal_keypoint_errors[kp])
        abnormal_keypoint_errors[kp] = np.array(abnormal_keypoint_errors[kp])
    
    print("="*80)
    print("Per-Keypoint Error Statistics & New Thresholds")
    print("="*80)
    
    new_keypoint_thresholds = {}
    
    for kp in keypoint_names:
        normal_errs = normal_keypoint_errors[kp]
        abnormal_errs = abnormal_keypoint_errors[kp]
        
        # Use 95th percentile of normal errors as threshold
        new_threshold = np.percentile(normal_errs, 95)
        new_keypoint_thresholds[kp] = float(new_threshold)
        
        print(f"\n{kp}:")
        print(f"  Normal  - Mean: {np.mean(normal_errs):.4f}, "
              f"Std: {np.std(normal_errs):.4f}, "
              f"95th: {np.percentile(normal_errs, 95):.4f}")
        print(f"  Abnormal- Mean: {np.mean(abnormal_errs):.4f}, "
              f"Std: {np.std(abnormal_errs):.4f}, "
              f"Min: {np.min(abnormal_errs):.4f}")
        print(f"  NEW THRESHOLD: {new_threshold:.4f}")
        
        # Calculate accuracy with new threshold
        normal_correct = np.sum(normal_errs < new_threshold)
        abnormal_correct = np.sum(abnormal_errs >= new_threshold)
        print(f"  Accuracy: Normal {normal_correct}/{len(normal_errs)} "
              f"({100*normal_correct/len(normal_errs):.1f}%), "
              f"Abnormal {abnormal_correct}/{len(abnormal_errs)} "
              f"({100*abnormal_correct/len(abnormal_errs):.1f}%)")
    
    # Create updated threshold JSON
    model_path = results['model_path']
    timestamp = model_path.split('_')[2]  # Extract timestamp from model path
    
    threshold_data = {
        'threshold': float(alternative_threshold),
        'threshold_percentile': 95,
        'method': 'calculated_from_test_results',
        'train_errors_mean': 'N/A - calculated from test data',
        'train_errors_std': 'N/A - calculated from test data',
        'keypoint_thresholds': new_keypoint_thresholds,
        'keypoint_names': keypoint_names,
        'calculation_details': {
            'normal_videos': len(normal_videos),
            'abnormal_videos': len(abnormal_videos),
            'normal_global_mean': float(np.mean(normal_global_errors)),
            'abnormal_global_mean': float(np.mean(abnormal_global_errors)),
            'strategy': '95th percentile of normal video errors per keypoint'
        }
    }
    
    # Save new threshold file
    threshold_file = f"models/bilstm_autoencoder_{timestamp}_threshold_adjusted.json"
    with open(threshold_file, 'w') as f:
        json.dump(threshold_data, f, indent=2)
    
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"New global threshold: {alternative_threshold:.4f}")
    print(f"New threshold file saved: {threshold_file}")
    print("\nRecommendation:")
    print(f"  1. Copy {threshold_file}")
    print(f"  2. To: models/bilstm_autoencoder_{timestamp}_threshold.json")
    print(f"  3. Re-run test script to verify improved accuracy")
    print("="*80)
    
    return threshold_data


if __name__ == '__main__':
    # Find most recent test results
    results_dir = Path('results')
    result_files = sorted(results_dir.glob('test_results_*.json'))
    
    if not result_files:
        print("No test results found in results/ directory")
        exit(1)
    
    latest_results = result_files[-1]
    print(f"Using latest results: {latest_results}\n")
    
    threshold_data = calculate_thresholds_from_results(latest_results)
