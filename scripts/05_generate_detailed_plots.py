"""
Generate Detailed Visualization Plots from Test Results
=======================================================

This script reads JSON results from 04_test_inference.py and generates
5 separate, high-quality plots for thesis presentation:

1. Error Comparison (Box + Violin plot)
2. Per-Video Results (Bar chart with color coding)
3. Error Distribution (Overlapping histograms)
4. Confusion Matrix (Large, annotated)
5. Timeline (Error progression across all videos)

Usage:
    python scripts/05_generate_detailed_plots.py

Author: Generated for Thesis Project
Date: November 10, 2025
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

# Set style for professional plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']


def find_latest_results(results_folder="results"):
    """Find the most recent test results JSON file."""
    results_path = Path(results_folder)
    json_files = list(results_path.glob("test_results_*.json"))
    
    if not json_files:
        print(f"❌ No test results found in {results_folder}/")
        print("   Please run 04_test_inference.py first!")
        return None
    
    # Sort by modification time and get latest
    latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
    return latest_file


def load_results(json_path):
    """Load test results from JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def create_output_folder(results_folder="results"):
    """Create timestamped folder for detailed plots."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join(results_folder, f"detailed_plots_{timestamp}")
    os.makedirs(output_folder, exist_ok=True)
    return output_folder


def plot_1_error_comparison(data, output_folder):
    """
    Plot 1: Error Comparison (Box + Violin Plot)
    Shows distribution of mean errors for Normal vs Abnormal videos
    """
    print("  📊 Generating Plot 1: Error Comparison...")
    
    results = data['results']
    threshold = data['threshold']
    
    # Separate by true label
    normal_errors = [r['mean_error'] for r in results if r['true_label'] == 'Normal']
    abnormal_errors = [r['mean_error'] for r in results if r['true_label'] == 'Abnormal']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Subplot 1: Box Plot
    plot_data = []
    plot_labels = []
    plot_colors = []
    
    if normal_errors:
        plot_data.append(normal_errors)
        plot_labels.append(f'Normal\n(n={len(normal_errors)})')
        plot_colors.append('#4CAF50')  # Green
    
    if abnormal_errors:
        plot_data.append(abnormal_errors)
        plot_labels.append(f'Abnormal\n(n={len(abnormal_errors)})')
        plot_colors.append('#F44336')  # Red
    
    bp = ax1.boxplot(plot_data, labels=plot_labels, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], plot_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.axhline(y=threshold, color='#FF5722', linestyle='--', linewidth=2.5, 
                label=f'Threshold = {threshold:.4f}', zorder=10)
    ax1.set_ylabel('Mean Reconstruction Error', fontsize=13, fontweight='bold')
    ax1.set_title('Box Plot: Error Distribution by True Label', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, loc='upper right')
    ax1.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    
    # Subplot 2: Violin Plot
    positions = []
    if normal_errors:
        parts = ax2.violinplot([normal_errors], positions=[1], widths=0.7, 
                               showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('#4CAF50')
            pc.set_alpha(0.7)
        positions.append(1)
    
    if abnormal_errors:
        parts = ax2.violinplot([abnormal_errors], positions=[2], widths=0.7,
                               showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('#F44336')
            pc.set_alpha(0.7)
        positions.append(2)
    
    ax2.axhline(y=threshold, color='#FF5722', linestyle='--', linewidth=2.5, 
                label=f'Threshold = {threshold:.4f}', zorder=10)
    ax2.set_ylabel('Mean Reconstruction Error', fontsize=13, fontweight='bold')
    ax2.set_title('Violin Plot: Error Density by True Label', fontsize=14, fontweight='bold')
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels([f'Normal\n(n={len(normal_errors)})', 
                         f'Abnormal\n(n={len(abnormal_errors)})'])
    ax2.legend(fontsize=11, loc='upper right')
    ax2.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    
    plt.tight_layout()
    output_path = os.path.join(output_folder, 'plot_1_error_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"     ✅ Saved: plot_1_error_comparison.png")


def plot_2_per_video_results(data, output_folder):
    """
    Plot 2: Per-Video Results (Bar Chart)
    Shows individual video errors with color coding for correct/incorrect predictions
    """
    print("  📊 Generating Plot 2: Per-Video Results...")
    
    results = data['results']
    threshold = data['threshold']
    
    fig, ax = plt.subplots(figsize=(16, 7))
    
    # Prepare data
    filenames = [r['filename'][:20] for r in results]  # Truncate long names
    errors = [r['mean_error'] for r in results]
    
    # Color coding: Green = correct, Red = incorrect
    colors = ['#4CAF50' if r['is_correct'] else '#F44336' for r in results]
    
    # Create bars
    bars = ax.bar(range(len(results)), errors, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.2)
    
    # Add threshold line
    ax.axhline(y=threshold, color='#FF5722', linestyle='--', linewidth=2.5, 
               label=f'Threshold = {threshold:.4f}', zorder=10)
    
    # Add labels on bars showing true label
    for i, (bar, result) in enumerate(zip(bars, results)):
        height = bar.get_height()
        label = 'N' if result['true_label'] == 'Normal' else 'A'
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                label, ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Video', fontsize=13, fontweight='bold')
    ax.set_ylabel('Mean Reconstruction Error', fontsize=13, fontweight='bold')
    ax.set_title('Per-Video Reconstruction Errors (Green=Correct, Red=Incorrect, N=Normal, A=Abnormal)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(filenames, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=1, axis='y')
    
    plt.tight_layout()
    output_path = os.path.join(output_folder, 'plot_2_per_video_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"     ✅ Saved: plot_2_per_video_results.png")


def plot_3_error_distribution(data, output_folder):
    """
    Plot 3: Error Distribution (Overlapping Histograms)
    Shows distribution of all window errors for Normal vs Abnormal
    """
    print("  📊 Generating Plot 3: Error Distribution...")
    
    results = data['results']
    threshold = data['threshold']
    
    # Collect all errors
    all_normal_errors = []
    all_abnormal_errors = []
    
    for result in results:
        if result['true_label'] == 'Normal':
            all_normal_errors.extend(result['all_errors'])
        else:
            all_abnormal_errors.extend(result['all_errors'])
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot histograms
    if all_normal_errors:
        ax.hist(all_normal_errors, bins=50, alpha=0.6, color='#4CAF50', 
                label=f'Normal (n={len(all_normal_errors)} windows)', 
                density=True, edgecolor='black', linewidth=0.5)
    
    if all_abnormal_errors:
        ax.hist(all_abnormal_errors, bins=50, alpha=0.6, color='#F44336', 
                label=f'Abnormal (n={len(all_abnormal_errors)} windows)', 
                density=True, edgecolor='black', linewidth=0.5)
    
    # Add threshold line
    ax.axvline(x=threshold, color='#FF5722', linestyle='--', linewidth=3, 
               label=f'Threshold = {threshold:.4f}', zorder=10)
    
    # Add statistics text
    if all_normal_errors:
        normal_mean = np.mean(all_normal_errors)
        normal_std = np.std(all_normal_errors)
        ax.axvline(x=normal_mean, color='#2E7D32', linestyle=':', linewidth=2, 
                   alpha=0.7, label=f'Normal Mean = {normal_mean:.4f}')
    
    if all_abnormal_errors:
        abnormal_mean = np.mean(all_abnormal_errors)
        abnormal_std = np.std(all_abnormal_errors)
        ax.axvline(x=abnormal_mean, color='#C62828', linestyle=':', linewidth=2, 
                   alpha=0.7, label=f'Abnormal Mean = {abnormal_mean:.4f}')
    
    ax.set_xlabel('Reconstruction Error', fontsize=13, fontweight='bold')
    ax.set_ylabel('Density', fontsize=13, fontweight='bold')
    ax.set_title('Distribution of All Window Reconstruction Errors', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    
    plt.tight_layout()
    output_path = os.path.join(output_folder, 'plot_3_error_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"     ✅ Saved: plot_3_error_distribution.png")


def plot_4_confusion_matrix(data, output_folder):
    """
    Plot 4: Confusion Matrix (Large, Annotated)
    Shows classification performance in matrix form
    """
    print("  📊 Generating Plot 4: Confusion Matrix...")
    
    results = data['results']
    
    # Separate by true label
    normal_results = [r for r in results if r['true_label'] == 'Normal']
    abnormal_results = [r for r in results if r['true_label'] == 'Abnormal']
    
    # Calculate confusion matrix
    true_positives = sum(1 for r in abnormal_results if r['predicted_label'] == 'Abnormal')
    false_negatives = sum(1 for r in abnormal_results if r['predicted_label'] == 'Normal')
    true_negatives = sum(1 for r in normal_results if r['predicted_label'] == 'Normal')
    false_positives = sum(1 for r in normal_results if r['predicted_label'] == 'Abnormal')
    
    cm = np.array([[true_negatives, false_positives],
                   [false_negatives, true_positives]])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'],
                cbar_kws={'label': 'Count'},
                annot_kws={'size': 20, 'weight': 'bold'},
                linewidths=2, linecolor='black')
    
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    
    accuracy = data['accuracy']
    total_videos = data['total_videos']
    correct_predictions = data['correct_predictions']
    title = f'Confusion Matrix\n'
    title += f'Accuracy: {accuracy:.1f}% ({correct_predictions}/{total_videos})\n'
    title += f'Normal: {true_negatives}/{len(normal_results)} | '
    title += f'Abnormal: {true_positives}/{len(abnormal_results)}'
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    output_path = os.path.join(output_folder, 'plot_4_confusion_matrix.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"     ✅ Saved: plot_4_confusion_matrix.png")


def plot_5_timeline(data, output_folder):
    """
    Plot 5: Timeline (Error Progression)
    Shows how reconstruction error changes throughout each video
    """
    print("  📊 Generating Plot 5: Timeline...")
    
    results = data['results']
    threshold = data['threshold']
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot error progression for each video
    current_frame = 0
    video_boundaries = []
    
    for i, result in enumerate(results):
        errors = result['all_errors']
        frames = range(current_frame, current_frame + len(errors))
        
        # Color by true label
        color = '#4CAF50' if result['true_label'] == 'Normal' else '#F44336'
        label = result['true_label'] if i == 0 or result['true_label'] != results[i-1]['true_label'] else None
        
        # Plot line with semi-transparency
        ax.plot(frames, errors, color=color, alpha=0.6, linewidth=1.5, label=label)
        
        # Mark video boundaries
        video_boundaries.append(current_frame)
        current_frame += len(errors)
    
    video_boundaries.append(current_frame)
    
    # Add threshold line
    ax.axhline(y=threshold, color='#FF5722', linestyle='--', linewidth=2.5, 
               label=f'Threshold = {threshold:.4f}', zorder=10)
    
    # Add vertical lines at video boundaries
    for boundary in video_boundaries[1:-1]:
        ax.axvline(x=boundary, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    
    # Add video labels
    for i, result in enumerate(results):
        mid_point = (video_boundaries[i] + video_boundaries[i+1]) / 2
        ax.text(mid_point, ax.get_ylim()[1] * 0.95, result['filename'][:10], 
                rotation=90, ha='center', va='top', fontsize=8, alpha=0.7)
    
    ax.set_xlabel('Window Index (across all videos)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Reconstruction Error', fontsize=13, fontweight='bold')
    ax.set_title('Timeline: Reconstruction Error Progression Across All Test Videos', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
    
    plt.tight_layout()
    output_path = os.path.join(output_folder, 'plot_5_timeline.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"     ✅ Saved: plot_5_timeline.png")


def generate_summary_report(data, output_folder):
    """Generate a text summary report."""
    print("  📄 Generating summary report...")
    
    results = data['results']
    total_videos = data['total_videos']
    correct_predictions = data['correct_predictions']
    accuracy = data['accuracy']
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("DETAILED TEST RESULTS SUMMARY")
    report_lines.append("="*80)
    report_lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Source: {data.get('source_file', 'N/A')}")
    report_lines.append(f"\n{'='*80}")
    report_lines.append("OVERALL PERFORMANCE")
    report_lines.append("="*80)
    report_lines.append(f"Total Videos Tested: {total_videos}")
    report_lines.append(f"Correct Predictions: {correct_predictions}")
    report_lines.append(f"Incorrect Predictions: {total_videos - correct_predictions}")
    report_lines.append(f"Accuracy: {accuracy:.2f}%")
    report_lines.append(f"Threshold Used: {data['threshold']:.6f}")
    
    report_lines.append(f"\n{'='*80}")
    report_lines.append("PER-VIDEO RESULTS")
    report_lines.append("="*80)
    
    for i, result in enumerate(results, 1):
        status = "[CORRECT]" if result['is_correct'] else "[INCORRECT]"
        report_lines.append(f"\n{i}. {result['filename']}")
        report_lines.append(f"   True Label: {result['true_label']}")
        report_lines.append(f"   Predicted: {result['predicted_label']} {status}")
        report_lines.append(f"   Mean Error: {result['mean_error']:.6f}")
        report_lines.append(f"   Std Dev: {result['std_error']:.6f}")
        report_lines.append(f"   Min Error: {result['min_error']:.6f}")
        report_lines.append(f"   Max Error: {result['max_error']:.6f}")
        report_lines.append(f"   Windows: {result['num_windows']}")
    
    report_lines.append(f"\n{'='*80}")
    report_lines.append("END OF REPORT")
    report_lines.append("="*80)
    
    report_path = os.path.join(output_folder, 'summary_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"     ✅ Saved: summary_report.txt")


def main():
    """Main function to generate all detailed plots."""
    print("\n" + "="*80)
    print("📊 DETAILED PLOT GENERATOR")
    print("="*80)
    
    # Find latest results
    print("\n🔍 Finding latest test results...")
    json_path = find_latest_results()
    
    if json_path is None:
        return
    
    print(f"   ✅ Found: {json_path.name}")
    
    # Load results
    print("\n📖 Loading results...")
    data = load_results(json_path)
    data['source_file'] = json_path.name
    print(f"   ✅ Loaded {len(data['results'])} test results")
    
    # Create output folder
    print("\n📁 Creating output folder...")
    output_folder = create_output_folder()
    print(f"   ✅ Created: {output_folder}/")
    
    # Generate all plots
    print("\n🎨 Generating detailed plots...")
    plot_1_error_comparison(data, output_folder)
    plot_2_per_video_results(data, output_folder)
    plot_3_error_distribution(data, output_folder)
    plot_4_confusion_matrix(data, output_folder)
    plot_5_timeline(data, output_folder)
    
    # Generate summary report
    generate_summary_report(data, output_folder)
    
    print("\n" + "="*80)
    print("✅ ALL PLOTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📁 Output folder: {output_folder}/")
    print("\n📊 Generated files:")
    print("   1. plot_1_error_comparison.png (Box + Violin plots)")
    print("   2. plot_2_per_video_results.png (Bar chart)")
    print("   3. plot_3_error_distribution.png (Histograms)")
    print("   4. plot_4_confusion_matrix.png (Confusion matrix)")
    print("   5. plot_5_timeline.png (Error progression)")
    print("   6. summary_report.txt (Text summary)")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
