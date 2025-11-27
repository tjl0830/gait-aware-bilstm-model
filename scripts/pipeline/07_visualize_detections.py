"""
Visualize Detection on Videos
==============================

This script overlays detection information on test videos:
1. Shows ankle landmarks (left and right)
2. Displays real-time reconstruction error
3. Shows classification result (Normal/Abnormal)
4. Color-codes by threshold (Green=Normal, Red=Abnormal)
5. Generates annotated videos for presentation

Usage:
    python scripts/06_visualize_detection.py

Author: Generated for Thesis Project
Date: November 10, 2025
"""

import os
import sys

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings('ignore')

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)

import json
import numpy as np
import cv2
import h5py
import mediapipe as mp
from pathlib import Path
from datetime import datetime
from tensorflow import keras
from scipy.ndimage import convolve1d


class VideoVisualizer:
    """Handles video visualization with detection overlays."""
    
    def __init__(self, model_path, threshold_path, training_data_path):
        """Initialize the visualizer with model and normalization parameters."""
        print("🔧 Initializing visualizer...")
        
        # Load model
        print(f"   Loading model: {os.path.basename(model_path)}")
        self.model = keras.models.load_model(model_path)
        
        # Load threshold
        print(f"   Loading threshold: {os.path.basename(threshold_path)}")
        with open(threshold_path, 'r') as f:
            threshold_data = json.load(f)
            self.threshold = threshold_data['threshold']
        
        # Load window size from training data
        print(f"   Loading training configuration...")
        with h5py.File(training_data_path, 'r') as f:
            # Get window size
            self.window_size = f.attrs['window_size']
        
        print(f"   Window size: {self.window_size}")
        print(f"   Normalization: Hip-centered with limb length scaling")
        
        # Initialize MediaPipe
        print("   Initializing MediaPipe BlazePose...")
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Landmark indices
        self.LEFT_ANKLE = 27
        self.RIGHT_ANKLE = 28
        
        print("   ✅ Visualizer initialized!")
    
    def extract_features_from_frame(self, frame):
        """Extract ankle coordinates from a single frame."""
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.pose.process(frame_rgb)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Extract ankle coordinates
            left_ankle = landmarks[self.LEFT_ANKLE]
            right_ankle = landmarks[self.RIGHT_ANKLE]
            
            features = np.array([
                left_ankle.x,
                left_ankle.y,
                right_ankle.x,
                right_ankle.y
            ])
            
            return features, (left_ankle, right_ankle)
        
        return None, (None, None)
    
    def interpolate_features(self, features):
        """Interpolate missing features and apply smoothing."""
        features = np.array(features)
        
        # Interpolate NaN values
        for i in range(features.shape[1]):
            column = features[:, i]
            nan_mask = np.isnan(column)
            
            if nan_mask.any():
                valid_indices = np.where(~nan_mask)[0]
                if len(valid_indices) > 0:
                    column[nan_mask] = np.interp(
                        np.where(nan_mask)[0],
                        valid_indices,
                        column[valid_indices]
                    )
                else:
                    column[nan_mask] = 0.5
        
        # Apply 5-frame smoothing
        kernel = np.ones(5) / 5
        for i in range(features.shape[1]):
            features[:, i] = convolve1d(features[:, i], kernel, mode='nearest')
        
        return features
    
    def normalize_features(self, features):
        """
        Z-score normalization per video (per-feature standardization).
        
        Normalizes each feature (x, y coordinate) independently using:
        normalized = (value - mean) / std
        
        This preserves gait abnormalities while removing scale differences.
        """
        # Calculate mean and std for each feature across all frames
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        
        # Avoid division by zero
        std[std == 0] = 1.0
        
        # Z-score normalization
        normalized = (features - mean) / std
        
        return normalized
    
    def calculate_errors(self, features):
        """Calculate reconstruction errors for windows."""
        sequence_length = self.window_size
        stride = 10
        num_frames = len(features)
        
        if num_frames < sequence_length:
            return [], []
        
        errors = []
        window_indices = []
        
        for start in range(0, num_frames - sequence_length + 1, stride):
            end = start + sequence_length
            window = features[start:end]
            window = np.expand_dims(window, axis=0)
            
            # Get reconstruction
            reconstruction = self.model.predict(window, verbose=0)
            
            # Calculate MSE
            mse = np.mean((window - reconstruction) ** 2)
            errors.append(mse)
            window_indices.append((start, end))
        
        return errors, window_indices
    
    def draw_landmarks(self, frame, left_ankle, right_ankle, is_detected):
        """Draw ankle landmarks on frame."""
        h, w = frame.shape[:2]
        
        if left_ankle and right_ankle:
            # Convert normalized coordinates to pixels
            left_x, left_y = int(left_ankle.x * w), int(left_ankle.y * h)
            right_x, right_y = int(right_ankle.x * w), int(right_ankle.y * h)
            
            # Color based on detection
            color = (0, 255, 0) if is_detected else (0, 0, 255)  # Green if detected, red if not
            
            # Draw circles for ankles
            cv2.circle(frame, (left_x, left_y), 10, color, -1)
            cv2.circle(frame, (right_x, right_y), 10, color, -1)
            
            # Draw line connecting ankles
            cv2.line(frame, (left_x, left_y), (right_x, right_y), color, 3)
            
            # Add labels
            cv2.putText(frame, "L", (left_x - 20, left_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, "R", (right_x + 10, right_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def add_info_overlay(self, frame, frame_idx, total_frames, current_error, 
                         mean_error, prediction, true_label, is_correct):
        """Add information overlay to frame."""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay panel
        overlay = frame.copy()
        panel_height = 180
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Progress bar
        progress = frame_idx / total_frames
        bar_width = w - 40
        bar_height = 20
        cv2.rectangle(frame, (20, 20), (20 + bar_width, 20 + bar_height), (100, 100, 100), -1)
        cv2.rectangle(frame, (20, 20), (20 + int(bar_width * progress), 20 + bar_height), 
                     (0, 255, 0), -1)
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", 
                   (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Error information
        y_pos = 60
        cv2.putText(frame, f"Current Error: {current_error:.4f}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_pos += 30
        cv2.putText(frame, f"Mean Error: {mean_error:.4f}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_pos += 30
        cv2.putText(frame, f"Threshold: {self.threshold:.4f}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Classification result
        y_pos += 40
        result_color = (0, 255, 0) if is_correct else (0, 0, 255)
        status = "CORRECT" if is_correct else "INCORRECT"
        
        cv2.putText(frame, f"True: {true_label} | Predicted: {prediction}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_pos += 30
        cv2.putText(frame, f"Status: {status}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2)
        
        # Threshold indicator (right side)
        threshold_y = 60
        if mean_error > self.threshold:
            cv2.putText(frame, "ABNORMAL", 
                       (w - 200, threshold_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        else:
            cv2.putText(frame, "NORMAL", 
                       (w - 200, threshold_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        
        return frame
    
    def process_video(self, video_path, true_label, output_folder):
        """Process a video and create annotated version."""
        video_name = os.path.basename(video_path)
        print(f"\n📹 Processing: {video_name}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"   ❌ Failed to open video: {video_path}")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"   Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
        
        # Setup output video
        output_name = f"annotated_{video_name.replace('.avi', '.mp4').replace('.mp4', '.mp4')}"
        output_path = os.path.join(output_folder, output_name)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Extract features from all frames
        print("   Extracting features...")
        all_features = []
        all_landmarks = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            features, (left_ankle, right_ankle) = self.extract_features_from_frame(frame)
            
            if features is not None:
                all_features.append(features)
            else:
                all_features.append(np.full(4, np.nan))
            
            all_landmarks.append((left_ankle, right_ankle))
            frame_idx += 1
        
        cap.release()
        
        print(f"   Processed {frame_idx} frames")
        
        # Interpolate and normalize
        print("   Preprocessing features...")
        all_features = self.interpolate_features(all_features)
        normalized_features = self.normalize_features(all_features)
        
        # Calculate errors
        print("   Calculating reconstruction errors...")
        errors, window_indices = self.calculate_errors(normalized_features)
        
        if not errors:
            print("   ⚠️  Video too short for analysis")
            out.release()
            return None
        
        mean_error = np.mean(errors)
        prediction = "Abnormal" if mean_error > self.threshold else "Normal"
        is_correct = (prediction == true_label)
        
        print(f"   Mean Error: {mean_error:.4f}")
        print(f"   Prediction: {prediction}")
        print(f"   True Label: {true_label}")
        print(f"   Status: {'✅ CORRECT' if is_correct else '❌ INCORRECT'}")
        
        # Map frame indices to errors
        frame_errors = np.zeros(frame_idx)
        for error, (start, end) in zip(errors, window_indices):
            frame_errors[start:end] = error
        
        # Reopen video for annotation
        print("   Generating annotated video...")
        cap = cv2.VideoCapture(video_path)
        
        for i in range(frame_idx):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get landmarks for this frame
            left_ankle, right_ankle = all_landmarks[i]
            
            # Draw landmarks
            frame = self.draw_landmarks(frame, left_ankle, right_ankle, 
                                       left_ankle is not None)
            
            # Add info overlay
            current_error = frame_errors[i]
            frame = self.add_info_overlay(frame, i + 1, frame_idx, current_error,
                                         mean_error, prediction, true_label, is_correct)
            
            # Write frame
            out.write(frame)
            
            # Progress indicator
            if (i + 1) % 50 == 0:
                progress = (i + 1) / frame_idx * 100
                print(f"      Progress: {progress:.1f}%", end='\r')
        
        print(f"      Progress: 100.0%")
        
        cap.release()
        out.release()
        
        print(f"   ✅ Saved: {output_name}")
        
        return {
            'filename': video_name,
            'output_file': output_name,
            'true_label': true_label,
            'predicted_label': prediction,
            'is_correct': is_correct,
            'mean_error': float(mean_error),
            'num_frames': frame_idx,
            'num_windows': len(errors)
        }


def main():
    """Main function to visualize all test videos."""
    print("\n" + "="*80)
    print("📹 VIDEO DETECTION VISUALIZER")
    print("="*80)
    
    # Configuration
    VIDEO_FOLDER = "test_videos"
    MODEL_PATH = "models/bilstm_autoencoder_20251110_163715_best.keras"
    THRESHOLD_PATH = "models/bilstm_autoencoder_20251110_163715_threshold.json"
    TRAINING_DATA_PATH = "data/gpjatk_training_data.h5"
    OUTPUT_FOLDER = "results/annotated_videos"
    
    # Create output folder
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Initialize visualizer
    visualizer = VideoVisualizer(MODEL_PATH, THRESHOLD_PATH, TRAINING_DATA_PATH)
    
    # Get video files
    video_files = []
    for ext in ['*.mp4', '*.avi']:
        video_files.extend(Path(VIDEO_FOLDER).glob(ext))
    
    video_files = sorted(video_files)
    
    if not video_files:
        print(f"\n❌ No videos found in {VIDEO_FOLDER}/")
        return
    
    print(f"\n📂 Found {len(video_files)} videos to process")
    
    # Determine true labels
    results = []
    for video_path in video_files:
        video_name = video_path.name.lower()
        
        # Infer true label from filename
        if 'abnormal' in video_name or 'parkinson' in video_name or \
           'diplegic' in video_name or 'hemiplegic' in video_name or \
           'neuropathic' in video_name:
            true_label = 'Abnormal'
        else:
            true_label = 'Normal'
        
        # Process video
        result = visualizer.process_video(str(video_path), true_label, OUTPUT_FOLDER)
        if result:
            results.append(result)
    
    # Save summary
    summary = {
        'timestamp': timestamp,
        'total_videos': len(results),
        'correct_predictions': sum(1 for r in results if r['is_correct']),
        'results': results
    }
    
    summary_path = os.path.join(OUTPUT_FOLDER, f'visualization_summary_{timestamp}.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, indent=2, fp=f)
    
    print("\n" + "="*80)
    print("✅ VISUALIZATION COMPLETE!")
    print("="*80)
    print(f"\n📁 Output folder: {OUTPUT_FOLDER}/")
    print(f"📊 Summary: {os.path.basename(summary_path)}")
    print(f"\n📹 Generated {len(results)} annotated videos")
    print(f"✅ Correct: {summary['correct_predictions']}/{len(results)}")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
