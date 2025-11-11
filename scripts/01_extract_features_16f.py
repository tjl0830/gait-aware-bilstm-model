"""
Feature Extraction Script - GPJATK Left-to-Right Dataset (8 Landmarks)
Extracts 8 landmarks (16 features) from all videos using MediaPipe BlazePose

EXPANDED VERSION: Now includes hip, knee, ankle, and foot_index landmarks for better gait analysis

Features (16 total):
- Left Hip (x, y)
- Right Hip (x, y)
- Left Knee (x, y)
- Right Knee (x, y)
- Left Ankle (x, y)
- Right Ankle (x, y)
- Left Foot Index (x, y)
- Right Foot Index (x, y)
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from pathlib import Path
import h5py
from tqdm import tqdm
import json

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def extract_gait_landmarks(video_path, smoothing_window=5):
    """
    Extract 8 gait landmarks (16 features) from a video using MediaPipe BlazePose
    
    Args:
        video_path: Path to the video file
        smoothing_window: Window size for convolution smoothing
        
    Returns:
        features: numpy array of shape (num_frames, 16) - 8 landmarks × 2 coordinates
        fps: Frame rate of the video
        success: Boolean indicating if extraction was successful
    """
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        return None, None, False
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Initialize MediaPipe Pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1  # Use model complexity 1 for better accuracy
    )
    
    # Storage for 8 landmarks (16 features)
    landmarks_data = {
        'left_hip_x': [], 'left_hip_y': [],
        'right_hip_x': [], 'right_hip_y': [],
        'left_knee_x': [], 'left_knee_y': [],
        'right_knee_x': [], 'right_knee_y': [],
        'left_ankle_x': [], 'left_ankle_y': [],
        'right_ankle_x': [], 'right_ankle_y': [],
        'left_foot_index_x': [], 'left_foot_index_y': [],
        'right_foot_index_x': [], 'right_foot_index_y': []
    }
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = pose.process(frame_rgb)
        
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            
            # Extract all 8 landmarks (normalized coordinates 0-1)
            landmarks_data['left_hip_x'].append(lm[mp_pose.PoseLandmark.LEFT_HIP].x)
            landmarks_data['left_hip_y'].append(lm[mp_pose.PoseLandmark.LEFT_HIP].y)
            landmarks_data['right_hip_x'].append(lm[mp_pose.PoseLandmark.RIGHT_HIP].x)
            landmarks_data['right_hip_y'].append(lm[mp_pose.PoseLandmark.RIGHT_HIP].y)
            
            landmarks_data['left_knee_x'].append(lm[mp_pose.PoseLandmark.LEFT_KNEE].x)
            landmarks_data['left_knee_y'].append(lm[mp_pose.PoseLandmark.LEFT_KNEE].y)
            landmarks_data['right_knee_x'].append(lm[mp_pose.PoseLandmark.RIGHT_KNEE].x)
            landmarks_data['right_knee_y'].append(lm[mp_pose.PoseLandmark.RIGHT_KNEE].y)
            
            landmarks_data['left_ankle_x'].append(lm[mp_pose.PoseLandmark.LEFT_ANKLE].x)
            landmarks_data['left_ankle_y'].append(lm[mp_pose.PoseLandmark.LEFT_ANKLE].y)
            landmarks_data['right_ankle_x'].append(lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x)
            landmarks_data['right_ankle_y'].append(lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y)
            
            landmarks_data['left_foot_index_x'].append(lm[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].x)
            landmarks_data['left_foot_index_y'].append(lm[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].y)
            landmarks_data['right_foot_index_x'].append(lm[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].x)
            landmarks_data['right_foot_index_y'].append(lm[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].y)
        else:
            # No detection - append NaN for interpolation later
            for key in landmarks_data.keys():
                landmarks_data[key].append(np.nan)
        
        frame_idx += 1
    
    cap.release()
    pose.close()
    
    # Convert to numpy arrays
    for key in landmarks_data.keys():
        landmarks_data[key] = np.array(landmarks_data[key])
    
    # Interpolate missing values (NaN)
    def interpolate_nan(arr):
        """Interpolate NaN values using linear interpolation"""
        nans = np.isnan(arr)
        if nans.all():
            return arr  # All NaN, cannot interpolate
        if nans.any():
            x_indices = np.arange(len(arr))
            arr[nans] = np.interp(x_indices[nans], x_indices[~nans], arr[~nans])
        return arr
    
    for key in landmarks_data.keys():
        landmarks_data[key] = interpolate_nan(landmarks_data[key])
    
    # Apply smoothing (convolution)
    def smooth_signal(signal, window_size=5):
        """Smooth signal using convolution"""
        if len(signal) < window_size:
            return signal
        kernel = np.ones(window_size) / window_size
        return np.convolve(signal, kernel, mode='same')
    
    if smoothing_window > 1:
        for key in landmarks_data.keys():
            landmarks_data[key] = smooth_signal(landmarks_data[key], smoothing_window)
    
    # Stack into feature array: (num_frames, 16)
    # Order: left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, left_foot, right_foot
    features = np.stack([
        landmarks_data['left_hip_x'], landmarks_data['left_hip_y'],
        landmarks_data['right_hip_x'], landmarks_data['right_hip_y'],
        landmarks_data['left_knee_x'], landmarks_data['left_knee_y'],
        landmarks_data['right_knee_x'], landmarks_data['right_knee_y'],
        landmarks_data['left_ankle_x'], landmarks_data['left_ankle_y'],
        landmarks_data['right_ankle_x'], landmarks_data['right_ankle_y'],
        landmarks_data['left_foot_index_x'], landmarks_data['left_foot_index_y'],
        landmarks_data['right_foot_index_x'], landmarks_data['right_foot_index_y']
    ], axis=1)
    
    return features, fps, True


def process_all_videos(input_folder, output_file, smoothing_window=5):
    """
    Process all videos in the input folder and save features to HDF5
    
    Args:
        input_folder: Path to folder containing videos
        output_file: Path to output HDF5 file
        smoothing_window: Window size for smoothing
    """
    
    input_path = Path(input_folder)
    video_files = sorted(list(input_path.glob("*.avi")))
    
    print(f"Found {len(video_files)} videos in {input_folder}")
    print(f"Output will be saved to: {output_file}")
    print("=" * 80)
    
    # Storage for all features and metadata
    all_features = []
    all_video_names = []
    all_fps = []
    all_frame_counts = []
    failed_videos = []
    
    # Process each video
    for video_file in tqdm(video_files, desc="Extracting features"):
        video_name = video_file.stem  # Filename without extension
        
        features, fps, success = extract_gait_landmarks(video_file, smoothing_window)
        
        if success and features is not None:
            all_features.append(features)
            all_video_names.append(video_name)
            all_fps.append(fps)
            all_frame_counts.append(len(features))
        else:
            failed_videos.append(video_name)
            print(f"\n⚠️  Failed to process: {video_name}")
    
    print("\n" + "=" * 80)
    print(f"Successfully processed: {len(all_features)}/{len(video_files)} videos")
    if failed_videos:
        print(f"Failed videos: {failed_videos}")
    
    # Save to HDF5
    print(f"\nSaving features to {output_file}...")
    
    feature_names = [
        'left_hip_x', 'left_hip_y',
        'right_hip_x', 'right_hip_y',
        'left_knee_x', 'left_knee_y',
        'right_knee_x', 'right_knee_y',
        'left_ankle_x', 'left_ankle_y',
        'right_ankle_x', 'right_ankle_y',
        'left_foot_index_x', 'left_foot_index_y',
        'right_foot_index_x', 'right_foot_index_y'
    ]
    
    with h5py.File(output_file, 'w') as f:
        # Create a group for each video
        for i, (features, video_name, fps, frame_count) in enumerate(
            zip(all_features, all_video_names, all_fps, all_frame_counts)
        ):
            grp = f.create_group(video_name)
            grp.create_dataset('features', data=features, compression='gzip')
            grp.attrs['fps'] = fps
            grp.attrs['num_frames'] = frame_count
            grp.attrs['feature_names'] = feature_names
            grp.attrs['num_features'] = 16
            grp.attrs['num_landmarks'] = 8
        
        # Save metadata
        f.attrs['num_videos'] = len(all_features)
        f.attrs['video_names'] = all_video_names
        f.attrs['failed_videos'] = failed_videos
        f.attrs['smoothing_window'] = smoothing_window
        f.attrs['num_features'] = 16
        f.attrs['num_landmarks'] = 8
        f.attrs['feature_names'] = feature_names
    
    print("✅ Features saved successfully!")
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"  Total videos processed: {len(all_features)}")
    print(f"  Average frames per video: {np.mean(all_frame_counts):.1f}")
    print(f"  Min/Max frames: {np.min(all_frame_counts)}/{np.max(all_frame_counts)}")
    print(f"  Average FPS: {np.mean(all_fps):.1f}")
    print(f"  Feature shape per video: (num_frames, 16)")
    print(f"  Number of landmarks: 8")
    print(f"  Total frames: {sum(all_frame_counts)}")
    print("=" * 80)
    
    # Save summary to JSON
    summary = {
        'num_videos': len(all_features),
        'video_names': all_video_names,
        'failed_videos': failed_videos,
        'frame_counts': all_frame_counts,
        'fps': all_fps,
        'avg_frames': float(np.mean(all_frame_counts)),
        'min_frames': int(np.min(all_frame_counts)),
        'max_frames': int(np.max(all_frame_counts)),
        'avg_fps': float(np.mean(all_fps)),
        'total_frames': sum(all_frame_counts),
        'feature_shape': '(num_frames, 16)',
        'num_features': 16,
        'num_landmarks': 8,
        'feature_names': feature_names
    }
    
    summary_file = output_file.replace('.h5', '_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Summary saved to: {summary_file}")


if __name__ == "__main__":
    # Configuration
    INPUT_FOLDER = "GPJATK-left-to-right"
    OUTPUT_FILE = "data/gpjatk_features_16f.h5"  # New filename to distinguish from 4-feature version
    SMOOTHING_WINDOW = 5
    
    print("=" * 80)
    print("GPJATK Feature Extraction - 8 Landmarks (16 Features)")
    print("=" * 80)
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Smoothing window: {SMOOTHING_WINDOW}")
    print(f"Features: 16 (8 landmarks × 2 coordinates)")
    print(f"Landmarks: Hip, Knee, Ankle, Foot Index (Left & Right)")
    print("=" * 80)
    print()
    
    # Check if input folder exists
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ ERROR: Input folder not found: {INPUT_FOLDER}")
        exit(1)
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    # Process all videos
    process_all_videos(INPUT_FOLDER, OUTPUT_FILE, SMOOTHING_WINDOW)
    
    print("\n✅ Feature extraction complete!")
    print(f"\nNext step: Run 02_prepare_data.py to create training windows with 16 features")
