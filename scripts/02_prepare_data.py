"""
Data Preparation Script - Create Training Windows for BiLSTM Autoencoder
Loads extracted features, creates 60-frame sequences, normalizes, and splits into train/val/test

Input: gpjatk_features.h5 (from 01_extract_features.py)
Output: gpjatk_training_data.h5 (ready for BiLSTM training)
"""

import h5py
import numpy as np
from pathlib import Path
import json
from sklearn.model_selection import train_test_split
from tqdm import tqdm

def normalize_features(features):
    """
    Normalize features to be invariant to position and scale
    
    Strategy:
    - Subtract mean to center at origin
    - Divide by std to normalize scale
    
    Args:
        features: numpy array of shape (num_frames, 4)
    
    Returns:
        normalized_features: numpy array of same shape
        mean: mean values for denormalization
        std: std values for denormalization
    """
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    
    # Avoid division by zero
    std[std == 0] = 1.0
    
    normalized = (features - mean) / std
    
    return normalized, mean, std


def create_sliding_windows(features, window_size=60, overlap=0.5):
    """
    Create sliding windows from feature sequence
    
    Args:
        features: numpy array of shape (num_frames, 4)
        window_size: Number of frames per window
        overlap: Overlap ratio (0.0 to 1.0)
    
    Returns:
        windows: numpy array of shape (num_windows, window_size, 4)
    """
    num_frames = len(features)
    step_size = int(window_size * (1 - overlap))
    
    windows = []
    for start_idx in range(0, num_frames - window_size + 1, step_size):
        window = features[start_idx:start_idx + window_size]
        windows.append(window)
    
    return np.array(windows) if windows else np.empty((0, window_size, 4))


def prepare_training_data(input_file, output_file, window_size=60, overlap=0.5, 
                         train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    Prepare training data from extracted features
    
    Args:
        input_file: Path to HDF5 file with extracted features
        output_file: Path to output HDF5 file for training data
        window_size: Number of frames per sequence
        overlap: Overlap ratio for sliding windows
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        test_ratio: Ratio of data for testing
        random_seed: Random seed for reproducibility
    """
    
    print(f"Loading features from {input_file}...")
    
    # Load all features
    all_windows = []
    all_video_names = []
    video_frame_counts = []
    
    with h5py.File(input_file, 'r') as f:
        video_names = f.attrs['video_names']
        num_videos = f.attrs['num_videos']
        
        print(f"Found {num_videos} videos")
        print(f"Creating {window_size}-frame windows with {overlap*100:.0f}% overlap...")
        print()
        
        for video_name in tqdm(video_names, desc="Processing videos"):
            grp = f[video_name]
            features = grp['features'][:]
            num_frames = len(features)
            
            # Normalize features
            normalized_features, _, _ = normalize_features(features)
            
            # Create sliding windows
            windows = create_sliding_windows(normalized_features, window_size, overlap)
            
            if len(windows) > 0:
                all_windows.append(windows)
                all_video_names.extend([video_name] * len(windows))
                video_frame_counts.append((video_name, num_frames, len(windows)))
    
    # Concatenate all windows
    all_windows = np.concatenate(all_windows, axis=0)
    print(f"\nTotal windows created: {len(all_windows)}")
    print(f"Window shape: {all_windows.shape}")  # Should be (num_windows, 60, 4)
    
    # Split into train/val/test
    print(f"\nSplitting data: {train_ratio*100:.0f}% train, {val_ratio*100:.0f}% val, {test_ratio*100:.0f}% test")
    
    # First split: train+val vs test
    train_val_windows, test_windows, train_val_names, test_names = train_test_split(
        all_windows, all_video_names, 
        test_size=test_ratio, 
        random_state=random_seed
    )
    
    # Second split: train vs val
    val_size = val_ratio / (train_ratio + val_ratio)  # Adjust val size relative to train+val
    train_windows, val_windows, train_names, val_names = train_test_split(
        train_val_windows, train_val_names,
        test_size=val_size,
        random_state=random_seed
    )
    
    print(f"  Train: {len(train_windows)} windows")
    print(f"  Val:   {len(val_windows)} windows")
    print(f"  Test:  {len(test_windows)} windows")
    
    # Save to HDF5
    print(f"\nSaving training data to {output_file}...")
    
    with h5py.File(output_file, 'w') as f:
        # Train set
        f.create_dataset('train/windows', data=train_windows, compression='gzip')
        f.create_dataset('train/video_names', data=np.array(train_names, dtype='S'))
        
        # Validation set
        f.create_dataset('val/windows', data=val_windows, compression='gzip')
        f.create_dataset('val/video_names', data=np.array(val_names, dtype='S'))
        
        # Test set
        f.create_dataset('test/windows', data=test_windows, compression='gzip')
        f.create_dataset('test/video_names', data=np.array(test_names, dtype='S'))
        
        # Metadata
        f.attrs['window_size'] = window_size
        f.attrs['overlap'] = overlap
        f.attrs['num_features'] = 4
        f.attrs['feature_names'] = ['left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y']
        f.attrs['train_ratio'] = train_ratio
        f.attrs['val_ratio'] = val_ratio
        f.attrs['test_ratio'] = test_ratio
        f.attrs['random_seed'] = random_seed
        f.attrs['train_size'] = len(train_windows)
        f.attrs['val_size'] = len(val_windows)
        f.attrs['test_size'] = len(test_windows)
        f.attrs['total_windows'] = len(all_windows)
    
    print("✅ Training data saved successfully!")
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"  Window size: {window_size} frames")
    print(f"  Overlap: {overlap*100:.0f}%")
    print(f"  Features per frame: 4")
    print(f"  Total windows: {len(all_windows)}")
    print(f"  Train: {len(train_windows)} ({len(train_windows)/len(all_windows)*100:.1f}%)")
    print(f"  Val:   {len(val_windows)} ({len(val_windows)/len(all_windows)*100:.1f}%)")
    print(f"  Test:  {len(test_windows)} ({len(test_windows)/len(all_windows)*100:.1f}%)")
    print(f"  Shape: (num_windows, {window_size}, 4)")
    print("=" * 80)
    
    # Save summary to JSON
    summary = {
        'window_size': window_size,
        'overlap': overlap,
        'num_features': 4,
        'feature_names': ['left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y'],
        'total_windows': len(all_windows),
        'train_size': len(train_windows),
        'val_size': len(val_windows),
        'test_size': len(test_windows),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'random_seed': random_seed,
        'video_window_counts': [(name, frames, count) for name, frames, count in video_frame_counts]
    }
    
    summary_file = output_file.replace('.h5', '_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Summary saved to: {summary_file}")


if __name__ == "__main__":
    # Configuration
    INPUT_FILE = "gpjatk_features.h5"
    OUTPUT_FILE = "gpjatk_training_data.h5"
    WINDOW_SIZE = 60  # 60 frames = 2.4 seconds at 25fps
    OVERLAP = 0.5  # 50% overlap
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    RANDOM_SEED = 42
    
    print("=" * 80)
    print("GPJATK Data Preparation - Create Training Windows")
    print("=" * 80)
    print(f"Input file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Window size: {WINDOW_SIZE} frames")
    print(f"Overlap: {OVERLAP*100:.0f}%")
    print(f"Split: {TRAIN_RATIO*100:.0f}% train, {VAL_RATIO*100:.0f}% val, {TEST_RATIO*100:.0f}% test")
    print("=" * 80)
    print()
    
    # Check if input file exists
    if not Path(INPUT_FILE).exists():
        print(f"❌ ERROR: Input file not found: {INPUT_FILE}")
        print("Run 01_extract_features.py first!")
        exit(1)
    
    # Prepare training data
    prepare_training_data(
        INPUT_FILE, OUTPUT_FILE, 
        window_size=WINDOW_SIZE, 
        overlap=OVERLAP,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        random_seed=RANDOM_SEED
    )
    
    print("\n✅ Data preparation complete!")
    print(f"\nNext step: Run 03_train_autoencoder.py to train the BiLSTM model")
