"""
Data Preparation Script - Create Training Windows for BiLSTM Autoencoder
Loads extracted features, creates 60-frame sequences, normalizes, and splits into train/val/test

Input: features_16landmarks.h5 (from 01_extract_features.py)
Output: training_data_16landmarks.h5 (ready for BiLSTM training)

Updated: November 11, 2025 - Added data augmentation support
"""

import h5py
import numpy as np
from pathlib import Path
import json
import sys
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Add parent directory to path to import from utils
sys.path.append(str(Path(__file__).parent.parent))
from utils.augmentation import augment_training_data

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
    Create sliding windows from feature sequence
    
    Args:
        features: numpy array of shape (num_frames, num_features)
        window_size: Number of frames per window
        overlap: Overlap ratio (0.0 to 1.0)
    
    Returns:
        windows: numpy array of shape (num_windows, window_size, num_features)
    """
    num_frames = len(features)
    num_features = features.shape[1]
    step_size = int(window_size * (1 - overlap))
    
    windows = []
    for start_idx in range(0, num_frames - window_size + 1, step_size):
        window = features[start_idx:start_idx + window_size]
        windows.append(window)
    
    return np.array(windows) if windows else np.empty((0, window_size, num_features))


def prepare_training_data(input_file, output_file, window_size=60, overlap=0.5, 
                         train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=42,
                         use_augmentation=False, num_augmentations=4):
    """
    Prepare training data from extracted features
    
    IMPORTANT: When augmentation is enabled, videos are split into train/val/test FIRST,
    then augmented separately to prevent data leakage.
    
    Args:
        input_file: Path to HDF5 file with extracted features
        output_file: Path to output HDF5 file for training data
        window_size: Number of frames per sequence
        overlap: Overlap ratio for sliding windows
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        test_ratio: Ratio of data for testing
        random_seed: Random seed for reproducibility
        use_augmentation: Whether to apply data augmentation (default: False)
        num_augmentations: Number of augmented versions per sample (default: 4)
    """
    
    print(f"Loading features from {input_file}...")
    
    # Load all features into dictionary
    features_dict = {}
    
    with h5py.File(input_file, 'r') as f:
        video_names = list(f.attrs['video_names'])
        num_videos = f.attrs['num_videos']
        
        print(f"Found {num_videos} videos")
        
        if use_augmentation:
            print(f"⚡ Data augmentation ENABLED: {num_augmentations} augmentations per video")
            print(f"   Videos will be split FIRST, then augmented to prevent data leakage")
        else:
            print("📊 Data augmentation DISABLED")
        
        print(f"Creating {window_size}-frame windows with {overlap*100:.0f}% overlap...")
        print()
        
        # Load features into dictionary
        for video_name in video_names:
            grp = f[video_name]
            features = grp['features'][:]
            features_dict[video_name] = features
    
    # CRITICAL: Split videos BEFORE augmentation to prevent data leakage
    print(f"\n📊 Splitting videos: {train_ratio*100:.0f}% train, {val_ratio*100:.0f}% val, {test_ratio*100:.0f}% test")
    
    np.random.seed(random_seed)
    video_names_array = np.array(video_names)
    
    # First split: train+val vs test
    train_val_videos, test_videos = train_test_split(
        video_names_array,
        test_size=test_ratio,
        random_state=random_seed
    )
    
    # Second split: train vs val
    val_size = val_ratio / (train_ratio + val_ratio)
    train_videos, val_videos = train_test_split(
        train_val_videos,
        test_size=val_size,
        random_state=random_seed
    )
    
    print(f"   Train videos: {len(train_videos)}")
    print(f"   Val videos: {len(val_videos)}")
    print(f"   Test videos: {len(test_videos)}")
    
    # Split features by video set
    train_features = {v: features_dict[v] for v in train_videos}
    val_features = {v: features_dict[v] for v in val_videos}
    test_features = {v: features_dict[v] for v in test_videos}
    
    # Apply augmentation to each split separately
    if use_augmentation:
        print("\n🔄 Applying data augmentation to each split...")
        
        print("   Augmenting train set...")
        train_features = augment_training_data(
            train_features, 
            num_augmentations=num_augmentations, 
            seed=random_seed
        )
        
        print("   Augmenting val set...")
        val_features = augment_training_data(
            val_features, 
            num_augmentations=num_augmentations, 
            seed=random_seed + 1  # Different seed for val
        )
        
        print("   Augmenting test set...")
        test_features = augment_training_data(
            test_features, 
            num_augmentations=num_augmentations, 
            seed=random_seed + 2  # Different seed for test
        )
        
        print(f"   After augmentation:")
        print(f"      Train: {len(train_videos)} → {len(train_features)} videos")
        print(f"      Val:   {len(val_videos)} → {len(val_features)} videos")
        print(f"      Test:  {len(test_videos)} → {len(test_features)} videos")
    
    # Process each split separately
    print("\n🔄 Creating windows for each split...")
    
    def process_split(features_dict, split_name):
        """Process features for a single split"""
        split_windows = []
        split_video_names = []
        split_frame_counts = []
        
        for video_name in tqdm(features_dict.keys(), desc=f"Processing {split_name}"):
            features = features_dict[video_name]
            num_frames = len(features)
            num_features = features.shape[1]  # Get feature dimension dynamically
            
            # Normalize features
            normalized_features = normalize_features(features)
            
            # Create sliding windows
            windows = create_sliding_windows(normalized_features, window_size, overlap)
            
            if len(windows) > 0:
                # Debug: Check window shape
                if len(split_windows) > 0 and windows.shape[2] != split_windows[0].shape[2]:
                    print(f"\n❌ ERROR: Dimension mismatch for {video_name}")
                    print(f"   Expected: {split_windows[0].shape[2]} features")
                    print(f"   Got: {windows.shape[2]} features")
                    print(f"   Original features shape: {features.shape}")
                
                split_windows.append(windows)
                split_video_names.extend([video_name] * len(windows))
                split_frame_counts.append((video_name, num_frames, len(windows)))
        
        # Concatenate windows
        if split_windows:
            split_windows = np.concatenate(split_windows, axis=0)
        else:
            # Use dynamic feature dimension from first video if available
            if features_dict:
                sample_features = list(features_dict.values())[0]
                num_features = sample_features.shape[1]
            else:
                num_features = 4  # Default fallback
            split_windows = np.empty((0, window_size, num_features))
        
        return split_windows, split_video_names, split_frame_counts
    
    # Process each split
    train_windows, train_names, train_counts = process_split(train_features, "train")
    val_windows, val_names, val_counts = process_split(val_features, "val")
    test_windows, test_names, test_counts = process_split(test_features, "test")
    
    all_frame_counts = train_counts + val_counts + test_counts
    
    print(f"\n📈 Windows created:")
    print(f"   Train: {len(train_windows)} windows")
    print(f"   Val:   {len(val_windows)} windows")
    print(f"   Test:  {len(test_windows)} windows")
    print(f"   Total: {len(train_windows) + len(val_windows) + len(test_windows)} windows")
    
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
        
        # Detect number of features from data shape
        actual_num_features = train_windows.shape[2]
        
        # Metadata
        f.attrs['window_size'] = window_size
        f.attrs['overlap'] = overlap
        f.attrs['num_features'] = actual_num_features  # Dynamic detection
        f.attrs['feature_names'] = ['feature_{}'.format(i) for i in range(actual_num_features)]  # Generic names
        f.attrs['train_ratio'] = train_ratio
        f.attrs['val_ratio'] = val_ratio
        f.attrs['test_ratio'] = test_ratio
        f.attrs['random_seed'] = random_seed
        f.attrs['train_size'] = len(train_windows)
        f.attrs['val_size'] = len(val_windows)
        f.attrs['test_size'] = len(test_windows)
        f.attrs['total_windows'] = len(train_windows) + len(val_windows) + len(test_windows)
        f.attrs['augmentation_enabled'] = use_augmentation
        f.attrs['num_augmentations'] = num_augmentations if use_augmentation else 0
    
    print("✅ Training data saved successfully!")
    
    total_windows = len(train_windows) + len(val_windows) + len(test_windows)
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"  Window size: {window_size} frames")
    print(f"  Overlap: {overlap*100:.0f}%")
    print(f"  Features per frame: {train_windows.shape[2]}")
    if use_augmentation:
        print(f"  Augmentation: ENABLED ({num_augmentations} per video, split BEFORE augmentation)")
    else:
        print(f"  Augmentation: DISABLED")
    print(f"  Total windows: {total_windows}")
    print(f"  Train: {len(train_windows)} ({len(train_windows)/total_windows*100:.1f}%)")
    print(f"  Val:   {len(val_windows)} ({len(val_windows)/total_windows*100:.1f}%)")
    print(f"  Test:  {len(test_windows)} ({len(test_windows)/total_windows*100:.1f}%)")
    print(f"  Shape: (num_windows, {window_size}, {train_windows.shape[2]})")
    print("=" * 80)
    
    # Save summary to JSON
    summary = {
        'window_size': window_size,
        'overlap': overlap,
        'num_features': 4,
        'feature_names': ['left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y'],
        'augmentation_enabled': use_augmentation,
        'num_augmentations': num_augmentations if use_augmentation else 0,
        'total_windows': total_windows,
        'train_size': len(train_windows),
        'val_size': len(val_windows),
        'test_size': len(test_windows),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'random_seed': random_seed,
        'video_window_counts': all_frame_counts
    }
    
    summary_file = output_file.replace('.h5', '_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Summary saved to: {summary_file}")


if __name__ == "__main__":
    # Configuration
    INPUT_FILE = "data/raw/features_16landmarks.h5"  # 16 features (8 landmarks)
    OUTPUT_FILE = "data/processed/training_data_16landmarks.h5"
    WINDOW_SIZE = 60  # 60 frames = 2.4 seconds at 25fps
    OVERLAP = 0.5  # 50% overlap
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    RANDOM_SEED = 42
    
    # Data Augmentation Settings
    USE_AUGMENTATION = True  # Set to True to enable augmentation
    NUM_AUGMENTATIONS = 4    # Number of augmented versions per video (4x expansion)
    
    print("=" * 80)
    print("GPJATK Data Preparation - Create Training Windows")
    print("=" * 80)
    print(f"Input file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Window size: {WINDOW_SIZE} frames")
    print(f"Overlap: {OVERLAP*100:.0f}%")
    print(f"Split: {TRAIN_RATIO*100:.0f}% train, {VAL_RATIO*100:.0f}% val, {TEST_RATIO*100:.0f}% test")
    if USE_AUGMENTATION:
        print(f"⚡ Augmentation: ENABLED ({NUM_AUGMENTATIONS} per video)")
    else:
        print(f"📊 Augmentation: DISABLED")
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
        random_seed=RANDOM_SEED,
        use_augmentation=USE_AUGMENTATION,
        num_augmentations=NUM_AUGMENTATIONS
    )
    
    print("\n✅ Data preparation complete!")
    print(f"\nNext step: Run 03_train_autoencoder.py to train the BiLSTM model")
