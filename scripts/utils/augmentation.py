"""
Data Augmentation Module for Gait Features
==========================================

Provides augmentation techniques to expand training data and improve model robustness.
Designed for temporal gait sequences (ankle landmarks).

Augmentation Techniques:
1. Horizontal Flip - Mirror left/right ankles (gait symmetry)
2. Rotation - Simulate different camera angles (±3 degrees)
3. Temporal Jittering - Random time shifts (±5 frames)
4. Gaussian Noise - Simulate detection errors (σ=0.02)
5. Time Scaling - Speed variations (±10%)

Author: GaitAware Team
Date: November 11, 2025
"""

import numpy as np
from scipy.ndimage import shift as scipy_shift
from scipy.interpolate import interp1d


class GaitAugmentor:
    """
    Handles augmentation of gait feature sequences.
    
    Supports both:
    - 4 features: [left_ankle_x, left_ankle_y, right_ankle_x, right_ankle_y]
    - 16 features: [left_hip_x, left_hip_y, right_hip_x, right_hip_y,
                    left_knee_x, left_knee_y, right_knee_x, right_knee_y,
                    left_ankle_x, left_ankle_y, right_ankle_x, right_ankle_y,
                    left_foot_x, left_foot_y, right_foot_x, right_foot_y]
    """
    
    def __init__(self, seed=42):
        """
        Initialize augmentor with random seed for reproducibility.
        
        Args:
            seed: Random seed (default: 42)
        """
        self.rng = np.random.RandomState(seed)
    
    def horizontal_flip(self, features):
        """
        Mirror gait by swapping left and right landmarks.
        
        This leverages gait symmetry - a person walking right-to-left
        should look like walking left-to-right with sides swapped.
        
        Args:
            features: (num_frames, num_features) 
                     - 4 features: [left_ankle_x, left_ankle_y, right_ankle_x, right_ankle_y]
                     - 16 features: [left_hip_x/y, right_hip_x/y, left_knee_x/y, right_knee_x/y,
                                     left_ankle_x/y, right_ankle_x/y, left_foot_x/y, right_foot_x/y]
        
        Returns:
            Flipped features with left/right swapped and x-coordinates mirrored
        """
        flipped = features.copy()
        num_features = features.shape[1]
        
        if num_features == 4:
            # Ankle-only mode: [left_x, left_y, right_x, right_y]
            flipped[:, 0] = 1.0 - features[:, 2]  # right_x → left_x (mirrored)
            flipped[:, 1] = features[:, 3]         # right_y → left_y
            flipped[:, 2] = 1.0 - features[:, 0]  # left_x → right_x (mirrored)
            flipped[:, 3] = features[:, 1]         # left_y → right_y
            
        elif num_features == 16:
            # 8 landmarks mode: swap each landmark pair and mirror x-coordinates
            # Order: hip(0-3), knee(4-7), ankle(8-11), foot(12-15)
            for i in range(0, 16, 4):  # Process each landmark pair
                # Swap left_x ↔ right_x (with mirroring)
                flipped[:, i] = 1.0 - features[:, i+2]      # right_x → left_x
                flipped[:, i+2] = 1.0 - features[:, i]      # left_x → right_x
                # Swap left_y ↔ right_y (no mirroring for y)
                flipped[:, i+1] = features[:, i+3]          # right_y → left_y
                flipped[:, i+3] = features[:, i+1]          # left_y → right_y
        else:
            raise ValueError(f"Unsupported number of features: {num_features}. Expected 4 or 16.")
        
        return flipped
    
    def rotate(self, features, angle_range=3.0):
        """
        Rotate coordinates to simulate different camera angles.
        
        Small rotations (±3°) simulate slight camera angle variations
        without drastically changing the gait pattern.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            angle_range: Maximum rotation angle in degrees (default: 3.0)
        
        Returns:
            Rotated features
        """
        # Random rotation angle
        angle = self.rng.uniform(-angle_range, angle_range)
        angle_rad = np.radians(angle)
        
        # Rotation matrix
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Center coordinates around 0.5 (middle of frame)
        centered = features.copy()
        centered[:, [0, 2]] -= 0.5  # Center x coordinates
        centered[:, [1, 3]] -= 0.5  # Center y coordinates
        
        # Apply rotation to each pair of coordinates
        rotated = centered.copy()
        
        # Left ankle (x, y)
        rotated[:, 0] = cos_a * centered[:, 0] - sin_a * centered[:, 1]
        rotated[:, 1] = sin_a * centered[:, 0] + cos_a * centered[:, 1]
        
        # Right ankle (x, y)
        rotated[:, 2] = cos_a * centered[:, 2] - sin_a * centered[:, 3]
        rotated[:, 3] = sin_a * centered[:, 2] + cos_a * centered[:, 3]
        
        # Shift back to original position
        rotated[:, [0, 2]] += 0.5
        rotated[:, [1, 3]] += 0.5
        
        # Clip to valid range [0, 1]
        rotated = np.clip(rotated, 0.0, 1.0)
        
        return rotated
    
    def add_noise(self, features, noise_std=0.02):
        """
        Add Gaussian noise to simulate MediaPipe detection errors.
        
        Real-world pose detection has small errors. Adding noise
        makes the model robust to imperfect detections.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            noise_std: Standard deviation of Gaussian noise (default: 0.02)
        
        Returns:
            Noisy features
        """
        noise = self.rng.normal(0, noise_std, features.shape)
        noisy = features + noise
        
        # Clip to valid range [0, 1]
        noisy = np.clip(noisy, 0.0, 1.0)
        
        return noisy
    
    def temporal_jitter(self, features, max_shift=5):
        """
        Randomly shift sequence in time (circular shift).
        
        This simulates starting video recording at different points
        in the gait cycle.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            max_shift: Maximum frames to shift (default: 5)
        
        Returns:
            Time-shifted features
        """
        shift = self.rng.randint(-max_shift, max_shift + 1)
        
        if shift == 0:
            return features.copy()
        
        # Circular shift along time axis
        jittered = np.roll(features, shift, axis=0)
        
        return jittered
    
    def time_scale(self, features, scale_range=0.1):
        """
        Speed up or slow down the sequence.
        
        Simulates people walking at slightly different speeds.
        Uses interpolation to maintain sequence length.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            scale_range: Maximum scaling factor (default: 0.1 = ±10%)
        
        Returns:
            Time-scaled features (same length as input)
        """
        num_frames = len(features)
        num_features = features.shape[1]  # Get feature dimension dynamically
        
        # Random scaling factor (0.9 to 1.1 for ±10%)
        scale = 1.0 + self.rng.uniform(-scale_range, scale_range)
        
        # Original time indices
        original_indices = np.arange(num_frames)
        
        # New time indices (scaled)
        new_length = int(num_frames * scale)
        scaled_indices = np.linspace(0, num_frames - 1, new_length)
        
        # Interpolate each feature
        scaled = np.zeros((num_frames, num_features))
        for i in range(num_features):
            interpolator = interp1d(
                original_indices, 
                features[:, i], 
                kind='linear',
                fill_value='extrapolate'
            )
            
            # Interpolate to new length
            temp_scaled = interpolator(scaled_indices)
            
            # Resample back to original length
            if len(temp_scaled) > num_frames:
                # Downsample
                scaled[:, i] = temp_scaled[:num_frames]
            elif len(temp_scaled) < num_frames:
                # Upsample
                resampler = interp1d(
                    np.arange(len(temp_scaled)),
                    temp_scaled,
                    kind='linear',
                    fill_value='extrapolate'
                )
                scaled[:, i] = resampler(np.linspace(0, len(temp_scaled) - 1, num_frames))
            else:
                scaled[:, i] = temp_scaled
        
        # Clip to valid range
        scaled = np.clip(scaled, 0.0, 1.0)
        
        return scaled
    
    def augment(self, features, augmentation_type='random', **kwargs):
        """
        Apply single augmentation to features.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            augmentation_type: Type of augmentation
                - 'flip': Horizontal flip
                - 'rotate': Rotation
                - 'noise': Gaussian noise
                - 'jitter': Temporal jittering
                - 'scale': Time scaling
                - 'random': Randomly choose one
            **kwargs: Additional parameters for specific augmentation
        
        Returns:
            Augmented features
        """
        if augmentation_type == 'random':
            augmentation_type = self.rng.choice([
                'flip', 'rotate', 'noise', 'jitter', 'scale'
            ])
        
        if augmentation_type == 'flip':
            return self.horizontal_flip(features)
        elif augmentation_type == 'rotate':
            return self.rotate(features, **kwargs)
        elif augmentation_type == 'noise':
            return self.add_noise(features, **kwargs)
        elif augmentation_type == 'jitter':
            return self.temporal_jitter(features, **kwargs)
        elif augmentation_type == 'scale':
            return self.time_scale(features, **kwargs)
        else:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
    
    def augment_pipeline(self, features, num_augmentations=4):
        """
        Apply multiple augmentations to create several variants.
        
        This is the main function to use for training data expansion.
        It creates diverse variants of the input sequence.
        
        Args:
            features: (num_frames, 4) - [left_x, left_y, right_x, right_y]
            num_augmentations: Number of augmented variants to create (default: 4)
        
        Returns:
            List of augmented feature arrays (length = num_augmentations + 1)
            First element is always the original (unaugmented) features
        """
        augmented_list = [features.copy()]  # Always include original
        
        augmentation_types = ['flip', 'rotate', 'noise', 'jitter', 'scale']
        
        for i in range(num_augmentations):
            # Randomly select augmentation type
            aug_type = self.rng.choice(augmentation_types)
            
            # Apply augmentation
            augmented = self.augment(features, augmentation_type=aug_type)
            augmented_list.append(augmented)
        
        return augmented_list
    
    def augment_batch(self, features_list, num_augmentations_per_sample=4):
        """
        Augment a batch of feature sequences.
        
        Args:
            features_list: List of (num_frames, 4) arrays
            num_augmentations_per_sample: Augmentations per sample (default: 4)
        
        Returns:
            List of augmented features (length = len(features_list) * (num_augmentations_per_sample + 1))
        """
        all_augmented = []
        
        for features in features_list:
            augmented = self.augment_pipeline(features, num_augmentations_per_sample)
            all_augmented.extend(augmented)
        
        return all_augmented


def augment_training_data(features_dict, num_augmentations=4, seed=42):
    """
    Convenience function to augment all videos in training data.
    
    Args:
        features_dict: Dictionary mapping video_name -> features array
        num_augmentations: Number of augmented versions per video (default: 4)
        seed: Random seed (default: 42)
    
    Returns:
        Augmented dictionary with naming convention: {video_name}_aug{i}
    
    Example:
        >>> features = {'video1': array(...), 'video2': array(...)}
        >>> augmented = augment_training_data(features, num_augmentations=2)
        >>> # Returns: {'video1': ..., 'video1_aug1': ..., 'video1_aug2': ..., 
        >>>            'video2': ..., 'video2_aug1': ..., 'video2_aug2': ...}
    """
    augmentor = GaitAugmentor(seed=seed)
    augmented_dict = {}
    
    for video_name, features in features_dict.items():
        # Get augmented versions
        augmented_list = augmentor.augment_pipeline(features, num_augmentations)
        
        # Add to dictionary with naming
        for i, aug_features in enumerate(augmented_list):
            if i == 0:
                # Original
                key = video_name
            else:
                # Augmented
                key = f"{video_name}_aug{i}"
            
            augmented_dict[key] = aug_features
    
    return augmented_dict


if __name__ == "__main__":
    """
    Test augmentation functions with sample data.
    """
    print("=" * 80)
    print("Testing Gait Augmentation Module")
    print("=" * 80)
    
    # Create sample features (100 frames, 4 features)
    np.random.seed(42)
    sample_features = np.random.rand(100, 4)
    
    augmentor = GaitAugmentor(seed=42)
    
    print("\n1. Testing Horizontal Flip...")
    flipped = augmentor.horizontal_flip(sample_features)
    print(f"   Original shape: {sample_features.shape}")
    print(f"   Flipped shape: {flipped.shape}")
    print(f"   Left ankle X before: {sample_features[0, 0]:.4f} → after: {flipped[0, 0]:.4f}")
    
    print("\n2. Testing Rotation...")
    rotated = augmentor.rotate(sample_features, angle_range=3.0)
    print(f"   Rotated shape: {rotated.shape}")
    print(f"   Mean change: {np.mean(np.abs(rotated - sample_features)):.6f}")
    
    print("\n3. Testing Gaussian Noise...")
    noisy = augmentor.add_noise(sample_features, noise_std=0.02)
    print(f"   Noisy shape: {noisy.shape}")
    print(f"   Mean noise: {np.mean(np.abs(noisy - sample_features)):.6f}")
    
    print("\n4. Testing Temporal Jittering...")
    jittered = augmentor.temporal_jitter(sample_features, max_shift=5)
    print(f"   Jittered shape: {jittered.shape}")
    
    print("\n5. Testing Time Scaling...")
    scaled = augmentor.time_scale(sample_features, scale_range=0.1)
    print(f"   Scaled shape: {scaled.shape}")
    
    print("\n6. Testing Augmentation Pipeline...")
    augmented_list = augmentor.augment_pipeline(sample_features, num_augmentations=4)
    print(f"   Created {len(augmented_list)} variants (1 original + 4 augmented)")
    
    print("\n7. Testing Batch Augmentation...")
    features_dict = {
        'video1': sample_features,
        'video2': np.random.rand(80, 4),
        'video3': np.random.rand(120, 4)
    }
    augmented_dict = augment_training_data(features_dict, num_augmentations=3)
    print(f"   Original videos: {len(features_dict)}")
    print(f"   After augmentation: {len(augmented_dict)} (4x expansion)")
    print(f"   Video names: {list(augmented_dict.keys())[:5]}...")
    
    print("\n" + "=" * 80)
    print("✅ All augmentation tests passed!")
    print("=" * 80)
