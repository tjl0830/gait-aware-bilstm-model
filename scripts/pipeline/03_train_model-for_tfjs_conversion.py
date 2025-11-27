"""
BiLSTM Autoencoder Training Script - Normal Gait Pattern Learning
Trains a BiLSTM encoder-decoder autoencoder on normal gait patterns (GPJATK)

Input: gpjatk_training_data.h5 (from 02_prepare_data.py)
Output: Trained model, threshold, and training history

IMPORTANT: Uses tf_keras (not keras 3.x) for TensorFlow.js compatibility
"""

import h5py
import numpy as np
import tensorflow as tf
# CRITICAL: Use tf_keras for TensorFlow.js compatibility
import tf_keras as keras
from tf_keras import layers, models
from tf_keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import json
from pathlib import Path
from datetime import datetime

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def build_bilstm_autoencoder(sequence_length=60, num_features=16, latent_dim=32):
    """
    Build BiLSTM Encoder-Decoder Autoencoder
    
    Architecture:
        Encoder: Input(60,16) -> BiLSTM(64) -> Dropout -> BiLSTM(32) -> Dense(latent_dim)
        Decoder: RepeatVector -> BiLSTM(32) -> Dropout -> BiLSTM(64) -> TimeDistributed(Dense(16))
    
    Args:
        sequence_length: Number of frames per sequence (default: 60)
        num_features: Number of features per frame (default: 16 for 8 landmarks)
        latent_dim: Dimension of latent representation (default: 32)
    
    Returns:
        model: Compiled Keras model
    """
    
    # Encoder
    encoder_input = layers.Input(shape=(sequence_length, num_features), name='encoder_input')
    
    # First BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, name='encoder_lstm1'),
        name='encoder_bilstm1'
    )(encoder_input)
    x = layers.Dropout(0.2, name='encoder_dropout1')(x)
    
    # Second BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=False, name='encoder_lstm2'),
        name='encoder_bilstm2'
    )(x)
    x = layers.Dropout(0.2, name='encoder_dropout2')(x)
    
    # Latent representation
    latent = layers.Dense(latent_dim, activation='relu', name='latent')(x)
    
    # Decoder
    x = layers.RepeatVector(int(sequence_length), name='decoder_repeat')(latent)
    
    # First BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=True, name='decoder_lstm1'),
        name='decoder_bilstm1'
    )(x)
    x = layers.Dropout(0.2, name='decoder_dropout1')(x)
    
    # Second BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, name='decoder_lstm2'),
        name='decoder_bilstm2'
    )(x)
    x = layers.Dropout(0.2, name='decoder_dropout2')(x)
    
    # Output layer
    decoder_output = layers.TimeDistributed(
        layers.Dense(num_features),
        name='decoder_output'
    )(x)
    
    # Build model
    autoencoder = models.Model(encoder_input, decoder_output, name='bilstm_autoencoder')
    
    # Compile model
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return autoencoder


def calculate_reconstruction_errors(model, data):
    """
    Calculate reconstruction errors for each sample
    
    Args:
        model: Trained autoencoder model
        data: Input data of shape (num_samples, sequence_length, num_features)
    
    Returns:
        global_errors: Array of global reconstruction errors (one per sample)
        keypoint_errors: Array of per-keypoint errors (num_samples, 8 keypoints)
    """
    reconstructed = model.predict(data, verbose=0)
    
    # Global error (average across all features and timesteps)
    global_mse = np.mean(np.square(data - reconstructed), axis=(1, 2))
    
    # Per-keypoint errors (8 keypoints, 2 features each)
    # Shape: (num_samples, sequence_length, 16) -> (num_samples, 8)
    keypoint_errors = np.zeros((data.shape[0], 8))
    for i in range(8):
        keypoint_idx = i * 2
        keypoint_data = data[:, :, keypoint_idx:keypoint_idx+2]
        keypoint_recon = reconstructed[:, :, keypoint_idx:keypoint_idx+2]
        keypoint_errors[:, i] = np.mean(np.square(keypoint_data - keypoint_recon), axis=(1, 2))
    
    return global_mse, keypoint_errors


def plot_training_history(history, output_path='training_history.png'):
    """Plot training and validation loss"""
    plt.figure(figsize=(12, 5))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # MAE plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Training and Validation MAE')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"📊 Training history plot saved to: {output_path}")


def plot_reconstruction_errors(train_errors, val_errors, test_errors, threshold, output_path='reconstruction_errors.png'):
    """Plot distribution of reconstruction errors"""
    plt.figure(figsize=(12, 5))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(train_errors, bins=30, alpha=0.6, label='Train', color='blue')
    plt.hist(val_errors, bins=30, alpha=0.6, label='Val', color='orange')
    plt.hist(test_errors, bins=30, alpha=0.6, label='Test', color='green')
    plt.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold={threshold:.4f}')
    plt.xlabel('Reconstruction Error (MSE)')
    plt.ylabel('Count')
    plt.title('Distribution of Reconstruction Errors')
    plt.legend()
    plt.grid(True)
    
    # Box plot
    plt.subplot(1, 2, 2)
    plt.boxplot([train_errors, val_errors, test_errors], labels=['Train', 'Val', 'Test'])
    plt.axhline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold={threshold:.4f}')
    plt.ylabel('Reconstruction Error (MSE)')
    plt.title('Reconstruction Error Distribution')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"📊 Reconstruction error plot saved to: {output_path}")


def train_autoencoder(data_file, output_dir='models', epochs=100, batch_size=32, 
                     latent_dim=16, threshold_percentile=95):
    """
    Train BiLSTM autoencoder on normal gait data
    
    Args:
        data_file: Path to HDF5 file with training data
        output_dir: Directory to save model and results
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        latent_dim: Dimension of latent representation
        threshold_percentile: Percentile for anomaly threshold (default: 95)
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"bilstm_autoencoder_{timestamp}"
    
    print("=" * 80)
    print("Loading training data...")
    
    # Load data
    with h5py.File(data_file, 'r') as f:
        train_data = f['train/windows'][:]
        val_data = f['val/windows'][:]
        test_data = f['test/windows'][:]
        
        window_size = f.attrs['window_size']
        num_features = f.attrs['num_features']
        
        print(f"  Train: {train_data.shape}")
        print(f"  Val:   {val_data.shape}")
        print(f"  Test:  {test_data.shape}")
    
    # Build model
    print("\n" + "=" * 80)
    print("Building BiLSTM Autoencoder...")
    model = build_bilstm_autoencoder(
        sequence_length=window_size,
        num_features=num_features,
        latent_dim=latent_dim
    )
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(output_path / f"{model_name}_best.h5"),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train model
    print("\n" + "=" * 80)
    print("Training model...")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Latent dim: {latent_dim}")
    print("=" * 80)
    print()
    
    history = model.fit(
        train_data, train_data,  # Autoencoder: input = output
        validation_data=(val_data, val_data),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Calculate reconstruction errors
    print("\n" + "=" * 80)
    print("Calculating reconstruction errors...")
    
    train_errors, train_keypoint_errors = calculate_reconstruction_errors(model, train_data)
    val_errors, val_keypoint_errors = calculate_reconstruction_errors(model, val_data)
    test_errors, test_keypoint_errors = calculate_reconstruction_errors(model, test_data)
    
    # Calculate global threshold (95th percentile of training errors)
    threshold = np.percentile(train_errors, threshold_percentile)
    
    # Calculate per-keypoint thresholds
    keypoint_names = ['left_hip', 'right_hip', 'left_knee', 'right_knee', 
                     'left_ankle', 'right_ankle', 'left_foot', 'right_foot']
    keypoint_thresholds = np.percentile(train_keypoint_errors, threshold_percentile, axis=0)
    
    print(f"\n  Global Errors:")
    print(f"    Train - Mean: {np.mean(train_errors):.6f}, Std: {np.std(train_errors):.6f}")
    print(f"    Val   - Mean: {np.mean(val_errors):.6f}, Std: {np.std(val_errors):.6f}")
    print(f"    Test  - Mean: {np.mean(test_errors):.6f}, Std: {np.std(test_errors):.6f}")
    print(f"\n  Global Threshold ({threshold_percentile}th percentile): {threshold:.6f}")
    
    print(f"\n  Per-Keypoint Thresholds ({threshold_percentile}th percentile):")
    for i, name in enumerate(keypoint_names):
        print(f"    {name:12s}: {keypoint_thresholds[i]:.6f}")
    
    # Classification on test set (should all be normal)
    test_predictions = test_errors < threshold
    normal_rate = np.mean(test_predictions) * 100
    print(f"\n  Test set classification (global threshold):")
    print(f"    Normal: {np.sum(test_predictions)}/{len(test_predictions)} ({normal_rate:.1f}%)")
    print(f"    Abnormal: {len(test_predictions) - np.sum(test_predictions)}/{len(test_predictions)} ({100-normal_rate:.1f}%)")
    
    # Save model and results
    print("\n" + "=" * 80)
    print("Saving model and results...")
    
    # Save final model in both formats
    model.save(output_path / f"{model_name}_final.keras")
    print(f"  ✅ Model saved to: {output_path / f'{model_name}_final.keras'}")
    
    # Also save as .h5 for TensorFlow.js compatibility
    # Note: In Keras 3, just use .save() with .h5 extension
    model.save(output_path / f"{model_name}_final.h5")
    print(f"  ✅ Model saved to: {output_path / f'{model_name}_final.h5'} (for TFjs)")
    
    # Save threshold
    threshold_data = {
        'threshold': float(threshold),
        'threshold_percentile': threshold_percentile,
        'train_errors_mean': float(np.mean(train_errors)),
        'train_errors_std': float(np.std(train_errors)),
        'val_errors_mean': float(np.mean(val_errors)),
        'val_errors_std': float(np.std(val_errors)),
        'test_errors_mean': float(np.mean(test_errors)),
        'test_errors_std': float(np.std(test_errors)),
        'test_normal_rate': float(normal_rate),
        'keypoint_thresholds': {
            name: float(thresh) for name, thresh in zip(keypoint_names, keypoint_thresholds)
        },
        'keypoint_names': keypoint_names
    }
    
    with open(output_path / f"{model_name}_threshold.json", 'w') as f:
        json.dump(threshold_data, f, indent=2)
    print(f"  ✅ Threshold saved to: {output_path / f'{model_name}_threshold.json'}")
    
    # Save training history
    history_data = {
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'mae': [float(x) for x in history.history['mae']],
        'val_mae': [float(x) for x in history.history['val_mae']],
        'epochs_trained': len(history.history['loss'])
    }
    
    with open(output_path / f"{model_name}_history.json", 'w') as f:
        json.dump(history_data, f, indent=2)
    print(f"  ✅ History saved to: {output_path / f'{model_name}_history.json'}")
    
    # Plot results
    plot_training_history(history, output_path / f"{model_name}_training_history.png")
    plot_reconstruction_errors(train_errors, val_errors, test_errors, threshold, 
                              output_path / f"{model_name}_reconstruction_errors.png")
    
    # Save summary
    summary = {
        'model_name': model_name,
        'timestamp': timestamp,
        'architecture': {
            'sequence_length': int(window_size),
            'num_features': int(num_features),
            'latent_dim': int(latent_dim),
            'encoder': 'BiLSTM(64) -> Dropout -> BiLSTM(32) -> Dense(latent_dim)',
            'decoder': 'RepeatVector -> BiLSTM(32) -> Dropout -> BiLSTM(64) -> Dense(num_features)'
        },
        'training': {
            'epochs': int(len(history.history['loss'])),
            'batch_size': int(batch_size),
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'best_val_loss': float(min(history.history['val_loss']))
        },
        'data': {
            'train_size': int(len(train_data)),
            'val_size': int(len(val_data)),
            'test_size': int(len(test_data))
        },
        'threshold': threshold_data,
        'files': {
            'model_keras': f"{model_name}_final.keras",
            'model_h5': f"{model_name}_final.h5",
            'best_model': f"{model_name}_best.h5",
            'threshold': f"{model_name}_threshold.json",
            'history': f"{model_name}_history.json",
            'training_plot': f"{model_name}_training_history.png",
            'error_plot': f"{model_name}_reconstruction_errors.png"
        }
    }
    
    with open(output_path / f"{model_name}_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  ✅ Summary saved to: {output_path / f'{model_name}_summary.json'}")
    
    print("\n" + "=" * 80)
    print("✅ Training complete!")
    print("=" * 80)
    print(f"\n📁 All results saved to: {output_path}")
    print(f"\n🎯 Model ready for inference!")
    print(f"   Use threshold: {threshold:.6f}")
    print(f"   Classification: error < threshold → Normal, error ≥ threshold → Abnormal")
    
    return model, threshold, history


if __name__ == "__main__":
    # Configuration
    DATA_FILE = "data/processed/training_data_16landmarks.h5"  # 16 features (8 landmarks)
    OUTPUT_DIR = "models"
    EPOCHS = 100
    BATCH_SIZE = 32
    LATENT_DIM = 32  # Increased from 16 for more features
    THRESHOLD_PERCENTILE = 85  # Lowered from 95 for more sensitive detection
    
    print("=" * 80)
    print("BiLSTM Autoencoder Training - Normal Gait Pattern Learning")
    print("=" * 80)
    print(f"Data file: {DATA_FILE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Max epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Latent dimension: {LATENT_DIM}")
    print(f"Threshold percentile: {THRESHOLD_PERCENTILE}")
    print("=" * 80)
    print()
    
    # Check if data file exists
    if not Path(DATA_FILE).exists():
        print(f"❌ ERROR: Data file not found: {DATA_FILE}")
        print("Run 02_prepare_data.py first!")
        exit(1)
    
    # Train model
    model, threshold, history = train_autoencoder(
        DATA_FILE,
        output_dir=OUTPUT_DIR,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        latent_dim=LATENT_DIM,
        threshold_percentile=THRESHOLD_PERCENTILE
    )
    
    print("\n✅ All done! Model is ready for testing on abnormal gait data.")
