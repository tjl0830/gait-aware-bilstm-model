"""
K-Fold Cross-Validation for BiLSTM Autoencoder
===============================================

Validates model robustness using k-fold cross-validation.
Does NOT save models - only calculates statistical metrics (mean ± std).

For production model training, use 03_train_model.py instead.

Author: GaitAware Project
Date: November 12, 2025
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import h5py
import numpy as np
import json
from datetime import datetime
from sklearn.model_selection import KFold
from tqdm import tqdm

from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils.logger import setup_logger
from utils.config import get_config

# Initialize logger
logger = setup_logger(__name__)


def build_bilstm_autoencoder(input_shape, latent_dim=32, dropout_rate=0.2):
    """Build BiLSTM autoencoder model (same as 03_train_model.py)."""
    logger.debug(f"Building model with input_shape={input_shape}, latent_dim={latent_dim}")
    
    # Encoder
    encoder_input = layers.Input(shape=input_shape, name='encoder_input')
    
    # First BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, name='lstm1'),
        name='encoder_bilstm1'
    )(encoder_input)
    x = layers.Dropout(dropout_rate, name='encoder_dropout1')(x)
    
    # Second BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=False, name='lstm2'),
        name='encoder_bilstm2'
    )(x)
    x = layers.Dropout(dropout_rate, name='encoder_dropout2')(x)
    
    # Latent space
    latent = layers.Dense(latent_dim, activation='relu', name='latent')(x)
    
    # Decoder
    x = layers.RepeatVector(input_shape[0], name='decoder_repeat')(latent)
    
    # First BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=True, name='lstm3'),
        name='decoder_bilstm1'
    )(x)
    x = layers.Dropout(dropout_rate, name='decoder_dropout1')(x)
    
    # Second BiLSTM layer
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, name='lstm4'),
        name='decoder_bilstm2'
    )(x)
    x = layers.Dropout(dropout_rate, name='decoder_dropout2')(x)
    
    # Output layer
    decoder_output = layers.TimeDistributed(
        layers.Dense(input_shape[1]),
        name='decoder_output'
    )(x)
    
    # Build model
    model = models.Model(encoder_input, decoder_output, name='bilstm_autoencoder')
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model


def train_fold(fold_num, train_data, val_data, config):
    """Train model on one fold."""
    logger.info(f"Training Fold {fold_num}...")
    
    # Build model
    input_shape = (train_data.shape[1], train_data.shape[2])
    model = build_bilstm_autoencoder(
        input_shape,
        latent_dim=config.get('model.latent_dim', 32),
        dropout_rate=config.get('model.dropout_rate', 0.2)
    )
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=config.get('training.early_stopping.patience', 15),
        restore_best_weights=True,
        verbose=0
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=config.get('training.reduce_lr.factor', 0.5),
        patience=config.get('training.reduce_lr.patience', 5),
        min_lr=config.get('training.reduce_lr.min_lr', 0.00001),
        verbose=0
    )
    
    # Train
    history = model.fit(
        train_data, train_data,
        validation_data=(val_data, val_data),
        epochs=config.get('training.epochs', 100),
        batch_size=config.get('training.batch_size', 32),
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    
    # Calculate metrics
    train_pred = model.predict(train_data, verbose=0)
    val_pred = model.predict(val_data, verbose=0)
    
    train_errors = np.mean(np.square(train_data - train_pred), axis=(1, 2))
    val_errors = np.mean(np.square(val_data - val_pred), axis=(1, 2))
    
    metrics = {
        'train_loss': float(np.mean(train_errors)),
        'val_loss': float(np.mean(val_errors)),
        'train_mae': float(np.mean(np.abs(train_data - train_pred))),
        'val_mae': float(np.mean(np.abs(val_data - val_pred))),
        'epochs_trained': len(history.history['loss']),
        'best_epoch': int(np.argmin(history.history['val_loss'])) + 1
    }
    
    logger.info(f"Fold {fold_num} - Val Loss: {metrics['val_loss']:.6f}, "
                f"Epochs: {metrics['epochs_trained']}")
    
    return metrics, model


def kfold_cross_validation(data_file, n_splits=5, output_dir='results/validation'):
    """
    Perform k-fold cross-validation for model validation.
    
    Note: This script does NOT save trained models. It only calculates
    statistical metrics to validate model robustness. For production
    model training, use 03_train_model.py instead.
    
    Args:
        data_file: Path to HDF5 training data
        n_splits: Number of folds (default: 5)
        output_dir: Directory to save validation results (default: 'results/validation')
    """
    config = get_config()
    
    logger.info("=" * 80)
    logger.info("K-Fold Cross-Validation Training")
    logger.info("=" * 80)
    logger.info(f"Data file: {data_file}")
    logger.info(f"Number of folds: {n_splits}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 80)
    
    # Load data
    logger.info("Loading data...")
    with h5py.File(data_file, 'r') as f:
        # support structured HDF5 where each split is a group with 'windows' dataset
        if 'train' in f and 'windows' in f['train']:
            train_data = f['train']['windows'][:]
        else:
            train_data = f['train'][:]

        if 'val' in f and 'windows' in f['val']:
            val_data = f['val']['windows'][:]
        else:
            val_data = f['val'][:]

        if 'test' in f and 'windows' in f['test']:
            test_data = f['test']['windows'][:]
        else:
            test_data = f['test'][:]

        logger.info(f"  Train: {train_data.shape}")
        logger.info(f"  Val: {val_data.shape}")
        logger.info(f"  Test: {test_data.shape}")
    
    # Combine train and val for k-fold
    all_data = np.concatenate([train_data, val_data], axis=0)
    logger.info(f"\nCombined data for k-fold: {all_data.shape}")
    
    # K-Fold split
    # NOTE: sklearn.KFold uses `random_state` (not `random_seed`). Use random_state for reproducible shuffles.
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Store results
    fold_results = []
    
    # Train each fold
    logger.info(f"\nTraining {n_splits} folds...")
    for fold_num, (train_idx, val_idx) in enumerate(kfold.split(all_data), 1):
        fold_train = all_data[train_idx]
        fold_val = all_data[val_idx]
        
        logger.info(f"\nFold {fold_num}/{n_splits}:")
        logger.info(f"  Train: {len(train_idx)} samples")
        logger.info(f"  Val: {len(val_idx)} samples")
        
        metrics, model = train_fold(fold_num, fold_train, fold_val, config)
        fold_results.append(metrics)
    
    # Calculate statistics
    logger.info("\n" + "=" * 80)
    logger.info("Cross-Validation Results")
    logger.info("=" * 80)
    
    metrics_names = ['train_loss', 'val_loss', 'train_mae', 'val_mae']
    statistics = {}
    
    for metric_name in metrics_names:
        values = [fold[metric_name] for fold in fold_results]
        mean_val = np.mean(values)
        std_val = np.std(values)
        statistics[metric_name] = {
            'mean': float(mean_val),
            'std': float(std_val),
            'values': values
        }
        
        logger.info(f"{metric_name.upper()}: {mean_val:.6f} ± {std_val:.6f}")
    
    # Epochs statistics
    epochs_values = [fold['epochs_trained'] for fold in fold_results]
    logger.info(f"EPOCHS: {np.mean(epochs_values):.1f} ± {np.std(epochs_values):.1f}")
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = Path(output_dir) / f"kfold_results_{timestamp}.json"
    
    results = {
        'n_splits': n_splits,
        'timestamp': timestamp,
        'data_file': str(data_file),
        'statistics': statistics,
        'fold_results': fold_results
    }
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✅ Results saved to: {results_file}")
    logger.info("=" * 80)
    
    return statistics, fold_results


if __name__ == "__main__":
    # Load configuration
    config = get_config()
    
    # Parameters
    DATA_FILE = config.get('paths.processed_data', 'data/processed/training_data_16landmarks.h5')
    N_SPLITS = 5
    OUTPUT_DIR = 'results/validation'  # Changed from 'models' to 'results/validation'
    
    # Check if data file exists
    if not Path(DATA_FILE).exists():
        logger.error(f"Data file not found: {DATA_FILE}")
        logger.error("Please run 02_prepare_training_data.py first")
        sys.exit(1)
    
    # Run k-fold cross-validation
    try:
        statistics, fold_results = kfold_cross_validation(DATA_FILE, N_SPLITS, OUTPUT_DIR)
        logger.info("\n✅ K-Fold cross-validation complete!")
    except Exception as e:
        logger.error(f"Error during cross-validation: {e}", exc_info=True)
        sys.exit(1)
