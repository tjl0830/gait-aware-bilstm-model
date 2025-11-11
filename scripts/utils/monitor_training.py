"""
Training Progress Monitor
=========================

Quick script to check training progress while model is training.
Shows current epoch, loss, and estimated time remaining.
"""

import json
import os
from pathlib import Path
from datetime import datetime

def find_latest_training():
    """Find the most recent training run"""
    models_path = Path("models")
    history_files = list(models_path.glob("*_history.json"))
    
    if not history_files:
        return None
    
    # Sort by modification time
    latest = max(history_files, key=lambda p: p.stat().st_mtime)
    return latest

def monitor_training():
    """Monitor training progress"""
    print("=" * 80)
    print("TRAINING PROGRESS MONITOR")
    print("=" * 80)
    
    history_file = find_latest_training()
    
    if not history_file:
        print("\n⏳ No training in progress or not started yet...")
        print("   Waiting for training to begin...")
        return
    
    # Load history
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    model_name = history_file.stem.replace('_history', '')
    epochs_completed = history.get('epochs_trained', len(history.get('loss', [])))
    
    print(f"\n📊 Model: {model_name}")
    print(f"📈 Progress: {epochs_completed}/100 epochs")
    print(f"⏱️  Status: {'✅ COMPLETED' if epochs_completed >= 100 else '🔄 TRAINING...'}")
    
    if epochs_completed > 0:
        # Show latest metrics
        train_loss = history['loss'][-1] if history.get('loss') else None
        val_loss = history['val_loss'][-1] if history.get('val_loss') else None
        
        print(f"\n📉 Latest Metrics (Epoch {epochs_completed}):")
        if train_loss:
            print(f"   Train Loss: {train_loss:.6f}")
        if val_loss:
            print(f"   Val Loss:   {val_loss:.6f}")
        
        # Show best metrics so far
        if history.get('val_loss'):
            best_val_loss = min(history['val_loss'])
            best_epoch = history['val_loss'].index(best_val_loss) + 1
            print(f"\n🏆 Best So Far:")
            print(f"   Epoch: {best_epoch}")
            print(f"   Val Loss: {best_val_loss:.6f}")
        
        # Show trend
        if len(history.get('loss', [])) >= 5:
            recent_train = history['loss'][-5:]
            recent_val = history['val_loss'][-5:]
            
            train_trend = "📉 Decreasing" if recent_train[-1] < recent_train[0] else "📈 Increasing"
            val_trend = "📉 Decreasing" if recent_val[-1] < recent_val[0] else "📈 Increasing"
            
            print(f"\n📊 Recent Trend (Last 5 epochs):")
            print(f"   Train Loss: {train_trend}")
            print(f"   Val Loss:   {val_trend}")
    
    print("\n" + "=" * 80)
    
    if epochs_completed < 100:
        print("ℹ️  Training in progress... Run this script again to check status")
        print("   Or wait for training to complete (~20 minutes)")
    else:
        print("✅ Training completed! Check results:")
        print(f"   - Model: models/{model_name}_best.keras")
        print(f"   - Threshold: models/{model_name}_threshold.json")
        print(f"   - Plots: models/{model_name}_*.png")
    
    print("=" * 80)

if __name__ == "__main__":
    monitor_training()
