"""
Configuration Management Utility
=================================

Loads and provides access to configuration settings from config.yaml

Author: GaitAware Project
Date: November 11, 2025
"""

import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """Configuration manager for GaitAware BiLSTM system."""
    
    def __init__(self, config_path='config/config.yaml'):
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to config.yaml file
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
    
    def _load_config(self) -> Dict:
        """Load YAML configuration file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'paths.raw_features')
            default: Default value if key not found
            
        Returns:
            Configuration value
            
        Example:
            config.get('model.latent_dim')  # Returns 32
            config.get('training.epochs')    # Returns 100
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'training.epochs')
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, output_path: str = None) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            output_path: Output path (default: overwrite original)
        """
        output_path = output_path or self.config_path
        
        with open(output_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access."""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dictionary-style assignment."""
        self.set(key, value)
    
    def to_dict(self) -> Dict:
        """Return configuration as dictionary."""
        return self._config.copy()


# Global configuration instance
_config = None


def get_config(config_path='config/config.yaml') -> Config:
    """
    Get global configuration instance (singleton pattern).
    
    Args:
        config_path: Path to config.yaml file
        
    Returns:
        Config instance
    """
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config


# Example usage
if __name__ == "__main__":
    # Load config
    config = get_config()
    
    print("=" * 60)
    print("Configuration Test")
    print("=" * 60)
    
    # Test various config access methods
    print(f"\nProject Name: {config.get('project.name')}")
    print(f"Model Version: {config.get('project.version')}")
    print(f"Latent Dimension: {config.get('model.latent_dim')}")
    print(f"Training Epochs: {config.get('training.epochs')}")
    print(f"Batch Size: {config.get('training.batch_size')}")
    print(f"Window Size: {config.get('data_preparation.window_size')}")
    print(f"Threshold Percentile: {config.get('anomaly_detection.threshold_percentile')}")
    
    # Test paths
    print(f"\nData Paths:")
    print(f"  Raw Features: {config.get('paths.raw_features')}")
    print(f"  Processed Data: {config.get('paths.processed_data')}")
    print(f"  Production Model: {config.get('paths.production_model')}")
    
    # Test default value
    print(f"\nNon-existent key: {config.get('foo.bar', 'default_value')}")
    
    print("\n✅ Configuration test complete!")
