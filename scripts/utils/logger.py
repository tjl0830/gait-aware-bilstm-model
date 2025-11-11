"""
Centralized Logging Utility for GaitAware BiLSTM
================================================

Provides consistent logging across all scripts with:
- Different log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Console and file output
- Timestamped log files
- Formatted messages

Author: GaitAware Project
Date: November 11, 2025
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(name, log_dir='logs', console_level=logging.INFO, file_level=logging.DEBUG):
    """
    Set up a logger with both console and file handlers.
    
    Args:
        name: Name of the logger (usually __name__ from calling module)
        log_dir: Directory to store log files (default: 'logs')
        console_level: Logging level for console output (default: INFO)
        file_level: Logging level for file output (default: DEBUG)
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)  # Capture all levels
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Create logs directory if it doesn't exist
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_formatter = logging.Formatter(
        '%(levelname)s: %(message)s'
    )
    
    # Console handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (timestamped log file)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_path / f"{name.replace('.', '_')}_{timestamp}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    logger.info(f"Logger initialized. Log file: {log_file}")
    
    return logger


def get_logger(name):
    """
    Get an existing logger or create a new one with default settings.
    
    Args:
        name: Name of the logger
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger


# Example usage
if __name__ == "__main__":
    # Test the logger
    logger = setup_logger(__name__)
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")
    
    print("\n✅ Logger test complete. Check logs/ directory for log file.")
