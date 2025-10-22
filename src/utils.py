"""
Utility functions for the CNN-based Network Intrusion Detection System
Contains common helper functions, logging setup, and system utilities
"""

import os
import pickle
import json
import time
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Tuple, Optional, Union
from pathlib import Path
import logging
from loguru import logger
import yaml

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Setup logging configuration for the application
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
    """
    # Remove default logger
    logger.remove()
    
    # Add console logger
    logger.add(
        sink=lambda msg: print(msg, end=""),
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>"
    )
    
    # Add file logger if specified
    if log_file:
        logger.add(
            sink=log_file,
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            rotation="10 MB",
            retention="7 days"
        )

def create_directories(directories: List[str]) -> None:
    """
    Create directories if they don't exist
    
    Args:
        directories: List of directory paths to create
    """
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def save_pickle(obj: Any, filepath: str) -> None:
    """
    Save object to pickle file
    
    Args:
        obj: Object to save
        filepath: Path to save the pickle file
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(obj, f)
        logger.info(f"Saved object to {filepath}")
    except Exception as e:
        logger.error(f"Error saving pickle file {filepath}: {str(e)}")
        raise

def load_pickle(filepath: str) -> Any:
    """
    Load object from pickle file
    
    Args:
        filepath: Path to the pickle file
        
    Returns:
        Loaded object
    """
    try:
        with open(filepath, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Loaded object from {filepath}")
        return obj
    except Exception as e:
        logger.error(f"Error loading pickle file {filepath}: {str(e)}")
        raise

def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary to JSON file
    
    Args:
        data: Dictionary to save
        filepath: Path to save the JSON file
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4, default=str)
        logger.info(f"Saved JSON to {filepath}")
    except Exception as e:
        logger.error(f"Error saving JSON file {filepath}: {str(e)}")
        raise

def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load dictionary from JSON file
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Loaded dictionary
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded JSON from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON file {filepath}: {str(e)}")
        raise

def save_yaml(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary to YAML file
    
    Args:
        data: Dictionary to save
        filepath: Path to save the YAML file
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, indent=2)
        logger.info(f"Saved YAML to {filepath}")
    except Exception as e:
        logger.error(f"Error saving YAML file {filepath}: {str(e)}")
        raise

def load_yaml(filepath: str) -> Dict[str, Any]:
    """
    Load dictionary from YAML file
    
    Args:
        filepath: Path to the YAML file
        
    Returns:
        Loaded dictionary
    """
    try:
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        logger.info(f"Loaded YAML from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading YAML file {filepath}: {str(e)}")
        raise

def measure_time(func):
    """
    Decorator to measure function execution time
    
    Args:
        func: Function to measure
        
    Returns:
        Wrapper function that measures execution time
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        logger.info(f"Function {func.__name__} executed in {execution_time:.4f} seconds")
        return result
    return wrapper

def get_memory_usage() -> float:
    """
    Get current memory usage in MB
    
    Returns:
        Memory usage in MB
    """
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        return memory_mb
    except ImportError:
        logger.warning("psutil not installed, cannot measure memory usage")
        return 0.0

def set_random_seeds(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    
    logger.info(f"Set random seed to {seed}")

def validate_file_exists(filepath: str) -> bool:
    """
    Check if file exists and is readable
    
    Args:
        filepath: Path to check
        
    Returns:
        True if file exists and is readable, False otherwise
    """
    if not os.path.exists(filepath):
        logger.error(f"File does not exist: {filepath}")
        return False
    
    if not os.path.isfile(filepath):
        logger.error(f"Path is not a file: {filepath}")
        return False
    
    if not os.access(filepath, os.R_OK):
        logger.error(f"File is not readable: {filepath}")
        return False
    
    return True

def get_file_size(filepath: str) -> str:
    """
    Get human-readable file size
    
    Args:
        filepath: Path to file
        
    Returns:
        Human-readable file size string
    """
    if not validate_file_exists(filepath):
        return "Unknown"
    
    size_bytes = os.path.getsize(filepath)
    
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes/1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes/(1024**2):.1f} MB"
    else:
        return f"{size_bytes/(1024**3):.1f} GB"

def print_dataframe_info(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """
    Print comprehensive information about a DataFrame
    
    Args:
        df: DataFrame to analyze
        name: Name for the DataFrame (for logging)
    """
    logger.info(f"\n=== {name} Information ===")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Data types:\n{df.dtypes}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")
    logger.info(f"Duplicate rows: {df.duplicated().sum()}")

def create_model_metadata(model_name: str, config: Dict[str, Any], 
                         performance: Dict[str, float]) -> Dict[str, Any]:
    """
    Create metadata dictionary for model tracking
    
    Args:
        model_name: Name of the model
        config: Model configuration
        performance: Performance metrics
        
    Returns:
        Metadata dictionary
    """
    metadata = {
        "model_name": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "performance": performance,
        "version": "1.0.0"
    }
    return metadata

class ProgressTracker:
    """Simple progress tracker for long-running operations"""
    
    def __init__(self, total_steps: int, description: str = "Processing"):
        self.total_steps = total_steps
        self.current_step = 0
        self.description = description
        self.start_time = time.time()
    
    def update(self, step: int = 1) -> None:
        """Update progress by specified steps"""
        self.current_step += step
        progress = (self.current_step / self.total_steps) * 100
        elapsed_time = time.time() - self.start_time
        
        if self.current_step < self.total_steps:
            eta = (elapsed_time / self.current_step) * (self.total_steps - self.current_step)
            logger.info(f"{self.description}: {progress:.1f}% ({self.current_step}/{self.total_steps}) - ETA: {eta:.1f}s")
        else:
            logger.info(f"{self.description}: Complete! Total time: {elapsed_time:.1f}s")
    
    def finish(self) -> None:
        """Mark progress as complete"""
        self.current_step = self.total_steps
        elapsed_time = time.time() - self.start_time
        logger.info(f"{self.description}: Complete! Total time: {elapsed_time:.1f}s")