# Performance Optimization Module
import time
import os
import pickle
import hashlib
import psutil
import numpy as np
import pandas as pd
import logging
from typing import Any, Callable, Generator, Tuple, Optional, Union, Dict
from pathlib import Path
import tensorflow as tf
from threading import Lock
import gc

logger = logging.getLogger(__name__)

class ProgressBar:
    """Enhanced progress bar with ETA, memory monitoring, and visual indicators"""
    
    def __init__(self, total: int, description: str = "Processing", show_memory: bool = True):
        self.total = total
        self.description = description
        self.current = 0
        self.start_time = time.time()
        self.show_memory = show_memory
        self.last_update_time = time.time()
        self.update_interval = 0.5  # Update every 0.5 seconds minimum
        
        # Initialize display
        self._print_progress()
    
    def update(self, increment: int = 1):
        """Update progress with throttling to avoid excessive output"""
        self.current += increment
        current_time = time.time()
        
        # Throttle updates to avoid spam
        if current_time - self.last_update_time >= self.update_interval or self.current >= self.total:
            self._print_progress()
            self.last_update_time = current_time
    
    def _print_progress(self):
        """Print formatted progress information"""
        progress = min(self.current / self.total * 100, 100.0)
        elapsed = time.time() - self.start_time
        
        # Calculate ETA
        if self.current > 0 and self.current < self.total:
            eta = (elapsed / self.current) * (self.total - self.current)
            eta_str = f"ETA: {eta:.1f}s"
        else:
            eta_str = "ETA: --"
        
        # Memory usage
        memory_str = ""
        if self.show_memory:
            memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
            memory_str = f"Memory: {memory_mb:.1f}MB"
        
        # Progress bar visualization
        bar_length = 30
        filled_length = int(bar_length * progress / 100)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        print(f"\r{self.description}: [{bar}] {self.current}/{self.total} "
              f"({progress:.1f}%) - {elapsed:.1f}s - {eta_str} - {memory_str}", 
              end='', flush=True)
        
        if self.current >= self.total:
            print()  # New line when complete
    
    def close(self):
        """Complete the progress bar"""
        self.current = self.total
        self._print_progress()
        elapsed = time.time() - self.start_time
        print(f"\n{self.description} completed in {elapsed:.2f} seconds")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

class DataCache:
    """Intelligent caching system for preprocessed data and expensive computations"""
    
    def __init__(self, cache_dir: str = "cache", max_size_mb: int = 1000):
        self.cache_dir = Path(cache_dir)
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.cache_dir.mkdir(exist_ok=True)
        self._lock = Lock()
        
        # Create metadata file for cache management
        self.metadata_file = self.cache_dir / "cache_metadata.pkl"
        self.metadata = self._load_metadata()
        
        logger.info(f"Cache initialized: {cache_dir}, max size: {max_size_mb}MB")
        self._cleanup_if_needed()
    
    def _load_metadata(self) -> Dict:
        """Load cache metadata or create new"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache metadata: {e}")
        return {}
    
    def _save_metadata(self):
        """Save cache metadata"""
        try:
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(self.metadata, f)
        except Exception as e:
            logger.error(f"Failed to save cache metadata: {e}")
    
    def _get_cache_size(self) -> int:
        """Calculate total cache size in bytes"""
        total_size = 0
        for file_path in self.cache_dir.glob("*.pkl"):
            if file_path != self.metadata_file:
                total_size += file_path.stat().st_size
        return total_size
    
    def _cleanup_if_needed(self):
        """Remove old cache files if size limit exceeded"""
        current_size = self._get_cache_size()
        if current_size <= self.max_size_bytes:
            return
        
        # Sort files by access time (LRU eviction)
        cache_files = []
        for key, meta in self.metadata.items():
            file_path = self.cache_dir / f"{key}.pkl"
            if file_path.exists():
                cache_files.append((meta.get('last_access', 0), key, file_path))
        
        cache_files.sort()  # Oldest first
        
        # Remove files until under limit
        for _, key, file_path in cache_files:
            if current_size <= self.max_size_bytes:
                break
            
            try:
                file_size = file_path.stat().st_size
                file_path.unlink()
                del self.metadata[key]
                current_size -= file_size
                logger.info(f"Evicted cache entry: {key}")
            except Exception as e:
                logger.error(f"Failed to remove cache file {file_path}: {e}")
        
        self._save_metadata()
    
    def _generate_key(self, data: Any) -> str:
        """Generate cache key from data"""
        if isinstance(data, (str, int, float, bool)):
            key_str = str(data)
        elif isinstance(data, (list, tuple)):
            key_str = str(sorted(data) if all(isinstance(x, (str, int, float)) for x in data) else data)
        elif isinstance(data, dict):
            key_str = str(sorted(data.items()))
        elif hasattr(data, 'shape'):  # numpy arrays, pandas dataframes
            key_str = f"{type(data).__name__}_{data.shape}_{hash(str(data.values.tobytes()) if hasattr(data, 'values') else data.tobytes())}"
        else:
            key_str = str(data)
        
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Retrieve cached data"""
        with self._lock:
            if key not in self.metadata:
                return None
            
            file_path = self.cache_dir / f"{key}.pkl"
            if not file_path.exists():
                # Clean up stale metadata
                del self.metadata[key]
                self._save_metadata()
                return None
            
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                
                # Update access time
                self.metadata[key]['last_access'] = time.time()
                self.metadata[key]['access_count'] = self.metadata[key].get('access_count', 0) + 1
                self._save_metadata()
                
                logger.debug(f"Cache hit: {key}")
                return data
            
            except Exception as e:
                logger.error(f"Failed to load cached data {key}: {e}")
                # Remove corrupted cache file
                try:
                    file_path.unlink()
                    del self.metadata[key]
                    self._save_metadata()
                except:
                    pass
                return None
    
    def put(self, key: str, value: Any, metadata: Optional[Dict] = None):
        """Store data in cache"""
        with self._lock:
            file_path = self.cache_dir / f"{key}.pkl"
            
            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(value, f)
                
                # Update metadata
                self.metadata[key] = {
                    'created': time.time(),
                    'last_access': time.time(),
                    'access_count': 0,
                    'size_bytes': file_path.stat().st_size,
                    **(metadata or {})
                }
                self._save_metadata()
                
                logger.debug(f"Cached data: {key}")
                
                # Check if cleanup needed
                self._cleanup_if_needed()
                
            except Exception as e:
                logger.error(f"Failed to cache data {key}: {e}")
    
    def cached_computation(self, func: Callable, *args, cache_key: Optional[str] = None, **kwargs) -> Any:
        """Execute function with caching"""
        if cache_key is None:
            cache_key = self._generate_key((func.__name__, args, sorted(kwargs.items())))
        
        # Try to get from cache
        result = self.get(cache_key)
        if result is not None:
            return result
        
        # Compute and cache
        logger.info(f"Computing and caching: {func.__name__}")
        result = func(*args, **kwargs)
        self.put(cache_key, result, {'function': func.__name__})
        
        return result
    
    def clear(self):
        """Clear all cached data"""
        with self._lock:
            for file_path in self.cache_dir.glob("*.pkl"):
                try:
                    file_path.unlink()
                except Exception as e:
                    logger.error(f"Failed to remove {file_path}: {e}")
            
            self.metadata.clear()
            self._save_metadata()
            logger.info("Cache cleared")
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        total_files = len(self.metadata)
        total_size = self._get_cache_size()
        
        return {
            'total_files': total_files,
            'total_size_mb': total_size / 1024 / 1024,
            'max_size_mb': self.max_size_bytes / 1024 / 1024,
            'usage_percent': (total_size / self.max_size_bytes) * 100 if self.max_size_bytes > 0 else 0
        }

class MemoryOptimizer:
    """Memory optimization utilities for efficient data processing"""
    
    @staticmethod
    def optimize_dataframe_memory(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
        """Optimize DataFrame memory usage by downcasting numeric types"""
        if verbose:
            start_memory = df.memory_usage(deep=True).sum() / 1024**2
            logger.info(f"Memory usage before optimization: {start_memory:.2f} MB")
        
        df_optimized = df.copy()
        
        # Optimize numeric columns
        for col in df_optimized.columns:
            col_type = df_optimized[col].dtype
            
            if col_type != 'object':
                c_min = df_optimized[col].min()
                c_max = df_optimized[col].max()
                
                if str(col_type)[:3] == 'int':
                    # Integer optimization
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df_optimized[col] = df_optimized[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df_optimized[col] = df_optimized[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df_optimized[col] = df_optimized[col].astype(np.int32)
                    elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                        df_optimized[col] = df_optimized[col].astype(np.int64)
                        
                elif str(col_type)[:5] == 'float':
                    # Float optimization
                    if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                        df_optimized[col] = df_optimized[col].astype(np.float32)
                    else:
                        df_optimized[col] = df_optimized[col].astype(np.float64)
        
        # Optimize categorical columns
        for col in df_optimized.select_dtypes(include=['object']).columns:
            num_unique_values = len(df_optimized[col].unique())
            num_total_values = len(df_optimized[col])
            if num_unique_values / num_total_values < 0.5:  # If less than 50% unique
                df_optimized[col] = df_optimized[col].astype('category')
        
        if verbose:
            end_memory = df_optimized.memory_usage(deep=True).sum() / 1024**2
            reduction = (start_memory - end_memory) / start_memory * 100
            logger.info(f"Memory usage after optimization: {end_memory:.2f} MB")
            logger.info(f"Memory reduction: {reduction:.1f}%")
        
        return df_optimized
    
    @staticmethod
    def monitor_memory_usage(func: Callable) -> Callable:
        """Decorator to monitor memory usage of functions"""
        def wrapper(*args, **kwargs):
            # Get initial memory
            process = psutil.Process()
            initial_memory = process.memory_info().rss / 1024 / 1024
            
            # Execute function
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                
                # Get final memory
                final_memory = process.memory_info().rss / 1024 / 1024
                execution_time = time.time() - start_time
                
                memory_delta = final_memory - initial_memory
                logger.info(f"{func.__name__} - Execution time: {execution_time:.2f}s, "
                           f"Memory change: {memory_delta:+.1f}MB (Final: {final_memory:.1f}MB)")
                
                return result
                
            except Exception as e:
                final_memory = process.memory_info().rss / 1024 / 1024
                memory_delta = final_memory - initial_memory
                logger.error(f"{func.__name__} failed - Memory change: {memory_delta:+.1f}MB")
                raise e
        
        return wrapper
    
    @staticmethod
    def force_garbage_collection():
        """Force garbage collection and return memory freed"""
        initial_memory = psutil.Process().memory_info().rss / 1024 / 1024
        gc.collect()
        final_memory = psutil.Process().memory_info().rss / 1024 / 1024
        freed_memory = initial_memory - final_memory
        
        if freed_memory > 0:
            logger.info(f"Garbage collection freed {freed_memory:.1f}MB")
        
        return freed_memory
    
    @staticmethod
    def get_memory_usage() -> Dict[str, float]:
        """Get current memory usage statistics"""
        process = psutil.Process()
        memory_info = process.memory_info()
        
        return {
            'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
            'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
            'percent': process.memory_percent(),
            'available_mb': psutil.virtual_memory().available / 1024 / 1024
        }

class DataGenerator:
    """Memory-efficient data generator for batch processing"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray = None, batch_size: int = 128, 
                 shuffle: bool = True, preprocessing_func: Optional[Callable] = None):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.preprocessing_func = preprocessing_func
        self.n_samples = len(X)
        self.indices = np.arange(self.n_samples)
        
        logger.info(f"DataGenerator initialized: {self.n_samples} samples, batch_size={batch_size}")
        
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        return int(np.ceil(self.n_samples / self.batch_size))
    
    def __iter__(self):
        """Iterator for batch generation"""
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        for i in range(0, self.n_samples, self.batch_size):
            batch_indices = self.indices[i:i + self.batch_size]
            batch_X = self.X[batch_indices]
            
            # Apply preprocessing if provided
            if self.preprocessing_func:
                batch_X = self.preprocessing_func(batch_X)
            
            if self.y is not None:
                batch_y = self.y[batch_indices]
                yield batch_X, batch_y
            else:
                yield batch_X
    
    def get_batch(self, batch_idx: int) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Get specific batch by index"""
        start_idx = batch_idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, self.n_samples)
        
        batch_indices = self.indices[start_idx:end_idx]
        batch_X = self.X[batch_indices]
        
        if self.preprocessing_func:
            batch_X = self.preprocessing_func(batch_X)
        
        if self.y is not None:
            batch_y = self.y[batch_indices]
            return batch_X, batch_y
        else:
            return batch_X
    
    def reset(self):
        """Reset generator and reshuffle if needed"""
        if self.shuffle:
            np.random.shuffle(self.indices)


class TensorFlowDataGenerator(tf.keras.utils.Sequence):
    """TensorFlow-compatible data generator for memory-efficient training"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 128, 
                 shuffle: bool = True, preprocessing_func: Optional[Callable] = None):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.preprocessing_func = preprocessing_func
        self.indices = np.arange(len(X))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))
    
    def __getitem__(self, idx):
        """Get batch by index"""
        start_idx = idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.X))
        
        batch_indices = self.indices[start_idx:end_idx]
        batch_X = self.X[batch_indices]
        batch_y = self.y[batch_indices]
        
        # Apply preprocessing if provided
        if self.preprocessing_func:
            batch_X = self.preprocessing_func(batch_X)
        
        return batch_X, batch_y
    
    def on_epoch_end(self):
        """Shuffle indices after each epoch"""
        if self.shuffle:
            np.random.shuffle(self.indices)

class BatchProcessor:
    """Enhanced batch processor with progress tracking and memory management"""
    
    def __init__(self, batch_size: int = 128, show_progress: bool = True):
        self.batch_size = batch_size
        self.show_progress = show_progress
        logger.info(f"BatchProcessor initialized with batch_size={batch_size}")
    
    def process_predictions(self, model: Any, X: np.ndarray, predict_proba: bool = False, 
                          description: str = "Processing predictions") -> np.ndarray:
        """Process predictions in batches with progress tracking"""
        n_samples = len(X)
        n_batches = int(np.ceil(n_samples / self.batch_size))
        predictions = []
        
        # Initialize progress bar
        progress_bar = None
        if self.show_progress:
            progress_bar = ProgressBar(n_batches, description)
        
        try:
            for i in range(0, n_samples, self.batch_size):
                batch_X = X[i:i + self.batch_size]
                
                # Make predictions
                if predict_proba and hasattr(model, 'predict_proba'):
                    batch_pred = model.predict_proba(batch_X)
                elif hasattr(model, 'predict'):
                    batch_pred = model.predict(batch_X)
                else:
                    # For TensorFlow models
                    batch_pred = model(batch_X, training=False)
                    if hasattr(batch_pred, 'numpy'):
                        batch_pred = batch_pred.numpy()
                
                predictions.append(batch_pred)
                
                # Update progress
                if progress_bar:
                    progress_bar.update()
                
                # Periodic garbage collection for large datasets
                if len(predictions) % 10 == 0:
                    gc.collect()
            
            return np.concatenate(predictions, axis=0)
            
        finally:
            if progress_bar:
                progress_bar.close()
    
    def process_training_batches(self, generator: DataGenerator, 
                               processing_func: Callable, 
                               description: str = "Processing training batches") -> Any:
        """Process training batches with progress tracking"""
        n_batches = len(generator)
        results = []
        
        progress_bar = None
        if self.show_progress:
            progress_bar = ProgressBar(n_batches, description)
        
        try:
            for batch_data in generator:
                result = processing_func(batch_data)
                results.append(result)
                
                if progress_bar:
                    progress_bar.update()
            
            return results
            
        finally:
            if progress_bar:
                progress_bar.close()
    
    def process_data_transformation(self, data: np.ndarray, transform_func: Callable,
                                  description: str = "Transforming data") -> np.ndarray:
        """Process data transformation in batches"""
        n_samples = len(data)
        n_batches = int(np.ceil(n_samples / self.batch_size))
        transformed_data = []
        
        progress_bar = None
        if self.show_progress:
            progress_bar = ProgressBar(n_batches, description)
        
        try:
            for i in range(0, n_samples, self.batch_size):
                batch_data = data[i:i + self.batch_size]
                transformed_batch = transform_func(batch_data)
                transformed_data.append(transformed_batch)
                
                if progress_bar:
                    progress_bar.update()
            
            return np.concatenate(transformed_data, axis=0)
            
        finally:
            if progress_bar:
                progress_bar.close()

# Global cache instance
_global_cache = None

def get_cache(cache_dir: str = "cache", max_size_mb: int = 1000) -> DataCache:
    """Get or create global cache instance"""
    global _global_cache
    if _global_cache is None:
        _global_cache = DataCache(cache_dir, max_size_mb)
    return _global_cache

def get_optimal_batch_size(data_size: int, memory_limit_mb: int = 1000, 
                          feature_size: int = 1, dtype_size: int = 4) -> int:
    """Calculate optimal batch size based on data size and memory constraints"""
    
    # Estimate memory per sample (in MB)
    memory_per_sample = (feature_size * dtype_size) / (1024 * 1024)
    
    # Calculate max batch size that fits in memory limit
    max_batch_from_memory = int(memory_limit_mb / memory_per_sample) if memory_per_sample > 0 else 1024
    
    # Calculate reasonable batch size based on data size
    reasonable_batch = min(512, max(32, data_size // 100))
    
    # Use the smaller of the two, but ensure minimum of 16
    optimal_batch = max(16, min(max_batch_from_memory, reasonable_batch))
    
    logger.info(f"Optimal batch size calculated: {optimal_batch} "
               f"(data_size={data_size}, memory_limit={memory_limit_mb}MB)")
    
    return optimal_batch

def cached(cache_key: str = None, cache_dir: str = "cache", expire_hours: Optional[float] = None):
    """Decorator for caching function results"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            cache = get_cache(cache_dir)
            
            # Generate cache key if not provided
            if cache_key is None:
                key = cache._generate_key((func.__name__, args, sorted(kwargs.items())))
            else:
                key = cache_key
            
            # Check if cached result exists and is not expired
            cached_result = cache.get(key)
            if cached_result is not None:
                # Check expiration if specified
                if expire_hours is not None:
                    metadata = cache.metadata.get(key, {})
                    created_time = metadata.get('created', 0)
                    if time.time() - created_time > expire_hours * 3600:
                        logger.info(f"Cache expired for {func.__name__}, recomputing...")
                    else:
                        return cached_result
                else:
                    return cached_result
            
            # Compute and cache result
            logger.info(f"Computing and caching result for {func.__name__}")
            result = func(*args, **kwargs)
            cache.put(key, result, {'function': func.__name__})
            
            return result
        return wrapper
    return decorator

class PerformanceMonitor:
    """Monitor and log performance metrics during operations"""
    
    def __init__(self, name: str):
        self.name = name
        self.start_time = None
        self.start_memory = None
        self.checkpoints = []
    
    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.start_memory = psutil.Process().memory_info().rss / 1024 / 1024
        logger.info(f"Performance monitoring started for {self.name}")
    
    def checkpoint(self, description: str):
        """Add a checkpoint"""
        if self.start_time is None:
            logger.warning("Performance monitoring not started")
            return
        
        current_time = time.time()
        current_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        elapsed = current_time - self.start_time
        memory_delta = current_memory - self.start_memory
        
        checkpoint_data = {
            'description': description,
            'elapsed_time': elapsed,
            'memory_mb': current_memory,
            'memory_delta': memory_delta,
            'timestamp': current_time
        }
        
        self.checkpoints.append(checkpoint_data)
        logger.info(f"{self.name} - {description}: {elapsed:.2f}s, "
                   f"Memory: {current_memory:.1f}MB ({memory_delta:+.1f}MB)")
    
    def finish(self) -> Dict:
        """Finish monitoring and return summary"""
        if self.start_time is None:
            return {}
        
        total_time = time.time() - self.start_time
        final_memory = psutil.Process().memory_info().rss / 1024 / 1024
        total_memory_delta = final_memory - self.start_memory
        
        summary = {
            'name': self.name,
            'total_time': total_time,
            'total_memory_delta': total_memory_delta,
            'final_memory_mb': final_memory,
            'checkpoints': self.checkpoints
        }
        
        logger.info(f"{self.name} completed - Total time: {total_time:.2f}s, "
                   f"Memory change: {total_memory_delta:+.1f}MB")
        
        return summary

def create_memory_efficient_generator(X: np.ndarray, y: np.ndarray = None, 
                                    batch_size: int = None, shuffle: bool = True,
                                    preprocessing_func: Optional[Callable] = None) -> DataGenerator:
    """Create memory-efficient data generator with optimal batch size"""
    if batch_size is None:
        batch_size = get_optimal_batch_size(len(X), feature_size=X.shape[1] if len(X.shape) > 1 else 1)
    
    return DataGenerator(X, y, batch_size, shuffle, preprocessing_func)

def optimize_tensorflow_memory():
    """Optimize TensorFlow memory usage"""
    try:
        # Enable memory growth for GPU
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"Enabled memory growth for {len(gpus)} GPU(s)")
        
        # Set mixed precision policy for better performance
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        logger.info("Enabled mixed precision training")
        
    except Exception as e:
        logger.warning(f"Failed to optimize TensorFlow memory: {e}")

# Initialize TensorFlow optimizations
optimize_tensorflow_memory()


class StreamlitProgressBar:
    """Streamlit-compatible progress bar for dashboard operations"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.description = description
        self.current = 0
        self.start_time = time.time()
        
        # Import streamlit only when needed
        try:
            import streamlit as st
            self.st = st
            self.progress_bar = st.progress(0)
            self.status_text = st.empty()
            self.status_text.text(f"{description}: 0/{total}")
        except ImportError:
            self.st = None
            self.progress_bar = None
            self.status_text = None
            # Fallback to console progress bar
            logger.info(f"Starting {description}: 0/{total}")
    
    def update(self, increment: int = 1):
        """Update progress bar"""
        self.current += increment
        progress = min(self.current / self.total, 1.0)
        elapsed = time.time() - self.start_time
        
        if self.st and self.progress_bar and self.status_text:
            # Update Streamlit components
            self.progress_bar.progress(progress)
            
            # Calculate ETA
            if self.current > 0 and self.current < self.total:
                eta = (elapsed / self.current) * (self.total - self.current)
                eta_str = f"ETA: {eta:.1f}s"
            else:
                eta_str = "Complete" if self.current >= self.total else "Starting..."
            
            self.status_text.text(f"{self.description}: {self.current}/{self.total} "
                                f"({progress*100:.1f}%) - {elapsed:.1f}s - {eta_str}")
        else:
            # Fallback to logging
            logger.info(f"{self.description}: {self.current}/{self.total} ({progress*100:.1f}%)")
    
    def close(self):
        """Complete the progress bar"""
        self.current = self.total
        elapsed = time.time() - self.start_time
        
        if self.st and self.progress_bar and self.status_text:
            self.progress_bar.progress(1.0)
            self.status_text.text(f"{self.description} completed in {elapsed:.2f} seconds")
        else:
            logger.info(f"{self.description} completed in {elapsed:.2f} seconds")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_system_performance_info() -> Dict:
    """Get comprehensive system performance information"""
    try:
        # CPU information
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()
        
        # Memory information
        memory = psutil.virtual_memory()
        
        # Disk information (use current directory on Windows)
        try:
            disk = psutil.disk_usage('.')
        except:
            disk = psutil.disk_usage('C:')  # Fallback for Windows
        
        # Process information
        process = psutil.Process()
        process_memory = process.memory_info()
        
        return {
            'cpu': {
                'percent': cpu_percent,
                'count': cpu_count,
                'frequency': dict(psutil.cpu_freq()._asdict()) if psutil.cpu_freq() else None
            },
            'memory': {
                'total_gb': memory.total / (1024**3),
                'available_gb': memory.available / (1024**3),
                'used_gb': memory.used / (1024**3),
                'percent': memory.percent
            },
            'disk': {
                'total_gb': disk.total / (1024**3),
                'free_gb': disk.free / (1024**3),
                'used_gb': disk.used / (1024**3),
                'percent': (disk.used / disk.total) * 100
            },
            'process': {
                'memory_mb': process_memory.rss / (1024**2),
                'memory_percent': process.memory_percent(),
                'cpu_percent': process.cpu_percent()
            }
        }
    except Exception as e:
        logger.error(f"Failed to get system performance info: {e}")
        return {}


def optimize_for_dashboard():
    """Optimize performance settings for dashboard usage"""
    try:
        # Set optimal cache size for dashboard
        cache = get_cache(max_size_mb=500)  # Smaller cache for dashboard
        
        # Force garbage collection
        MemoryOptimizer.force_garbage_collection()
        
        # Log current performance
        perf_info = get_system_performance_info()
        logger.info(f"Dashboard optimization complete. Memory usage: {perf_info.get('process', {}).get('memory_mb', 0):.1f}MB")
        
        return True
    except Exception as e:
        logger.error(f"Dashboard optimization failed: {e}")
        return False


class AsyncBatchProcessor:
    """Asynchronous batch processor for non-blocking operations"""
    
    def __init__(self, batch_size: int = 128):
        self.batch_size = batch_size
        self.results = []
        
    async def process_async(self, data: np.ndarray, process_func: Callable, 
                          description: str = "Processing") -> np.ndarray:
        """Process data asynchronously with progress updates"""
        import asyncio
        
        n_samples = len(data)
        n_batches = int(np.ceil(n_samples / self.batch_size))
        results = []
        
        # Create progress bar
        progress_bar = StreamlitProgressBar(n_batches, description)
        
        try:
            for i in range(0, n_samples, self.batch_size):
                batch_data = data[i:i + self.batch_size]
                
                # Process batch
                batch_result = process_func(batch_data)
                results.append(batch_result)
                
                # Update progress
                progress_bar.update()
                
                # Yield control to allow UI updates
                await asyncio.sleep(0.001)
            
            return np.concatenate(results, axis=0) if results else np.array([])
            
        finally:
            progress_bar.close()