"""
Performance Optimization Demo Script

This script demonstrates the usage of all performance optimization features
including progress bars, caching, memory optimization, and batch processing.
"""

import numpy as np
import pandas as pd
import time
from typing import Tuple

from performance_optimization import (
    ProgressBar, DataCache, MemoryOptimizer, DataGenerator, 
    TensorFlowDataGenerator, BatchProcessor, PerformanceMonitor,
    get_cache, cached, get_optimal_batch_size, 
    create_memory_efficient_generator, get_system_performance_info
)


def demo_progress_bar():
    """Demonstrate enhanced progress bar functionality"""
    print("\n=== Progress Bar Demo ===")
    
    # Basic progress bar
    with ProgressBar(100, "Basic Processing", show_memory=True) as pbar:
        for i in range(100):
            time.sleep(0.01)  # Simulate work
            pbar.update()
    
    # Manual progress bar
    pbar = ProgressBar(50, "Manual Processing")
    for i in range(50):
        time.sleep(0.02)
        pbar.update()
    pbar.close()


def demo_caching():
    """Demonstrate intelligent caching system"""
    print("\n=== Caching Demo ===")
    
    cache = get_cache("demo_cache", max_size_mb=100)
    
    # Cache some data
    test_data = np.random.rand(1000, 50)
    cache.put("test_array", test_data, {"description": "Random test data"})
    
    # Retrieve cached data
    retrieved_data = cache.get("test_array")
    print(f"Cache hit: {retrieved_data is not None}")
    print(f"Data shape matches: {retrieved_data.shape == test_data.shape}")
    
    # Cache statistics
    stats = cache.get_stats()
    print(f"Cache stats: {stats}")
    
    # Cached computation demo
    @cached(cache_key="expensive_computation", expire_hours=1)
    def expensive_computation(n: int) -> np.ndarray:
        print(f"Computing expensive operation with n={n}")
        time.sleep(0.5)  # Simulate expensive computation
        return np.random.rand(n, n)
    
    # First call - will compute
    result1 = expensive_computation(100)
    
    # Second call - will use cache
    result2 = expensive_computation(100)
    
    print(f"Results identical: {np.array_equal(result1, result2)}")


def demo_memory_optimization():
    """Demonstrate memory optimization features"""
    print("\n=== Memory Optimization Demo ===")
    
    # Create a large DataFrame
    data = {
        'int_col': np.random.randint(0, 100, 10000),
        'float_col': np.random.rand(10000),
        'category_col': np.random.choice(['A', 'B', 'C'], 10000),
        'large_int': np.random.randint(0, 1000000, 10000)
    }
    df = pd.DataFrame(data)
    
    print(f"Original DataFrame memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Optimize memory
    df_optimized = MemoryOptimizer.optimize_dataframe_memory(df, verbose=True)
    
    # Monitor memory usage of a function
    @MemoryOptimizer.monitor_memory_usage
    def memory_intensive_operation(size: int) -> np.ndarray:
        return np.random.rand(size, size)
    
    result = memory_intensive_operation(1000)
    
    # Get current memory usage
    memory_info = MemoryOptimizer.get_memory_usage()
    print(f"Current memory usage: {memory_info}")


def demo_data_generators():
    """Demonstrate memory-efficient data generators"""
    print("\n=== Data Generator Demo ===")
    
    # Create sample data
    X = np.random.rand(1000, 50)
    y = np.random.randint(0, 2, 1000)
    
    # Basic data generator
    generator = DataGenerator(X, y, batch_size=128, shuffle=True)
    print(f"Generator length: {len(generator)}")
    
    # Iterate through batches
    batch_count = 0
    for batch_X, batch_y in generator:
        batch_count += 1
        if batch_count <= 3:  # Show first 3 batches
            print(f"Batch {batch_count}: X shape {batch_X.shape}, y shape {batch_y.shape}")
    
    # Memory-efficient generator with optimal batch size
    optimal_generator = create_memory_efficient_generator(X, y, shuffle=True)
    print(f"Optimal batch size generator: {optimal_generator.batch_size}")
    
    # TensorFlow-compatible generator
    tf_generator = TensorFlowDataGenerator(X, y, batch_size=64)
    print(f"TensorFlow generator length: {len(tf_generator)}")


def demo_batch_processing():
    """Demonstrate enhanced batch processing"""
    print("\n=== Batch Processing Demo ===")
    
    # Create sample data and mock model
    X = np.random.rand(500, 20)
    
    class MockModel:
        def predict(self, X):
            time.sleep(0.01)  # Simulate prediction time
            return np.random.rand(len(X), 1)
        
        def predict_proba(self, X):
            time.sleep(0.01)
            return np.random.rand(len(X), 2)
    
    model = MockModel()
    processor = BatchProcessor(batch_size=64, show_progress=True)
    
    # Process predictions with progress tracking
    predictions = processor.process_predictions(
        model, X, predict_proba=False, 
        description="Making predictions"
    )
    print(f"Predictions shape: {predictions.shape}")
    
    # Process probability predictions
    probabilities = processor.process_predictions(
        model, X, predict_proba=True,
        description="Computing probabilities"
    )
    print(f"Probabilities shape: {probabilities.shape}")


def demo_performance_monitoring():
    """Demonstrate performance monitoring"""
    print("\n=== Performance Monitoring Demo ===")
    
    monitor = PerformanceMonitor("Data Processing Pipeline")
    monitor.start()
    
    # Simulate data loading
    time.sleep(0.2)
    monitor.checkpoint("Data loaded")
    
    # Simulate preprocessing
    time.sleep(0.3)
    monitor.checkpoint("Data preprocessed")
    
    # Simulate model training
    time.sleep(0.5)
    monitor.checkpoint("Model trained")
    
    # Finish monitoring
    summary = monitor.finish()
    print(f"Performance summary: {summary}")


def demo_system_info():
    """Demonstrate system performance information"""
    print("\n=== System Performance Info ===")
    
    perf_info = get_system_performance_info()
    
    print(f"CPU Usage: {perf_info.get('cpu', {}).get('percent', 0):.1f}%")
    print(f"Memory Usage: {perf_info.get('memory', {}).get('percent', 0):.1f}%")
    print(f"Available Memory: {perf_info.get('memory', {}).get('available_gb', 0):.1f} GB")
    print(f"Process Memory: {perf_info.get('process', {}).get('memory_mb', 0):.1f} MB")


def main():
    """Run all performance optimization demos"""
    print("Performance Optimization Features Demo")
    print("=" * 50)
    
    try:
        demo_progress_bar()
        demo_caching()
        demo_memory_optimization()
        demo_data_generators()
        demo_batch_processing()
        demo_performance_monitoring()
        demo_system_info()
        
        print("\n" + "=" * 50)
        print("All demos completed successfully!")
        
    except Exception as e:
        print(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()