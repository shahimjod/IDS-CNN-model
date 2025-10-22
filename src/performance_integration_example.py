"""
Performance Optimization Integration Example

This script shows how to integrate all performance optimization features
into the CNN-based intrusion detection system workflow.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
import time

from performance_optimization import (
    ProgressBar, DataCache, MemoryOptimizer, DataGenerator, 
    TensorFlowDataGenerator, BatchProcessor, PerformanceMonitor,
    get_cache, cached, get_optimal_batch_size, 
    create_memory_efficient_generator, StreamlitProgressBar
)


class OptimizedDataPreprocessor:
    """Data preprocessor with integrated performance optimizations"""
    
    def __init__(self, cache_dir: str = "preprocessing_cache"):
        self.cache = get_cache(cache_dir, max_size_mb=500)
        self.batch_processor = BatchProcessor(show_progress=True)
        
    @cached(cache_key="raw_data_load", expire_hours=24)
    @MemoryOptimizer.monitor_memory_usage
    def load_data(self, train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load data with caching and memory monitoring"""
        print("Loading NSL-KDD dataset...")
        
        # Simulate data loading (replace with actual loading logic)
        train_data = pd.DataFrame(np.random.rand(10000, 42))
        test_data = pd.DataFrame(np.random.rand(5000, 42))
        
        return train_data, test_data
    
    def preprocess_data(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Dict[str, Any]:
        """Preprocess data with performance monitoring"""
        monitor = PerformanceMonitor("Data Preprocessing Pipeline")
        monitor.start()
        
        # Memory optimization
        train_data = MemoryOptimizer.optimize_dataframe_memory(train_data)
        test_data = MemoryOptimizer.optimize_dataframe_memory(test_data)
        monitor.checkpoint("Memory optimization completed")
        
        # Feature engineering with progress tracking
        with ProgressBar(len(train_data.columns), "Feature Engineering") as pbar:
            processed_features = []
            for col in train_data.columns:
                # Simulate feature processing
                processed_col = train_data[col] * 2  # Example transformation
                processed_features.append(processed_col)
                pbar.update()
        
        monitor.checkpoint("Feature engineering completed")
        
        # Data splitting
        X_train = train_data.values
        y_train = np.random.randint(0, 2, len(train_data))
        X_test = test_data.values
        y_test = np.random.randint(0, 2, len(test_data))
        
        monitor.checkpoint("Data splitting completed")
        
        # Cache preprocessed data
        preprocessed_data = {
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test
        }
        
        self.cache.put("preprocessed_data", preprocessed_data)
        
        summary = monitor.finish()
        return preprocessed_data, summary


class OptimizedCNNTrainer:
    """CNN trainer with performance optimizations"""
    
    def __init__(self):
        self.batch_processor = BatchProcessor(show_progress=True)
        
    def create_data_generator(self, X: np.ndarray, y: np.ndarray) -> TensorFlowDataGenerator:
        """Create optimized data generator"""
        optimal_batch_size = get_optimal_batch_size(
            len(X), 
            memory_limit_mb=1000,
            feature_size=X.shape[1] if len(X.shape) > 1 else 1
        )
        
        return TensorFlowDataGenerator(
            X, y, 
            batch_size=optimal_batch_size,
            shuffle=True
        )
    
    def train_model_with_monitoring(self, X_train: np.ndarray, y_train: np.ndarray,
                                  X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Train model with comprehensive performance monitoring"""
        monitor = PerformanceMonitor("CNN Model Training")
        monitor.start()
        
        # Create optimized data generators
        train_generator = self.create_data_generator(X_train, y_train)
        val_generator = self.create_data_generator(X_val, y_val)
        
        monitor.checkpoint("Data generators created")
        
        # Simulate model creation and compilation
        print("Creating and compiling CNN model...")
        time.sleep(0.5)  # Simulate model setup
        monitor.checkpoint("Model created and compiled")
        
        # Simulate training with progress tracking
        epochs = 10
        with ProgressBar(epochs, "Training CNN Model") as pbar:
            for epoch in range(epochs):
                # Simulate epoch training
                time.sleep(0.1)
                pbar.update()
        
        monitor.checkpoint("Model training completed")
        
        # Simulate model evaluation
        print("Evaluating model...")
        time.sleep(0.2)
        monitor.checkpoint("Model evaluation completed")
        
        summary = monitor.finish()
        
        return {
            'training_summary': summary,
            'model_metrics': {
                'accuracy': 0.95,
                'loss': 0.05,
                'val_accuracy': 0.93,
                'val_loss': 0.07
            }
        }


class OptimizedPredictionService:
    """Prediction service with batch processing optimization"""
    
    def __init__(self):
        self.batch_processor = BatchProcessor(show_progress=True)
        self.cache = get_cache("prediction_cache", max_size_mb=200)
    
    def predict_batch(self, model: Any, X: np.ndarray, use_cache: bool = True) -> np.ndarray:
        """Make predictions with caching and batch processing"""
        
        # Check cache first
        if use_cache:
            cache_key = f"predictions_{hash(X.tobytes())}"
            cached_predictions = self.cache.get(cache_key)
            if cached_predictions is not None:
                print("Using cached predictions")
                return cached_predictions
        
        # Mock model for demonstration
        class MockModel:
            def predict(self, X):
                time.sleep(0.01)  # Simulate prediction time
                return np.random.rand(len(X), 1)
        
        if model is None:
            model = MockModel()
        
        # Process predictions in batches
        predictions = self.batch_processor.process_predictions(
            model, X, 
            description="Making batch predictions"
        )
        
        # Cache results
        if use_cache:
            self.cache.put(cache_key, predictions)
        
        return predictions


def demonstrate_streamlit_integration():
    """Demonstrate Streamlit-compatible progress bars"""
    print("\n=== Streamlit Integration Demo ===")
    
    # This would work in a Streamlit app
    with StreamlitProgressBar(50, "Streamlit Processing") as pbar:
        for i in range(50):
            time.sleep(0.02)
            pbar.update()


def run_complete_pipeline():
    """Run complete optimized pipeline demonstration"""
    print("CNN Intrusion Detection - Optimized Pipeline Demo")
    print("=" * 60)
    
    # Initialize components
    preprocessor = OptimizedDataPreprocessor()
    trainer = OptimizedCNNTrainer()
    predictor = OptimizedPredictionService()
    
    # Step 1: Data Loading and Preprocessing
    print("\n1. Data Loading and Preprocessing")
    train_data, test_data = preprocessor.load_data("train.txt", "test.txt")
    preprocessed_data, prep_summary = preprocessor.preprocess_data(train_data, test_data)
    
    # Step 2: Model Training
    print("\n2. Model Training")
    X_train = preprocessed_data['X_train']
    y_train = preprocessed_data['y_train']
    
    # Create validation split
    split_idx = int(0.8 * len(X_train))
    X_val = X_train[split_idx:]
    y_val = y_train[split_idx:]
    X_train = X_train[:split_idx]
    y_train = y_train[:split_idx]
    
    training_results = trainer.train_model_with_monitoring(X_train, y_train, X_val, y_val)
    
    # Step 3: Batch Predictions
    print("\n3. Batch Predictions")
    X_test = preprocessed_data['X_test']
    predictions = predictor.predict_batch(None, X_test)
    
    print(f"Predictions shape: {predictions.shape}")
    
    # Step 4: Performance Summary
    print("\n4. Performance Summary")
    print(f"Preprocessing time: {prep_summary['total_time']:.2f}s")
    print(f"Training time: {training_results['training_summary']['total_time']:.2f}s")
    print(f"Model accuracy: {training_results['model_metrics']['accuracy']:.3f}")
    
    # Step 5: Cache Statistics
    print("\n5. Cache Statistics")
    cache_stats = preprocessor.cache.get_stats()
    print(f"Cache usage: {cache_stats['usage_percent']:.1f}% ({cache_stats['total_size_mb']:.1f}MB)")
    
    # Step 6: Memory Usage
    print("\n6. Memory Usage")
    memory_info = MemoryOptimizer.get_memory_usage()
    print(f"Current memory: {memory_info['rss_mb']:.1f}MB ({memory_info['percent']:.1f}%)")
    
    # Demonstrate Streamlit integration
    demonstrate_streamlit_integration()
    
    print("\n" + "=" * 60)
    print("Complete pipeline demonstration finished!")


if __name__ == "__main__":
    run_complete_pipeline()