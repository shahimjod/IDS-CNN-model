"""
CNN Model Implementation for Network Intrusion Detection System

This module implements a 1D CNN architecture with comprehensive anti-overfitting measures
including L2 regularization, BatchNormalization, and Dropout layers.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, Dense, Dropout, BatchNormalization, 
    MaxPooling1D, Flatten, Reshape
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
import os
import pickle
import logging

from src.evaluation_framework import EvaluationFramework
from src.performance_optimization import (
    ProgressBar, DataGenerator, TensorFlowDataGenerator, BatchProcessor, 
    get_optimal_batch_size, MemoryOptimizer, PerformanceMonitor, 
    create_memory_efficient_generator, cached
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CNNModel:
    """
    CNN-based Network Intrusion Detection Model with anti-overfitting measures.
    
    This class implements a 1D CNN architecture specifically designed for network
    intrusion detection using the NSL-KDD dataset. The model includes comprehensive
    anti-overfitting measures such as L2 regularization, BatchNormalization,
    and progressive Dropout rates.
    """
    
    def __init__(self, l2_reg: float = 0.001, random_state: int = 42):
        """
        Initialize the CNN model.
        
        Args:
            l2_reg (float): L2 regularization coefficient
            random_state (int): Random state for reproducibility
        """
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.model = None
        self.history = None
        
        # Set random seeds for reproducibility
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
    
    def build_model(self, input_shape: Tuple[int], num_classes: int, task_type: str = 'binary') -> tf.keras.Model:
        """
        Build the 1D CNN model with anti-overfitting architecture.
        
        Architecture:
        - Input Layer: Reshape for 1D convolution
        - Conv1D Layer 1: 32 filters, kernel_size=3, ReLU, L2 regularization
        - BatchNormalization + MaxPooling1D + Dropout (0.3)
        - Conv1D Layer 2: 64 filters, kernel_size=3, ReLU, L2 regularization
        - BatchNormalization + MaxPooling1D + Dropout (0.4)
        - Flatten Layer
        - Dense Layer 1: 128 units, ReLU, L2 regularization
        - BatchNormalization + Dropout (0.5)
        - Dense Layer 2: 64 units, ReLU + Dropout (0.3)
        - Output Layer: 1 unit (binary) or num_classes units (multi-class)
        
        Args:
            input_shape (Tuple[int]): Shape of input features
            num_classes (int): Number of output classes
            task_type (str): 'binary' or 'multiclass'
            
        Returns:
            tf.keras.Model: Compiled CNN model
        """
        logger.info(f"Building CNN model for {task_type} classification with {num_classes} classes")
        
        model = Sequential([
            # Reshape input for 1D convolution [samples, features, 1]
            Reshape((input_shape[0], 1), input_shape=input_shape),
            
            # First Convolutional Block
            Conv1D(
                filters=32,
                kernel_size=3,
                activation='relu',
                kernel_regularizer=l2(self.l2_reg),
                name='conv1d_1'
            ),
            BatchNormalization(name='batch_norm_1'),
            MaxPooling1D(pool_size=2, name='max_pool_1'),
            Dropout(0.3, name='dropout_1'),
            
            # Second Convolutional Block
            Conv1D(
                filters=64,
                kernel_size=3,
                activation='relu',
                kernel_regularizer=l2(self.l2_reg),
                name='conv1d_2'
            ),
            BatchNormalization(name='batch_norm_2'),
            MaxPooling1D(pool_size=2, name='max_pool_2'),
            Dropout(0.4, name='dropout_2'),
            
            # Flatten for dense layers
            Flatten(name='flatten'),
            
            # First Dense Block
            Dense(
                128,
                activation='relu',
                kernel_regularizer=l2(self.l2_reg),
                name='dense_1'
            ),
            BatchNormalization(name='batch_norm_3'),
            Dropout(0.5, name='dropout_3'),
            
            # Second Dense Block
            Dense(
                64,
                activation='relu',
                name='dense_2'
            ),
            Dropout(0.3, name='dropout_4'),
            
            # Output Layer
            Dense(
                num_classes if task_type == 'multiclass' else 1,
                activation='softmax' if task_type == 'multiclass' else 'sigmoid',
                name='output'
            )
        ])
        
        self.model = model
        logger.info("CNN model architecture built successfully")
        return model
    
    def compile_model(self, task_type: str = 'binary', learning_rate: float = 0.0001) -> None:
        """
        Compile the CNN model with appropriate loss function and metrics.
        
        Args:
            task_type (str): 'binary' or 'multiclass'
            learning_rate (float): Learning rate for Adam optimizer
        """
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        # Configure optimizer
        optimizer = Adam(learning_rate=learning_rate)
        
        # Configure loss function and metrics based on task type
        if task_type == 'binary':
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:  # multiclass
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info(f"Model compiled for {task_type} classification with Adam optimizer (lr={learning_rate})")
    
    def get_callbacks(self, model_save_path: str = 'models/best_cnn_model.h5') -> list:
        """
        Create training callbacks for anti-overfitting and performance optimization.
        
        Args:
            model_save_path (str): Path to save the best model
            
        Returns:
            list: List of Keras callbacks
        """
        # Ensure model directory exists
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        
        callbacks = [
            # Early stopping to prevent overfitting
            EarlyStopping(
                monitor='val_loss',
                patience=7,
                restore_best_weights=True,
                verbose=1,
                mode='min'
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1,
                mode='min'
            ),
            
            # Save best model
            ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
                mode='min'
            )
        ]
        
        return callbacks
    
    @MemoryOptimizer.monitor_memory_usage
    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        batch_size: int = None,
        epochs: int = 50,
        model_save_path: str = 'models/best_cnn_model.h5',
        verbose: int = 1,
        use_generator: bool = True
    ) -> tf.keras.callbacks.History:
        """
        Train the CNN model with performance optimization features.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation labels
            batch_size (int): Batch size for training (auto-optimized if None)
            epochs (int): Maximum number of epochs
            model_save_path (str): Path to save the best model
            verbose (int): Verbosity level
            use_generator (bool): Whether to use data generators for memory efficiency
            
        Returns:
            tf.keras.callbacks.History: Training history
        """
        if self.model is None:
            raise ValueError("Model must be built and compiled before training")
        
        # Optimize batch size if not provided
        if batch_size is None:
            batch_size = get_optimal_batch_size(len(X_train))
        
        logger.info(f"Starting model training with batch_size={batch_size}, epochs={epochs}")
        logger.info(f"Training data shape: {X_train.shape}, Validation data shape: {X_val.shape}")
        logger.info(f"Using data generators: {use_generator}")
        
        # Get callbacks
        callbacks = self.get_callbacks(model_save_path)
        
        if use_generator and len(X_train) > 10000:  # Use generators for large datasets
            # Create data generators for memory efficiency
            train_generator = DataGenerator(X_train, y_train, batch_size=batch_size, shuffle=True)
            val_generator = DataGenerator(X_val, y_val, batch_size=batch_size, shuffle=False)
            
            logger.info("Using data generators for memory-efficient training")
            
            # Train with generators
            self.history = self.model.fit(
                train_generator,
                validation_data=val_generator,
                epochs=epochs,
                callbacks=callbacks,
                verbose=verbose
            )
        else:
            # Standard training for smaller datasets
            logger.info("Using standard training (data fits in memory)")
            
            # Train the model
            self.history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                batch_size=batch_size,
                epochs=epochs,
                callbacks=callbacks,
                verbose=verbose,
                shuffle=True
            )
        
        logger.info("Model training completed")
        return self.history
    
    def evaluate_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        batch_size: int = None,
        task_type: str = 'binary',
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the trained model on test data using advanced evaluation framework with batch processing.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            batch_size (int): Batch size for evaluation (auto-optimized if None)
            task_type (str): 'binary' or 'multiclass'
            class_names (Optional[List[str]]): Names of classes for classification report
            
        Returns:
            Dict[str, Any]: Comprehensive evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
        # Optimize batch size if not provided
        if batch_size is None:
            batch_size = get_optimal_batch_size(len(X_test))
        
        logger.info("Evaluating model on test data using advanced evaluation framework")
        logger.info(f"Using batch size: {batch_size} for {len(X_test)} test samples")
        
        # Use batch processor for large datasets
        batch_processor = BatchProcessor(batch_size=batch_size)
        
        # Get model predictions using batch processing
        y_pred_prob = batch_processor.process_predictions(self.model, X_test, predict_proba=True)
        
        # Convert probabilities to class predictions
        if len(y_pred_prob.shape) == 1 or y_pred_prob.shape[1] == 1:  # Binary classification
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            if len(y_pred_prob.shape) > 1:
                y_pred_prob = y_pred_prob.flatten()  # For binary, use single probability
        else:  # Multi-class classification
            y_pred = np.argmax(y_pred_prob, axis=1)
        
        # Calculate Keras model metrics using batch processing
        with ProgressBar(1, "Calculating model metrics") as pbar:
            test_loss, test_accuracy = self.model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
            pbar.update()
        
        # Use advanced evaluation framework
        evaluator = EvaluationFramework()
        advanced_metrics = evaluator.calculate_advanced_metrics(
            y_test, y_pred, y_pred_prob, task_type, class_names
        )
        
        # Combine Keras metrics with advanced metrics
        metrics = {
            'test_loss': float(test_loss),
            'keras_accuracy': float(test_accuracy),
            **advanced_metrics
        }
        
        logger.info(f"Advanced evaluation completed - Accuracy: {advanced_metrics.get('accuracy', 0):.4f}, "
                   f"F1: {advanced_metrics.get('f1_weighted', 0):.4f}")
        return metrics
    
    def predict(
        self,
        X: np.ndarray,
        batch_size: int = 128,
        return_probabilities: bool = False
    ) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X (np.ndarray): Input features
            batch_size (int): Batch size for prediction
            return_probabilities (bool): Whether to return probabilities or class predictions
            
        Returns:
            np.ndarray: Predictions or probabilities
        """
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        # Get prediction probabilities
        y_pred_prob = self.model.predict(X, batch_size=batch_size, verbose=0)
        
        if return_probabilities:
            return y_pred_prob
        
        # Convert probabilities to class predictions
        if y_pred_prob.shape[1] == 1:  # Binary classification
            return (y_pred_prob > 0.5).astype(int).flatten()
        else:  # Multi-class classification
            return np.argmax(y_pred_prob, axis=1)
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the model
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
        
        # Save training history if available
        if self.history is not None:
            history_path = filepath.replace('.h5', '_history.pkl')
            with open(history_path, 'wb') as f:
                pickle.dump(self.history.history, f)
            logger.info(f"Training history saved to {history_path}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = tf.keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
        
        # Load training history if available
        history_path = filepath.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history_dict = pickle.load(f)
                # Create a mock history object
                class MockHistory:
                    def __init__(self, history_dict):
                        self.history = history_dict
                self.history = MockHistory(history_dict)
            logger.info(f"Training history loaded from {history_path}")
    
    def get_model_summary(self) -> str:
        """
        Get a string representation of the model architecture.
        
        Returns:
            str: Model summary
        """
        if self.model is None:
            return "No model built"
        
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        self.model.summary()
        sys.stdout = old_stdout
        
        return buffer.getvalue()
    
    def get_training_history(self) -> Optional[Dict[str, list]]:
        """
        Get training history if available.
        
        Returns:
            Optional[Dict[str, list]]: Training history dictionary
        """
        if self.history is None:
            return None
        return self.history.history


def create_cnn_model(
    input_shape: Tuple[int],
    num_classes: int,
    task_type: str = 'binary',
    l2_reg: float = 0.001,
    learning_rate: float = 0.0001,
    random_state: int = 42
) -> CNNModel:
    """
    Factory function to create and compile a CNN model.
    
    Args:
        input_shape (Tuple[int]): Shape of input features
        num_classes (int): Number of output classes
        task_type (str): 'binary' or 'multiclass'
        l2_reg (float): L2 regularization coefficient
        learning_rate (float): Learning rate for Adam optimizer
        random_state (int): Random state for reproducibility
        
    Returns:
        CNNModel: Compiled CNN model ready for training
    """
    cnn = CNNModel(l2_reg=l2_reg, random_state=random_state)
    cnn.build_model(input_shape, num_classes, task_type)
    cnn.compile_model(task_type, learning_rate)
    
    return cnn