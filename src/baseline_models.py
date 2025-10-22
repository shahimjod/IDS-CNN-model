"""
Baseline Models Framework for CNN-based Network Intrusion Detection System

This module implements traditional machine learning and deep learning baseline models
for comparison with the CNN model. Includes timing measurements and unified interface.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional, Union
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, SimpleRNN, Reshape
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import logging
from loguru import logger

from src.evaluation_framework import EvaluationFramework

try:
    from .constants import ModelType, TaskType, MetricNames
    from .utils import measure_time, save_pickle, load_pickle
    from .performance_optimization import (
        ProgressBar, BatchProcessor, MemoryOptimizer, get_optimal_batch_size,
        PerformanceMonitor, create_memory_efficient_generator, cached
    )
except ImportError:
    from constants import ModelType, TaskType, MetricNames
    from utils import measure_time, save_pickle, load_pickle
    from performance_optimization import (
        ProgressBar, BatchProcessor, MemoryOptimizer, get_optimal_batch_size,
        PerformanceMonitor, create_memory_efficient_generator, cached
    )


class TraditionalMLModels:
    """
    Traditional machine learning models for baseline comparison
    Implements Naive Bayes, Decision Tree, Random Forest, SVM, Logistic Regression, and KNN
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize traditional ML models
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.training_times = {}
        self.prediction_times = {}
        self.is_fitted = {}
        
        # Initialize models with optimized parameters
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        """Initialize all traditional ML models with optimized parameters"""
        self.models = {
            ModelType.NAIVE_BAYES.value: GaussianNB(),
            
            ModelType.DECISION_TREE.value: DecisionTreeClassifier(
                random_state=self.random_state,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced'
            ),
            
            ModelType.RANDOM_FOREST.value: RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                n_jobs=-1
            ),
            
            ModelType.SVM.value: SVC(
                kernel='linear',
                random_state=self.random_state,
                class_weight='balanced',
                probability=True,  # Enable probability estimates for ROC-AUC
                max_iter=1000
            ),
            
            ModelType.LOGISTIC_REGRESSION.value: LogisticRegression(
                random_state=self.random_state,
                class_weight='balanced',
                max_iter=1000,
                solver='liblinear'
            ),
            
            ModelType.KNN.value: KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                algorithm='auto',
                n_jobs=-1
            )
        }
        
        # Initialize tracking dictionaries
        for model_name in self.models.keys():
            self.is_fitted[model_name] = False
            self.training_times[model_name] = 0.0
            self.prediction_times[model_name] = 0.0
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray, 
                   class_weights: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
        """
        Train a specific traditional ML model
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            class_weights: Optional class weights for imbalanced data
            
        Returns:
            Dictionary containing training results and metadata
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        logger.info(f"Training {model_name} model...")
        
        model = self.models[model_name]
        
        # Apply class weights if provided and model supports it
        if class_weights and hasattr(model, 'class_weight') and model_name != ModelType.NAIVE_BAYES.value:
            if model_name == ModelType.KNN.value:
                # KNN doesn't support class_weight, skip
                pass
            else:
                model.set_params(class_weight=class_weights)
        
        # Measure training time
        start_time = time.time()
        
        try:
            model.fit(X_train, y_train)
            self.is_fitted[model_name] = True
            
            training_time = time.time() - start_time
            self.training_times[model_name] = training_time
            
            logger.info(f"✓ {model_name} training completed in {training_time:.4f} seconds")
            
            return {
                'model_name': model_name,
                'training_time': training_time,
                'training_samples': len(X_train),
                'features': X_train.shape[1],
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}")
            return {
                'model_name': model_name,
                'training_time': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    @MemoryOptimizer.monitor_memory_usage
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                        class_weights: Optional[Dict[int, float]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Train all traditional ML models with progress tracking
        
        Args:
            X_train: Training features
            y_train: Training labels
            class_weights: Optional class weights for imbalanced data
            
        Returns:
            Dictionary containing training results for all models
        """
        logger.info("Training all traditional ML models...")
        
        results = {}
        total_models = len(self.models)
        
        with ProgressBar(total_models, "Training traditional ML models") as pbar:
            for model_name in self.models.keys():
                logger.info(f"Training model: {model_name}")
                results[model_name] = self.train_model(model_name, X_train, y_train, class_weights)
                pbar.update()
        
        # Log summary
        successful_models = [name for name, result in results.items() if result['status'] == 'success']
        failed_models = [name for name, result in results.items() if result['status'] == 'failed']
        
        logger.info(f"Training complete: {len(successful_models)} successful, {len(failed_models)} failed")
        
        if failed_models:
            logger.warning(f"Failed models: {failed_models}")
        
        return results
    
    def predict(self, model_name: str, X_test: np.ndarray, return_probabilities: bool = False) -> np.ndarray:
        """
        Make predictions using a specific model
        
        Args:
            model_name: Name of the model to use
            X_test: Test features
            return_probabilities: Whether to return probabilities or class predictions
            
        Returns:
            Predictions or probabilities
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        if not self.is_fitted[model_name]:
            raise ValueError(f"Model {model_name} has not been trained yet")
        
        model = self.models[model_name]
        
        # Measure prediction time
        start_time = time.time()
        
        try:
            if return_probabilities:
                if hasattr(model, 'predict_proba'):
                    predictions = model.predict_proba(X_test)
                else:
                    # For models without predict_proba, return decision function or predictions
                    if hasattr(model, 'decision_function'):
                        predictions = model.decision_function(X_test)
                    else:
                        predictions = model.predict(X_test)
            else:
                predictions = model.predict(X_test)
            
            prediction_time = time.time() - start_time
            self.prediction_times[model_name] = prediction_time
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions with {model_name}: {str(e)}")
            raise
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray, 
                      task_type: str = 'binary') -> Dict[str, float]:
        """
        Evaluate a specific model on test data
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted[model_name]:
            raise ValueError(f"Model {model_name} has not been trained yet")
        
        logger.info(f"Evaluating {model_name} model...")
        
        # Get predictions and probabilities
        y_pred = self.predict(model_name, X_test, return_probabilities=False)
        
        try:
            y_pred_prob = self.predict(model_name, X_test, return_probabilities=True)
        except:
            y_pred_prob = None
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_prob, task_type)
        
        # Add timing information
        metrics[MetricNames.TRAINING_TIME] = self.training_times[model_name]
        metrics[MetricNames.PREDICTION_TIME] = self.prediction_times[model_name]
        
        logger.info(f"✓ {model_name} evaluation complete - Accuracy: {metrics[MetricNames.ACCURACY]:.4f}")
        
        return metrics
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray, 
                           task_type: str = 'binary') -> Dict[str, Dict[str, float]]:
        """
        Evaluate all trained models on test data
        
        Args:
            X_test: Test features
            y_test: Test labels
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing evaluation metrics for all models
        """
        logger.info("Evaluating all traditional ML models...")
        
        results = {}
        fitted_models = [name for name, fitted in self.is_fitted.items() if fitted]
        
        for model_name in fitted_models:
            try:
                results[model_name] = self.evaluate_model(model_name, X_test, y_test, task_type)
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}
        
        logger.info(f"Evaluation complete for {len(results)} models")
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          y_pred_prob: Optional[np.ndarray], task_type: str) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics using advanced evaluation framework"""
        
        # Use the advanced evaluation framework
        evaluator = EvaluationFramework()
        advanced_metrics = evaluator.calculate_advanced_metrics(
            y_true, y_pred, y_pred_prob, task_type
        )
        
        # Map to MetricNames constants for backward compatibility
        metrics = {}
        metrics[MetricNames.ACCURACY] = advanced_metrics.get('accuracy', 0.0)
        metrics[MetricNames.PRECISION_MACRO] = advanced_metrics.get('precision_macro', 0.0)
        metrics[MetricNames.PRECISION_WEIGHTED] = advanced_metrics.get('precision_weighted', 0.0)
        metrics[MetricNames.RECALL_MACRO] = advanced_metrics.get('recall_macro', 0.0)
        metrics[MetricNames.RECALL_WEIGHTED] = advanced_metrics.get('recall_weighted', 0.0)
        metrics[MetricNames.F1_MACRO] = advanced_metrics.get('f1_macro', 0.0)
        metrics[MetricNames.F1_WEIGHTED] = advanced_metrics.get('f1_weighted', 0.0)
        metrics[MetricNames.ROC_AUC] = advanced_metrics.get('roc_auc', 0.0)
        metrics[MetricNames.FALSE_POSITIVE_RATE] = advanced_metrics.get('false_positive_rate', 0.0)
        metrics[MetricNames.FALSE_NEGATIVE_RATE] = advanced_metrics.get('false_negative_rate', 0.0)
        
        # Add additional advanced metrics
        metrics['classification_report'] = advanced_metrics.get('classification_report', '')
        metrics['confusion_matrix'] = advanced_metrics.get('confusion_matrix', np.array([]))
        
        return metrics
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """
        Get information about a specific model
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary containing model information
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = self.models[model_name]
        
        info = {
            'model_name': model_name,
            'model_type': type(model).__name__,
            'is_fitted': self.is_fitted[model_name],
            'training_time': self.training_times[model_name],
            'prediction_time': self.prediction_times[model_name],
            'parameters': model.get_params()
        }
        
        return info
    
    def get_all_models_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about all models
        
        Returns:
            Dictionary containing information for all models
        """
        return {name: self.get_model_info(name) for name in self.models.keys()}
    
    def save_models(self, filepath: str) -> None:
        """
        Save all trained models to file
        
        Args:
            filepath: Path to save the models
        """
        models_data = {
            'models': self.models,
            'training_times': self.training_times,
            'prediction_times': self.prediction_times,
            'is_fitted': self.is_fitted,
            'random_state': self.random_state
        }
        
        save_pickle(models_data, filepath)
        logger.info(f"Saved traditional ML models to {filepath}")
    
    def load_models(self, filepath: str) -> None:
        """
        Load trained models from file
        
        Args:
            filepath: Path to load the models from
        """
        models_data = load_pickle(filepath)
        
        self.models = models_data['models']
        self.training_times = models_data['training_times']
        self.prediction_times = models_data['prediction_times']
        self.is_fitted = models_data['is_fitted']
        self.random_state = models_data['random_state']
        
        logger.info(f"Loaded traditional ML models from {filepath}")


class DeepLearningModels:
    """
    Deep learning baseline models for comparison
    Implements Deep Neural Network and Simple RNN
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize deep learning models
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.training_times = {}
        self.prediction_times = {}
        self.training_histories = {}
        self.is_fitted = {}
        
        # Set random seeds
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
    
    def create_dnn_model(self, input_shape: Tuple[int], num_classes: int, task_type: str = 'binary') -> tf.keras.Model:
        """
        Create Deep Neural Network with 3 dense layers
        
        Args:
            input_shape: Shape of input features
            num_classes: Number of output classes
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Compiled DNN model
        """
        model = Sequential([
            Dense(128, activation='relu', input_shape=input_shape, name='dense_1'),
            Dropout(0.3, name='dropout_1'),
            
            Dense(64, activation='relu', name='dense_2'),
            Dropout(0.3, name='dropout_2'),
            
            Dense(32, activation='relu', name='dense_3'),
            Dropout(0.3, name='dropout_3'),
            
            Dense(
                num_classes if task_type == 'multiclass' else 1,
                activation='softmax' if task_type == 'multiclass' else 'sigmoid',
                name='output'
            )
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        
        if task_type == 'binary':
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        return model
    
    def create_rnn_model(self, input_shape: Tuple[int], num_classes: int, task_type: str = 'binary') -> tf.keras.Model:
        """
        Create Simple RNN model for comparison
        
        Args:
            input_shape: Shape of input features
            num_classes: Number of output classes
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Compiled RNN model
        """
        model = Sequential([
            # Reshape input for RNN [samples, timesteps, features]
            Reshape((input_shape[0], 1), input_shape=input_shape),
            
            SimpleRNN(64, return_sequences=True, name='rnn_1'),
            Dropout(0.3, name='dropout_1'),
            
            SimpleRNN(32, name='rnn_2'),
            Dropout(0.3, name='dropout_2'),
            
            Dense(16, activation='relu', name='dense_1'),
            Dropout(0.3, name='dropout_3'),
            
            Dense(
                num_classes if task_type == 'multiclass' else 1,
                activation='softmax' if task_type == 'multiclass' else 'sigmoid',
                name='output'
            )
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        
        if task_type == 'binary':
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        return model
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, task_type: str = 'binary',
                   epochs: int = 50, batch_size: int = 128, verbose: int = 0) -> Dict[str, Any]:
        """
        Train a specific deep learning model
        
        Args:
            model_name: Name of the model ('dnn' or 'rnn')
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            task_type: 'binary' or 'multiclass'
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity level
            
        Returns:
            Dictionary containing training results and metadata
        """
        logger.info(f"Training {model_name} model...")
        
        # Determine number of classes
        if task_type == 'binary':
            num_classes = 1
        else:
            num_classes = len(np.unique(y_train))
        
        # Create model
        input_shape = (X_train.shape[1],)
        
        if model_name == ModelType.DNN.value:
            model = self.create_dnn_model(input_shape, num_classes, task_type)
        elif model_name == ModelType.RNN.value:
            model = self.create_rnn_model(input_shape, num_classes, task_type)
        else:
            raise ValueError(f"Unknown deep learning model: {model_name}")
        
        # Setup callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=0
            )
        ]
        
        # Measure training time
        start_time = time.time()
        
        try:
            # Train model
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=verbose,
                shuffle=True
            )
            
            training_time = time.time() - start_time
            
            # Store model and metadata
            self.models[model_name] = model
            self.training_times[model_name] = training_time
            self.training_histories[model_name] = history.history
            self.is_fitted[model_name] = True
            
            logger.info(f"✓ {model_name} training completed in {training_time:.4f} seconds")
            
            return {
                'model_name': model_name,
                'training_time': training_time,
                'training_samples': len(X_train),
                'features': X_train.shape[1],
                'epochs_trained': len(history.history['loss']),
                'final_train_loss': history.history['loss'][-1],
                'final_val_loss': history.history['val_loss'][-1],
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}")
            return {
                'model_name': model_name,
                'training_time': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    @MemoryOptimizer.monitor_memory_usage
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray, task_type: str = 'binary',
                        epochs: int = 50, batch_size: int = None) -> Dict[str, Dict[str, Any]]:
        """
        Train all deep learning models with performance optimization
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            task_type: 'binary' or 'multiclass'
            epochs: Number of training epochs
            batch_size: Batch size for training (auto-optimized if None)
            
        Returns:
            Dictionary containing training results for all models
        """
        logger.info("Training all deep learning models...")
        
        # Optimize batch size if not provided
        if batch_size is None:
            batch_size = get_optimal_batch_size(len(X_train))
        
        results = {}
        model_names = [ModelType.DNN.value, ModelType.RNN.value]
        
        with ProgressBar(len(model_names), "Training deep learning models") as pbar:
            for model_name in model_names:
                logger.info(f"Training model: {model_name}")
                results[model_name] = self.train_model(
                    model_name, X_train, y_train, X_val, y_val, 
                    task_type, epochs, batch_size
                )
                pbar.update()
        
        # Log summary
        successful_models = [name for name, result in results.items() if result['status'] == 'success']
        failed_models = [name for name, result in results.items() if result['status'] == 'failed']
        
        logger.info(f"Training complete: {len(successful_models)} successful, {len(failed_models)} failed")
        
        if failed_models:
            logger.warning(f"Failed models: {failed_models}")
        
        return results
    
    def predict(self, model_name: str, X_test: np.ndarray, return_probabilities: bool = False) -> np.ndarray:
        """
        Make predictions using a specific model
        
        Args:
            model_name: Name of the model to use
            X_test: Test features
            return_probabilities: Whether to return probabilities or class predictions
            
        Returns:
            Predictions or probabilities
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        if not self.is_fitted[model_name]:
            raise ValueError(f"Model {model_name} has not been trained yet")
        
        model = self.models[model_name]
        
        # Measure prediction time
        start_time = time.time()
        
        try:
            # Get prediction probabilities
            # Safe predict with error handling
            try:
                # Try with verbose first (for TensorFlow models)
                y_pred_prob = model.predict(X_test, verbose=0)
            except TypeError:
                # If verbose fails, try without it (for scikit-learn models)
                if hasattr(model, 'predict_proba'):
                    y_pred_prob = model.predict_proba(X_test)
                else:
                    y_pred_prob = model.predict(X_test)
            
            prediction_time = time.time() - start_time
            self.prediction_times[model_name] = prediction_time
            
            if return_probabilities:
                return y_pred_prob
            
            # Convert probabilities to class predictions
            if y_pred_prob.shape[1] == 1:  # Binary classification
                return (y_pred_prob > 0.5).astype(int).flatten()
            else:  # Multi-class classification
                return np.argmax(y_pred_prob, axis=1)
            
        except Exception as e:
            logger.error(f"Error making predictions with {model_name}: {str(e)}")
            raise
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray,
                      task_type: str = 'binary') -> Dict[str, float]:
        """
        Evaluate a specific model on test data
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted[model_name]:
            raise ValueError(f"Model {model_name} has not been trained yet")
        
        logger.info(f"Evaluating {model_name} model...")
        
        # Get predictions and probabilities
        y_pred = self.predict(model_name, X_test, return_probabilities=False)
        y_pred_prob = self.predict(model_name, X_test, return_probabilities=True)
        
        # Calculate metrics using the same method as traditional ML models
        traditional_ml = TraditionalMLModels()
        metrics = traditional_ml._calculate_metrics(y_test, y_pred, y_pred_prob, task_type)
        
        # Add timing information
        metrics[MetricNames.TRAINING_TIME] = self.training_times[model_name]
        metrics[MetricNames.PREDICTION_TIME] = self.prediction_times[model_name]
        
        logger.info(f"✓ {model_name} evaluation complete - Accuracy: {metrics[MetricNames.ACCURACY]:.4f}")
        
        return metrics
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray,
                           task_type: str = 'binary') -> Dict[str, Dict[str, float]]:
        """
        Evaluate all trained models on test data
        
        Args:
            X_test: Test features
            y_test: Test labels
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing evaluation metrics for all models
        """
        logger.info("Evaluating all deep learning models...")
        
        results = {}
        fitted_models = [name for name, fitted in self.is_fitted.items() if fitted]
        
        for model_name in fitted_models:
            try:
                results[model_name] = self.evaluate_model(model_name, X_test, y_test, task_type)
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}
        
        logger.info(f"Evaluation complete for {len(results)} models")
        
        return results
    
    def get_training_history(self, model_name: str) -> Optional[Dict[str, List[float]]]:
        """
        Get training history for a specific model
        
        Args:
            model_name: Name of the model
            
        Returns:
            Training history dictionary or None if not available
        """
        return self.training_histories.get(model_name)
    
    def save_models(self, filepath: str) -> None:
        """
        Save all trained models to file
        
        Args:
            filepath: Path to save the models
        """
        # Save models separately due to TensorFlow models
        models_data = {
            'training_times': self.training_times,
            'prediction_times': self.prediction_times,
            'training_histories': self.training_histories,
            'is_fitted': self.is_fitted,
            'random_state': self.random_state
        }
        
        save_pickle(models_data, filepath)
        
        # Save TensorFlow models separately
        for model_name, model in self.models.items():
            if self.is_fitted[model_name]:
                model_path = filepath.replace('.pkl', f'_{model_name}.h5')
                model.save(model_path)
        
        logger.info(f"Saved deep learning models to {filepath}")
    
    def load_models(self, filepath: str) -> None:
        """
        Load trained models from file
        
        Args:
            filepath: Path to load the models from
        """
        models_data = load_pickle(filepath)
        
        self.training_times = models_data['training_times']
        self.prediction_times = models_data['prediction_times']
        self.training_histories = models_data['training_histories']
        self.is_fitted = models_data['is_fitted']
        self.random_state = models_data['random_state']
        
        # Load TensorFlow models separately
        self.models = {}
        for model_name in self.is_fitted.keys():
            if self.is_fitted[model_name]:
                model_path = filepath.replace('.pkl', f'_{model_name}.h5')
                try:
                    self.models[model_name] = tf.keras.models.load_model(model_path)
                except Exception as e:
                    logger.warning(f"Could not load {model_name} model: {str(e)}")
                    self.is_fitted[model_name] = False
        
        logger.info(f"Loaded deep learning models from {filepath}")

class BaselineModelsFramework:
    """
    Unified interface for all baseline models with comprehensive timing framework
    Orchestrates traditional ML and deep learning models for comparison
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the baseline models framework
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.traditional_ml = TraditionalMLModels(random_state)
        self.deep_learning = DeepLearningModels(random_state)
        
        # Unified tracking
        self.all_results = {}
        self.timing_summary = {}
        self.model_comparison = {}
    
    def train_all_baseline_models(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray,
                                 task_type: str = 'binary',
                                 class_weights: Optional[Dict[int, float]] = None,
                                 dl_epochs: int = 50, dl_batch_size: int = 128) -> Dict[str, Any]:
        """
        Train all baseline models (traditional ML + deep learning)
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            task_type: 'binary' or 'multiclass'
            class_weights: Optional class weights for imbalanced data
            dl_epochs: Number of epochs for deep learning models
            dl_batch_size: Batch size for deep learning models
            
        Returns:
            Dictionary containing training results for all models
        """
        logger.info("Starting comprehensive baseline model training...")
        
        total_start_time = time.time()
        
        # Train traditional ML models
        logger.info("Phase 1: Training traditional ML models...")
        ml_results = self.traditional_ml.train_all_models(X_train, y_train, class_weights)
        
        # Train deep learning models
        logger.info("Phase 2: Training deep learning models...")
        dl_results = self.deep_learning.train_all_models(
            X_train, y_train, X_val, y_val, task_type, dl_epochs, dl_batch_size
        )
        
        total_training_time = time.time() - total_start_time
        
        # Combine results
        all_training_results = {**ml_results, **dl_results}
        
        # Generate timing summary
        self._generate_timing_summary(all_training_results, total_training_time)
        
        logger.info(f"✓ All baseline model training completed in {total_training_time:.2f} seconds")
        
        return {
            'traditional_ml': ml_results,
            'deep_learning': dl_results,
            'timing_summary': self.timing_summary,
            'total_training_time': total_training_time
        }
    
    def evaluate_all_baseline_models(self, X_test: np.ndarray, y_test: np.ndarray,
                                    task_type: str = 'binary') -> Dict[str, Any]:
        """
        Evaluate all trained baseline models
        
        Args:
            X_test: Test features
            y_test: Test labels
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing evaluation results for all models
        """
        logger.info("Starting comprehensive baseline model evaluation...")
        
        total_start_time = time.time()
        
        # Evaluate traditional ML models
        logger.info("Phase 1: Evaluating traditional ML models...")
        ml_results = self.traditional_ml.evaluate_all_models(X_test, y_test, task_type)
        
        # Evaluate deep learning models
        logger.info("Phase 2: Evaluating deep learning models...")
        dl_results = self.deep_learning.evaluate_all_models(X_test, y_test, task_type)
        
        total_evaluation_time = time.time() - total_start_time
        
        # Combine results
        self.all_results = {**ml_results, **dl_results}
        
        # Generate model comparison
        self._generate_model_comparison(self.all_results)
        
        logger.info(f"✓ All baseline model evaluation completed in {total_evaluation_time:.2f} seconds")
        
        return {
            'traditional_ml': ml_results,
            'deep_learning': dl_results,
            'model_comparison': self.model_comparison,
            'total_evaluation_time': total_evaluation_time
        }
    
    def get_model_rankings(self, metric: str = MetricNames.ACCURACY) -> List[Tuple[str, float]]:
        """
        Get model rankings based on a specific metric
        
        Args:
            metric: Metric to rank by (default: accuracy)
            
        Returns:
            List of (model_name, metric_value) tuples sorted by performance
        """
        if not self.all_results:
            logger.warning("No evaluation results available. Run evaluate_all_baseline_models first.")
            return []
        
        rankings = []
        
        for model_name, results in self.all_results.items():
            if isinstance(results, dict) and metric in results:
                rankings.append((model_name, results[metric]))
        
        # Sort by metric value (descending for most metrics)
        reverse_sort = metric not in [MetricNames.FALSE_POSITIVE_RATE, MetricNames.FALSE_NEGATIVE_RATE, 
                                     MetricNames.TRAINING_TIME, MetricNames.PREDICTION_TIME]
        
        rankings.sort(key=lambda x: x[1], reverse=reverse_sort)
        
        return rankings
    
    def get_timing_analysis(self) -> Dict[str, Any]:
        """
        Get comprehensive timing analysis for all models
        
        Returns:
            Dictionary containing timing analysis
        """
        if not self.all_results:
            logger.warning("No evaluation results available. Run evaluate_all_baseline_models first.")
            return {}
        
        training_times = []
        prediction_times = []
        model_names = []
        
        for model_name, results in self.all_results.items():
            if isinstance(results, dict):
                if MetricNames.TRAINING_TIME in results:
                    training_times.append(results[MetricNames.TRAINING_TIME])
                    model_names.append(model_name)
                
                if MetricNames.PREDICTION_TIME in results:
                    prediction_times.append(results[MetricNames.PREDICTION_TIME])
        
        if not training_times:
            return {}
        
        timing_analysis = {
            'fastest_training': {
                'model': model_names[np.argmin(training_times)],
                'time': min(training_times)
            },
            'slowest_training': {
                'model': model_names[np.argmax(training_times)],
                'time': max(training_times)
            },
            'average_training_time': np.mean(training_times),
            'total_training_time': sum(training_times),
            'training_time_std': np.std(training_times)
        }
        
        if prediction_times:
            timing_analysis.update({
                'fastest_prediction': {
                    'model': model_names[np.argmin(prediction_times)],
                    'time': min(prediction_times)
                },
                'slowest_prediction': {
                    'model': model_names[np.argmax(prediction_times)],
                    'time': max(prediction_times)
                },
                'average_prediction_time': np.mean(prediction_times),
                'prediction_time_std': np.std(prediction_times)
            })
        
        return timing_analysis
    
    def get_performance_vs_speed_analysis(self) -> Dict[str, Any]:
        """
        Analyze performance vs speed trade-offs for all models
        
        Returns:
            Dictionary containing performance vs speed analysis
        """
        if not self.all_results:
            logger.warning("No evaluation results available. Run evaluate_all_baseline_models first.")
            return {}
        
        analysis_data = []
        
        for model_name, results in self.all_results.items():
            if isinstance(results, dict) and all(metric in results for metric in 
                [MetricNames.ACCURACY, MetricNames.TRAINING_TIME, MetricNames.PREDICTION_TIME]):
                
                analysis_data.append({
                    'model': model_name,
                    'accuracy': results[MetricNames.ACCURACY],
                    'training_time': results[MetricNames.TRAINING_TIME],
                    'prediction_time': results[MetricNames.PREDICTION_TIME],
                    'f1_score': results.get(MetricNames.F1_WEIGHTED, 0.0)
                })
        
        if not analysis_data:
            return {}
        
        # Calculate efficiency scores (accuracy per second)
        for data in analysis_data:
            data['training_efficiency'] = data['accuracy'] / max(data['training_time'], 0.001)
            data['prediction_efficiency'] = data['accuracy'] / max(data['prediction_time'], 0.001)
        
        # Find best trade-offs
        best_training_efficiency = max(analysis_data, key=lambda x: x['training_efficiency'])
        best_prediction_efficiency = max(analysis_data, key=lambda x: x['prediction_efficiency'])
        best_overall_accuracy = max(analysis_data, key=lambda x: x['accuracy'])
        fastest_training = min(analysis_data, key=lambda x: x['training_time'])
        fastest_prediction = min(analysis_data, key=lambda x: x['prediction_time'])
        
        return {
            'analysis_data': analysis_data,
            'best_training_efficiency': best_training_efficiency,
            'best_prediction_efficiency': best_prediction_efficiency,
            'best_accuracy': best_overall_accuracy,
            'fastest_training': fastest_training,
            'fastest_prediction': fastest_prediction
        }
    
    def generate_comparison_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive comparison report for all baseline models
        
        Returns:
            Dictionary containing comprehensive comparison report
        """
        if not self.all_results:
            logger.warning("No evaluation results available. Run evaluate_all_baseline_models first.")
            return {}
        
        report = {
            'summary': {
                'total_models': len(self.all_results),
                'successful_models': len([r for r in self.all_results.values() if isinstance(r, dict) and 'error' not in r]),
                'failed_models': len([r for r in self.all_results.values() if isinstance(r, dict) and 'error' in r])
            },
            'rankings': {
                'by_accuracy': self.get_model_rankings(MetricNames.ACCURACY),
                'by_f1_score': self.get_model_rankings(MetricNames.F1_WEIGHTED),
                'by_training_speed': self.get_model_rankings(MetricNames.TRAINING_TIME),
                'by_prediction_speed': self.get_model_rankings(MetricNames.PREDICTION_TIME)
            },
            'timing_analysis': self.get_timing_analysis(),
            'performance_vs_speed': self.get_performance_vs_speed_analysis(),
            'detailed_results': self.all_results
        }
        
        return report
    
    def _generate_timing_summary(self, training_results: Dict[str, Dict[str, Any]], 
                                total_time: float) -> None:
        """Generate timing summary for training phase"""
        successful_models = [name for name, result in training_results.items() 
                           if result.get('status') == 'success']
        
        training_times = [training_results[name]['training_time'] 
                         for name in successful_models]
        
        self.timing_summary = {
            'total_training_time': total_time,
            'successful_models': len(successful_models),
            'average_training_time': np.mean(training_times) if training_times else 0.0,
            'fastest_model': {
                'name': successful_models[np.argmin(training_times)] if training_times else None,
                'time': min(training_times) if training_times else 0.0
            },
            'slowest_model': {
                'name': successful_models[np.argmax(training_times)] if training_times else None,
                'time': max(training_times) if training_times else 0.0
            }
        }
    
    def _generate_model_comparison(self, evaluation_results: Dict[str, Dict[str, Any]]) -> None:
        """Generate model comparison summary"""
        valid_results = {name: results for name, results in evaluation_results.items() 
                        if isinstance(results, dict) and 'error' not in results}
        
        if not valid_results:
            self.model_comparison = {}
            return
        
        # Calculate statistics for each metric
        metrics = [MetricNames.ACCURACY, MetricNames.F1_WEIGHTED, MetricNames.PRECISION_WEIGHTED,
                  MetricNames.RECALL_WEIGHTED, MetricNames.ROC_AUC]
        
        comparison = {}
        
        for metric in metrics:
            values = [results[metric] for results in valid_results.values() if metric in results]
            
            if values:
                best_idx = np.argmax(values)
                worst_idx = np.argmin(values)
                model_names = list(valid_results.keys())
                
                comparison[metric] = {
                    'best_model': model_names[best_idx],
                    'best_value': values[best_idx],
                    'worst_model': model_names[worst_idx],
                    'worst_value': values[worst_idx],
                    'average': np.mean(values),
                    'std': np.std(values),
                    'range': max(values) - min(values)
                }
        
        self.model_comparison = comparison
    
    def save_all_models(self, base_path: str) -> None:
        """
        Save all trained baseline models
        
        Args:
            base_path: Base directory path to save models
        """
        import os
        os.makedirs(base_path, exist_ok=True)
        
        # Save traditional ML models
        ml_path = os.path.join(base_path, "traditional_ml_models.pkl")
        self.traditional_ml.save_models(ml_path)
        
        # Save deep learning models
        dl_path = os.path.join(base_path, "deep_learning_models.pkl")
        self.deep_learning.save_models(dl_path)
        
        # Save framework metadata
        framework_data = {
            'all_results': self.all_results,
            'timing_summary': self.timing_summary,
            'model_comparison': self.model_comparison,
            'random_state': self.random_state
        }
        
        framework_path = os.path.join(base_path, "baseline_framework.pkl")
        save_pickle(framework_data, framework_path)
        
        logger.info(f"Saved all baseline models to {base_path}")
    
    def load_all_models(self, base_path: str) -> None:
        """
        Load all trained baseline models
        
        Args:
            base_path: Base directory path to load models from
        """
        import os
        
        # Load traditional ML models
        ml_path = os.path.join(base_path, "traditional_ml_models.pkl")
        if os.path.exists(ml_path):
            self.traditional_ml.load_models(ml_path)
        
        # Load deep learning models
        dl_path = os.path.join(base_path, "deep_learning_models.pkl")
        if os.path.exists(dl_path):
            self.deep_learning.load_models(dl_path)
        
        # Load framework metadata
        framework_path = os.path.join(base_path, "baseline_framework.pkl")
        if os.path.exists(framework_path):
            framework_data = load_pickle(framework_path)
            self.all_results = framework_data['all_results']
            self.timing_summary = framework_data['timing_summary']
            self.model_comparison = framework_data['model_comparison']
            self.random_state = framework_data['random_state']
        
        logger.info(f"Loaded all baseline models from {base_path}")


# Factory functions for easy model creation
def create_traditional_ml_models(random_state: int = 42) -> TraditionalMLModels:
    """
    Factory function to create traditional ML models
    
    Args:
        random_state: Random state for reproducibility
        
    Returns:
        TraditionalMLModels instance
    """
    return TraditionalMLModels(random_state)


def create_deep_learning_models(random_state: int = 42) -> DeepLearningModels:
    """
    Factory function to create deep learning models
    
    Args:
        random_state: Random state for reproducibility
        
    Returns:
        DeepLearningModels instance
    """
    return DeepLearningModels(random_state)


def create_baseline_framework(random_state: int = 42) -> BaselineModelsFramework:
    """
    Factory function to create complete baseline models framework
    
    Args:
        random_state: Random state for reproducibility
        
    Returns:
        BaselineModelsFramework instance
    """
    return BaselineModelsFramework(random_state)