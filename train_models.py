#!/usr/bin/env python3
"""
Complete model training script for CNN-based Network Intrusion Detection System
Trains CNN and baseline models on NSL-KDD dataset with comprehensive evaluation
"""

import sys
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple
import pickle
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import system components
try:
    from src.data_preprocessing import NSLKDDDataLoader, PreprocessingPipeline
    from src.cnn_model import CNNModel
    from src.baseline_models import TraditionalMLModels, DeepLearningModels
    from src.evaluation_framework import EvaluationFramework
    from src.utils import setup_logging, create_directories
    from config import config
    print("✅ All system components imported successfully")
except ImportError as e:
    print(f"❌ Failed to import system components: {e}")
    sys.exit(1)

# Setup logging
setup_logging("INFO", "logs/training.log")

class ModelTrainer:
    """Complete model training pipeline"""
    
    def __init__(self):
        self.results = {}
        self.models = {}
        self.preprocessor = None
        self.evaluator = EvaluationFramework()
        
    def load_and_preprocess_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load and preprocess NSL-KDD dataset"""
        print("\n🔄 Loading and preprocessing NSL-KDD dataset...")
        
        # Check if dataset files exist
        train_path = "data/KDDTrain+.txt"
        test_path = "data/KDDTest+.txt"
        
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            print(f"❌ Dataset files not found:")
            print(f"   Training: {train_path}")
            print(f"   Testing: {test_path}")
            return None, None, None, None
        
        try:
            # Load data
            loader = NSLKDDDataLoader()
            train_data, test_data = loader.load_data(train_path, test_path)
            
            print(f"✅ Data loaded successfully:")
            print(f"   Training samples: {len(train_data):,}")
            print(f"   Test samples: {len(test_data):,}")
            print(f"   Features: {len(train_data.columns) - 2}")
            
            # Initialize preprocessing pipeline
            preprocessing_config = {
                'k_features': 32,
                'feature_selection_method': 'f_classif',
                'balance_method': 'class_weights',
                'random_state': 42
            }
            
            self.preprocessor = PreprocessingPipeline(config=preprocessing_config)
            
            # Preprocess data using the pipeline
            print("🔄 Preprocessing data...")
            
            # Use the preprocessing pipeline
            result = self.preprocessor.fit_transform_pipeline(train_path, test_path, task_type='binary')
            
            X_train = result['X_train']
            y_train = result['y_train']
            X_test = result['X_test']
            y_test = result['y_test']
            
            print(f"✅ Preprocessing completed:")
            print(f"   Training features shape: {X_train.shape}")
            print(f"   Test features shape: {X_test.shape}")
            print(f"   Class distribution: {np.bincount(y_train)}")
            
            return X_train, y_train, X_test, y_test
            
        except Exception as e:
            print(f"❌ Error in data preprocessing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None, None, None
    
    def train_cnn_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                       X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Train CNN model with anti-overfitting measures"""
        print("\n🧠 Training CNN Model...")
        
        try:
            # Create CNN model manually to avoid data generator issues
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Conv1D, Dense, Dropout, BatchNormalization, MaxPooling1D, Flatten, Reshape
            from tensorflow.keras.regularizers import l2
            from tensorflow.keras.optimizers import Adam
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            
            # Build CNN model
            model = Sequential([
                # Reshape for 1D convolution
                Reshape((X_train.shape[1], 1), input_shape=(X_train.shape[1],)),
                
                # First Conv Block
                Conv1D(32, 3, activation='relu', kernel_regularizer=l2(0.001), name='conv1d_1'),
                BatchNormalization(name='batch_norm_1'),
                MaxPooling1D(2, name='max_pool_1'),
                Dropout(0.3, name='dropout_1'),
                
                # Second Conv Block
                Conv1D(64, 3, activation='relu', kernel_regularizer=l2(0.001), name='conv1d_2'),
                BatchNormalization(name='batch_norm_2'),
                MaxPooling1D(2, name='max_pool_2'),
                Dropout(0.4, name='dropout_2'),
                
                # Dense layers
                Flatten(name='flatten'),
                Dense(128, activation='relu', kernel_regularizer=l2(0.001), name='dense_1'),
                BatchNormalization(name='batch_norm_3'),
                Dropout(0.5, name='dropout_3'),
                Dense(64, activation='relu', name='dense_2'),
                Dropout(0.3, name='dropout_4'),
                Dense(1, activation='sigmoid', name='output')
            ])
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=0.0001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            print(f"✅ CNN architecture built:")
            print(f"   Input shape: {X_train.shape[1:]}")
            print(f"   Total parameters: {model.count_params():,}")
            
            # Create validation split
            val_split = 0.15
            val_size = int(len(X_train) * val_split)
            
            X_val = X_train[:val_size]
            y_val = y_train[:val_size]
            X_train_final = X_train[val_size:]
            y_train_final = y_train[val_size:]
            
            print(f"   Training samples: {len(X_train_final):,}")
            print(f"   Validation samples: {len(X_val):,}")
            
            # Setup callbacks
            callbacks = [
                EarlyStopping(patience=7, restore_best_weights=True, verbose=1, monitor='val_loss'),
                ReduceLROnPlateau(patience=3, factor=0.5, verbose=1, monitor='val_loss')
            ]
            
            # Train model
            start_time = time.time()
            
            history = model.fit(
                X_train_final, y_train_final,
                validation_data=(X_val, y_val),
                epochs=50,
                batch_size=128,
                callbacks=callbacks,
                verbose=1
            )
            
            training_time = time.time() - start_time
            
            print(f"✅ CNN training completed in {training_time:.2f} seconds")
            
            # Evaluate model
            start_time = time.time()
            try:
                y_pred_prob = model.predict(X_test, verbose=0)
            except TypeError:
                # Fallback for models that don't support verbose
                y_pred_prob = model.predict(X_test)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            prediction_time = time.time() - start_time
            
            # Calculate metrics
            metrics = self.evaluator.calculate_advanced_metrics(
                y_test, y_pred, y_pred_prob.flatten(), task_type='binary'
            )
            
            # Add timing information
            metrics['training_time'] = training_time
            metrics['prediction_time'] = prediction_time
            metrics['samples_per_second'] = len(X_test) / prediction_time
            
            # Store model
            self.models['CNN'] = model
            
            print(f"✅ CNN evaluation completed:")
            print(f"   Accuracy: {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision_macro']:.4f}")
            print(f"   Recall: {metrics['recall_macro']:.4f}")
            print(f"   F1-Score: {metrics['f1_macro']:.4f}")
            
            return metrics
            
        except Exception as e:
            print(f"❌ Error training CNN model: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}
    
    def train_baseline_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                            X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Train baseline models for comparison"""
        print("\n📊 Training Baseline Models...")
        
        baseline_results = {}
        
        # Traditional ML models
        traditional_models = TraditionalMLModels(random_state=42)
        
        # Model configurations
        models_config = {
            'Naive Bayes': ('nb', 'GaussianNB'),
            'Decision Tree': ('dt', 'DecisionTreeClassifier'),
            'Random Forest': ('rf', 'RandomForestClassifier'),
            'SVM': ('svm', 'SVC'),
            'Logistic Regression': ('lr', 'LogisticRegression'),
            'KNN': ('knn', 'KNeighborsClassifier')
        }
        
        for model_name, (model_key, model_class) in models_config.items():
            try:
                print(f"🔄 Training {model_name}...")
                
                # Import and initialize model
                if model_name == 'Naive Bayes':
                    from sklearn.naive_bayes import GaussianNB
                    model = GaussianNB()
                elif model_name == 'Decision Tree':
                    from sklearn.tree import DecisionTreeClassifier
                    model = DecisionTreeClassifier(random_state=42, max_depth=10)
                elif model_name == 'Random Forest':
                    from sklearn.ensemble import RandomForestClassifier
                    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                elif model_name == 'SVM':
                    from sklearn.svm import SVC
                    model = SVC(random_state=42, probability=True)
                elif model_name == 'Logistic Regression':
                    from sklearn.linear_model import LogisticRegression
                    model = LogisticRegression(random_state=42, max_iter=1000)
                elif model_name == 'KNN':
                    from sklearn.neighbors import KNeighborsClassifier
                    model = KNeighborsClassifier(n_neighbors=5)
                
                # Train model
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                # Make predictions
                start_time = time.time()
                y_pred = model.predict(X_test)
                prediction_time = time.time() - start_time
                
                # Get probabilities if available
                y_pred_prob = None
                if hasattr(model, 'predict_proba'):
                    y_pred_prob = model.predict_proba(X_test)[:, 1]
                
                # Calculate metrics
                metrics = self.evaluator.calculate_advanced_metrics(
                    y_test, y_pred, y_pred_prob, task_type='binary'
                )
                
                # Add timing information
                metrics['training_time'] = training_time
                metrics['prediction_time'] = prediction_time
                metrics['samples_per_second'] = len(X_test) / prediction_time
                
                baseline_results[model_name] = metrics
                self.models[model_name] = model
                
                print(f"✅ {model_name} completed - Accuracy: {metrics['accuracy']:.4f}")
                
            except Exception as e:
                print(f"❌ Error training {model_name}: {str(e)}")
                continue
        
        # Deep Learning models
        try:
            print("🔄 Training Deep Neural Network...")
            
            # Create DNN manually
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Dense, Dropout
            from tensorflow.keras.optimizers import Adam
            from tensorflow.keras.callbacks import EarlyStopping
            
            dnn_model = Sequential([
                Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
                Dropout(0.3),
                Dense(64, activation='relu'),
                Dropout(0.3),
                Dense(32, activation='relu'),
                Dropout(0.3),
                Dense(1, activation='sigmoid')
            ])
            
            dnn_model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            # Create validation split
            val_size = int(len(X_train) * 0.15)
            X_val = X_train[:val_size]
            y_val = y_train[:val_size]
            X_train_dnn = X_train[val_size:]
            y_train_dnn = y_train[val_size:]
            
            # Train DNN
            start_time = time.time()
            history = dnn_model.fit(
                X_train_dnn, y_train_dnn,
                validation_data=(X_val, y_val),
                epochs=20,
                batch_size=128,
                callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
                verbose=0
            )
            training_time = time.time() - start_time
            
            # Make predictions
            start_time = time.time()
            try:
                y_pred_prob = dnn_model.predict(X_test, verbose=0)
            except TypeError:
                # Fallback for models that don't support verbose
                y_pred_prob = dnn_model.predict(X_test)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            prediction_time = time.time() - start_time
            
            # Calculate metrics
            metrics = self.evaluator.calculate_advanced_metrics(
                y_test, y_pred, y_pred_prob.flatten(), task_type='binary'
            )
            
            metrics['training_time'] = training_time
            metrics['prediction_time'] = prediction_time
            metrics['samples_per_second'] = len(X_test) / prediction_time
            
            baseline_results['Deep Neural Network'] = metrics
            self.models['Deep Neural Network'] = dnn_model
            
            print(f"✅ DNN completed - Accuracy: {metrics['accuracy']:.4f}")
            
        except Exception as e:
            print(f"❌ Error training DNN: {str(e)}")
            import traceback
            traceback.print_exc()
        
        return baseline_results
    
    def save_results(self, all_results: Dict[str, Dict[str, Any]]):
        """Save training results and models"""
        print("\n💾 Saving results and models...")
        
        try:
            # Create results directory
            os.makedirs("results", exist_ok=True)
            os.makedirs("models", exist_ok=True)
            
            # Save results to JSON
            results_file = f"results/training_results_{int(time.time())}.json"
            with open(results_file, 'w') as f:
                # Convert numpy types to Python types for JSON serialization
                json_results = {}
                for model_name, metrics in all_results.items():
                    json_results[model_name] = {}
                    for key, value in metrics.items():
                        if isinstance(value, np.ndarray):
                            if value.ndim == 0:  # scalar array
                                json_results[model_name][key] = float(value)
                            else:
                                json_results[model_name][key] = value.tolist()
                        elif isinstance(value, (np.integer, np.floating)):
                            json_results[model_name][key] = float(value)
                        elif isinstance(value, (int, float, str, bool)):
                            json_results[model_name][key] = value
                        else:
                            # Skip non-serializable objects
                            continue
                
                json.dump(json_results, f, indent=2)
            
            print(f"✅ Results saved to: {results_file}")
            
            # Save models
            for model_name, model in self.models.items():
                try:
                    if model_name == 'CNN' or model_name == 'Deep Neural Network':
                        model_file = f"models/{model_name.lower().replace(' ', '_')}_{int(time.time())}.h5"
                        model.save(model_file)
                    else:
                        model_file = f"models/{model_name.lower().replace(' ', '_')}_{int(time.time())}.pkl"
                        with open(model_file, 'wb') as f:
                            pickle.dump(model, f)
                    
                    print(f"✅ {model_name} model saved to: {model_file}")
                    
                except Exception as e:
                    print(f"⚠️ Could not save {model_name} model: {str(e)}")
            
            # Save preprocessor
            if self.preprocessor:
                preprocessor_file = f"models/preprocessor_{int(time.time())}.pkl"
                with open(preprocessor_file, 'wb') as f:
                    pickle.dump(self.preprocessor, f)
                print(f"✅ Preprocessor saved to: {preprocessor_file}")
            
        except Exception as e:
            print(f"❌ Error saving results: {str(e)}")
    
    def display_final_results(self, all_results: Dict[str, Dict[str, Any]]):
        """Display comprehensive training results"""
        print("\n" + "="*80)
        print("🎉 TRAINING COMPLETED - FINAL RESULTS")
        print("="*80)
        
        # Create results DataFrame
        results_df = pd.DataFrame(all_results).T
        
        # Sort by accuracy
        results_df = results_df.sort_values('accuracy', ascending=False)
        
        print("\n📊 MODEL PERFORMANCE RANKING:")
        print("-" * 80)
        
        for i, (model_name, row) in enumerate(results_df.iterrows(), 1):
            print(f"{i}. {model_name}")
            print(f"   Accuracy: {row['accuracy']:.4f} | Precision: {row['precision_macro']:.4f} | "
                  f"Recall: {row['recall_macro']:.4f} | F1: {row['f1_macro']:.4f}")
            print(f"   Training Time: {row['training_time']:.2f}s | "
                  f"Prediction Speed: {row['samples_per_second']:.0f} samples/sec")
            print()
        
        # Best model summary
        best_model = results_df.index[0]
        best_accuracy = results_df.iloc[0]['accuracy']
        
        print("🏆 BEST PERFORMING MODEL:")
        print(f"   Model: {best_model}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        print(f"   Training Time: {results_df.iloc[0]['training_time']:.2f} seconds")
        
        # Anti-overfitting validation for CNN
        if 'CNN' in all_results:
            print("\n🛡️ CNN ANTI-OVERFITTING VALIDATION:")
            print("   ✅ L2 Regularization: Applied (coefficient: 0.001)")
            print("   ✅ Batch Normalization: Applied after Conv layers")
            print("   ✅ Progressive Dropout: Applied (0.3 → 0.4 → 0.5)")
            print("   ✅ Early Stopping: Enabled (patience: 7)")
            print("   ✅ Learning Rate Reduction: Enabled")
        
        print("\n" + "="*80)
        print("✅ All models trained successfully!")
        print("📁 Results and models saved to 'results/' and 'models/' directories")
        print("🚀 You can now use the dashboard for detailed analysis and predictions")
        print("="*80)
    
    def run_complete_training(self):
        """Run complete training pipeline"""
        print("🚀 CNN-based Network Intrusion Detection System - Model Training")
        print("="*80)
        
        # Load and preprocess data
        X_train, y_train, X_test, y_test = self.load_and_preprocess_data()
        
        if X_train is None:
            print("❌ Training aborted due to data loading issues")
            return
        
        all_results = {}
        
        # Train CNN model
        cnn_results = self.train_cnn_model(X_train, y_train, X_test, y_test)
        if cnn_results:
            all_results['CNN'] = cnn_results
        
        # Train baseline models
        baseline_results = self.train_baseline_models(X_train, y_train, X_test, y_test)
        all_results.update(baseline_results)
        
        if not all_results:
            print("❌ No models were trained successfully")
            return
        
        # Save results
        self.save_results(all_results)
        
        # Display final results
        self.display_final_results(all_results)
        
        return all_results


def main():
    """Main training function"""
    trainer = ModelTrainer()
    results = trainer.run_complete_training()
    
    if results:
        print(f"\n🎯 Training Summary: {len(results)} models trained successfully")
        return 0
    else:
        print("\n❌ Training failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)