"""
Configuration Validation Module
Provides comprehensive validation for CNN-IDS configuration settings
"""

import os
import re
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from loguru import logger

from config import Config


class ValidationResult:
    """Container for validation results"""
    
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []
    
    def add_error(self, message: str) -> None:
        """Add validation error"""
        self.errors.append(message)
        logger.error(f"Config validation error: {message}")
    
    def add_warning(self, message: str) -> None:
        """Add validation warning"""
        self.warnings.append(message)
        logger.warning(f"Config validation warning: {message}")
    
    def add_info(self, message: str) -> None:
        """Add validation info"""
        self.info.append(message)
        logger.info(f"Config validation info: {message}")
    
    def is_valid(self) -> bool:
        """Check if validation passed (no errors)"""
        return len(self.errors) == 0
    
    def get_summary(self) -> str:
        """Get validation summary"""
        summary = []
        if self.errors:
            summary.append(f"❌ {len(self.errors)} error(s)")
        if self.warnings:
            summary.append(f"⚠️  {len(self.warnings)} warning(s)")
        if self.info:
            summary.append(f"ℹ️  {len(self.info)} info message(s)")
        
        if not summary:
            return "✅ Configuration is valid"
        
        return " | ".join(summary)


class ConfigValidator:
    """Comprehensive configuration validator"""
    
    def __init__(self, config: Config):
        self.config = config
        self.result = ValidationResult()
    
    def validate_all(self) -> ValidationResult:
        """Run all validation checks"""
        self.validate_data_config()
        self.validate_cnn_config()
        self.validate_baseline_config()
        self.validate_evaluation_config()
        self.validate_dashboard_config()
        self.validate_system_config()
        self.validate_cross_section_dependencies()
        
        return self.result
    
    def validate_data_config(self) -> None:
        """Validate data configuration section"""
        data = self.config.data
        
        # Validate file paths
        if not os.path.exists(data.train_file):
            self.result.add_error(f"Training file not found: {data.train_file}")
        
        if not os.path.exists(data.test_file):
            self.result.add_error(f"Test file not found: {data.test_file}")
        
        # Validate split ratios
        if not (0 < data.test_size < 1):
            self.result.add_error(f"test_size must be between 0 and 1, got {data.test_size}")
        
        if not (0 < data.validation_size < 1):
            self.result.add_error(f"validation_size must be between 0 and 1, got {data.validation_size}")
        
        if data.test_size + data.validation_size >= 1:
            self.result.add_error(f"Sum of test_size ({data.test_size}) and validation_size ({data.validation_size}) must be < 1")
        
        # Validate feature selection
        if data.feature_selection_k <= 0:
            self.result.add_error(f"feature_selection_k must be positive, got {data.feature_selection_k}")
        
        if data.feature_selection_k > 50:
            self.result.add_warning(f"feature_selection_k ({data.feature_selection_k}) is quite high, consider reducing for better performance")
        
        # Validate normalization method
        valid_methods = ["minmax", "standard", "robust"]
        if data.normalization_method not in valid_methods:
            self.result.add_error(f"normalization_method must be one of {valid_methods}, got '{data.normalization_method}'")
        
        # Validate balance method
        valid_balance_methods = ["smote", "class_weights", "none"]
        if data.balance_method not in valid_balance_methods:
            self.result.add_error(f"balance_method must be one of {valid_balance_methods}, got '{data.balance_method}'")
        
        # Validate categorical features
        if not data.categorical_features:
            self.result.add_warning("No categorical features specified")
        
        # Validate random state
        if data.random_state < 0:
            self.result.add_error(f"random_state must be non-negative, got {data.random_state}")
    
    def validate_cnn_config(self) -> None:
        """Validate CNN configuration section"""
        cnn = self.config.cnn
        
        # Validate architecture parameters
        if cnn.conv1_filters <= 0:
            self.result.add_error(f"conv1_filters must be positive, got {cnn.conv1_filters}")
        
        if cnn.conv2_filters <= 0:
            self.result.add_error(f"conv2_filters must be positive, got {cnn.conv2_filters}")
        
        if cnn.kernel_size <= 0:
            self.result.add_error(f"kernel_size must be positive, got {cnn.kernel_size}")
        
        if cnn.pool_size <= 0:
            self.result.add_error(f"pool_size must be positive, got {cnn.pool_size}")
        
        # Validate regularization
        if not (0 <= cnn.l2_reg <= 1):
            self.result.add_error(f"l2_reg must be between 0 and 1, got {cnn.l2_reg}")
        
        # Validate dropout rates
        if not cnn.dropout_rates:
            self.result.add_error("dropout_rates cannot be empty")
        else:
            for i, rate in enumerate(cnn.dropout_rates):
                if not (0 <= rate <= 1):
                    self.result.add_error(f"dropout_rates[{i}] must be between 0 and 1, got {rate}")
        
        # Validate dense layers
        if cnn.dense1_units <= 0:
            self.result.add_error(f"dense1_units must be positive, got {cnn.dense1_units}")
        
        if cnn.dense2_units <= 0:
            self.result.add_error(f"dense2_units must be positive, got {cnn.dense2_units}")
        
        # Validate training parameters
        if cnn.learning_rate <= 0:
            self.result.add_error(f"learning_rate must be positive, got {cnn.learning_rate}")
        
        if cnn.learning_rate > 0.1:
            self.result.add_warning(f"learning_rate ({cnn.learning_rate}) is quite high, consider reducing")
        
        if cnn.batch_size <= 0:
            self.result.add_error(f"batch_size must be positive, got {cnn.batch_size}")
        
        if cnn.batch_size > 1024:
            self.result.add_warning(f"batch_size ({cnn.batch_size}) is very large, may cause memory issues")
        
        if cnn.epochs <= 0:
            self.result.add_error(f"epochs must be positive, got {cnn.epochs}")
        
        # Validate callbacks
        if cnn.early_stopping_patience <= 0:
            self.result.add_error(f"early_stopping_patience must be positive, got {cnn.early_stopping_patience}")
        
        if cnn.reduce_lr_patience <= 0:
            self.result.add_error(f"reduce_lr_patience must be positive, got {cnn.reduce_lr_patience}")
        
        if not (0 < cnn.reduce_lr_factor < 1):
            self.result.add_error(f"reduce_lr_factor must be between 0 and 1, got {cnn.reduce_lr_factor}")
    
    def validate_baseline_config(self) -> None:
        """Validate baseline configuration section"""
        baseline = self.config.baseline
        
        # Validate traditional ML parameters
        if baseline.random_forest_n_estimators <= 0:
            self.result.add_error(f"random_forest_n_estimators must be positive, got {baseline.random_forest_n_estimators}")
        
        valid_kernels = ["linear", "poly", "rbf", "sigmoid"]
        if baseline.svm_kernel not in valid_kernels:
            self.result.add_error(f"svm_kernel must be one of {valid_kernels}, got '{baseline.svm_kernel}'")
        
        if baseline.knn_n_neighbors <= 0:
            self.result.add_error(f"knn_n_neighbors must be positive, got {baseline.knn_n_neighbors}")
        
        # Validate deep learning parameters
        if not baseline.dnn_layers:
            self.result.add_error("dnn_layers cannot be empty")
        else:
            for i, units in enumerate(baseline.dnn_layers):
                if units <= 0:
                    self.result.add_error(f"dnn_layers[{i}] must be positive, got {units}")
        
        if baseline.rnn_units <= 0:
            self.result.add_error(f"rnn_units must be positive, got {baseline.rnn_units}")
        
        # Validate training parameters
        if baseline.max_iter <= 0:
            self.result.add_error(f"max_iter must be positive, got {baseline.max_iter}")
        
        if baseline.random_state < 0:
            self.result.add_error(f"random_state must be non-negative, got {baseline.random_state}")
    
    def validate_evaluation_config(self) -> None:
        """Validate evaluation configuration section"""
        evaluation = self.config.evaluation
        
        # Validate metrics
        if not evaluation.metrics:
            self.result.add_error("metrics list cannot be empty")
        
        valid_metrics = [
            "accuracy", "precision_macro", "precision_weighted",
            "recall_macro", "recall_weighted", "f1_macro", 
            "f1_weighted", "roc_auc"
        ]
        
        for metric in evaluation.metrics:
            if metric not in valid_metrics:
                self.result.add_warning(f"Unknown metric '{metric}', valid metrics: {valid_metrics}")
        
        # Validate cross-validation
        if evaluation.cv_folds <= 1:
            self.result.add_error(f"cv_folds must be > 1, got {evaluation.cv_folds}")
        
        if evaluation.cv_folds > 10:
            self.result.add_warning(f"cv_folds ({evaluation.cv_folds}) is quite high, may be slow")
        
        # Validate significance level
        if not (0 < evaluation.significance_level < 1):
            self.result.add_error(f"significance_level must be between 0 and 1, got {evaluation.significance_level}")
    
    def validate_dashboard_config(self) -> None:
        """Validate dashboard configuration section"""
        dashboard = self.config.dashboard
        
        # Validate app settings
        if not dashboard.page_title:
            self.result.add_warning("page_title is empty")
        
        valid_layouts = ["centered", "wide"]
        if dashboard.layout not in valid_layouts:
            self.result.add_error(f"layout must be one of {valid_layouts}, got '{dashboard.layout}'")
        
        # Validate color palette
        if not dashboard.color_palette:
            self.result.add_warning("color_palette is empty")
        else:
            hex_pattern = re.compile(r'^#[0-9A-Fa-f]{6}$')
            for i, color in enumerate(dashboard.color_palette):
                if not hex_pattern.match(color):
                    self.result.add_warning(f"color_palette[{i}] '{color}' is not a valid hex color")
        
        # Validate figure size
        if len(dashboard.figure_size) != 2:
            self.result.add_error(f"figure_size must have 2 elements, got {len(dashboard.figure_size)}")
        else:
            width, height = dashboard.figure_size
            if width <= 0 or height <= 0:
                self.result.add_error(f"figure_size dimensions must be positive, got {dashboard.figure_size}")
        
        # Validate performance settings
        if dashboard.cache_ttl < 0:
            self.result.add_error(f"cache_ttl must be non-negative, got {dashboard.cache_ttl}")
        
        if dashboard.max_upload_size <= 0:
            self.result.add_error(f"max_upload_size must be positive, got {dashboard.max_upload_size}")
    
    def validate_system_config(self) -> None:
        """Validate system configuration section"""
        system = self.config.system
        
        # Validate paths
        paths_to_check = [
            ("data_dir", system.data_dir),
            ("models_dir", system.models_dir),
            ("logs_dir", system.logs_dir),
            ("reports_dir", system.reports_dir)
        ]
        
        for name, path in paths_to_check:
            if not path:
                self.result.add_error(f"{name} cannot be empty")
            else:
                # Try to create directory if it doesn't exist
                try:
                    Path(path).mkdir(parents=True, exist_ok=True)
                    self.result.add_info(f"Directory {path} is accessible")
                except Exception as e:
                    self.result.add_error(f"Cannot create/access {name} '{path}': {e}")
        
        # Validate logging
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if system.log_level not in valid_log_levels:
            self.result.add_error(f"log_level must be one of {valid_log_levels}, got '{system.log_level}'")
        
        if not system.log_format:
            self.result.add_error("log_format cannot be empty")
        
        # Validate performance settings
        if system.n_jobs < -1 or system.n_jobs == 0:
            self.result.add_error(f"n_jobs must be -1 or positive, got {system.n_jobs}")
        
        # Validate memory limit format
        if system.memory_limit:
            memory_pattern = re.compile(r'^\d+(\.\d+)?(GB|MB|KB)$', re.IGNORECASE)
            if not memory_pattern.match(system.memory_limit):
                self.result.add_error(f"memory_limit format invalid, expected format like '8GB', got '{system.memory_limit}'")
        
        # Validate random seed
        if system.random_seed < 0:
            self.result.add_error(f"random_seed must be non-negative, got {system.random_seed}")
    
    def validate_cross_section_dependencies(self) -> None:
        """Validate dependencies between configuration sections"""
        
        # Check if early stopping patience is reasonable compared to epochs
        if self.config.cnn.early_stopping_patience >= self.config.cnn.epochs:
            self.result.add_warning(
                f"early_stopping_patience ({self.config.cnn.early_stopping_patience}) "
                f"is >= epochs ({self.config.cnn.epochs}), early stopping may not be effective"
            )
        
        # Check if reduce LR patience is reasonable
        if self.config.cnn.reduce_lr_patience >= self.config.cnn.early_stopping_patience:
            self.result.add_warning(
                f"reduce_lr_patience ({self.config.cnn.reduce_lr_patience}) "
                f"should be < early_stopping_patience ({self.config.cnn.early_stopping_patience})"
            )
        
        # Check if feature selection is reasonable for the model
        if self.config.data.feature_selection_k < 10:
            self.result.add_warning(
                f"feature_selection_k ({self.config.data.feature_selection_k}) "
                f"is quite low, may limit model performance"
            )
        
        # Check batch size vs available memory (rough estimate)
        if self.config.cnn.batch_size > 512:
            self.result.add_warning(
                f"Large batch_size ({self.config.cnn.batch_size}) may require significant GPU memory"
            )


def validate_config(config: Config) -> ValidationResult:
    """
    Validate configuration and return results
    
    Args:
        config: Configuration object to validate
        
    Returns:
        ValidationResult object with errors, warnings, and info
    """
    validator = ConfigValidator(config)
    return validator.validate_all()


def validate_config_file(config_file: str) -> ValidationResult:
    """
    Validate configuration from file
    
    Args:
        config_file: Path to configuration file
        
    Returns:
        ValidationResult object
    """
    try:
        from src.config_manager import ConfigManager
        config_mgr = ConfigManager()
        
        # Load configuration from file
        if config_file.endswith('.yaml') or config_file.endswith('.yml'):
            import yaml
            with open(config_file, 'r') as f:
                config_dict = yaml.safe_load(f)
        elif config_file.endswith('.json'):
            import json
            with open(config_file, 'r') as f:
                config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_file}")
        
        # Update configuration
        config_mgr.update_config(config_dict)
        
        # Validate
        return validate_config(config_mgr.get_config())
        
    except Exception as e:
        result = ValidationResult()
        result.add_error(f"Failed to load/validate config file: {e}")
        return result