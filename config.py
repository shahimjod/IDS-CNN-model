"""
Configuration file for CNN-based Network Intrusion Detection System
Contains all hyperparameters, paths, and system settings
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class DataConfig:
    """Data preprocessing and loading configuration"""
    # File paths
    train_file: str = "data/KDDTrain+.txt"
    test_file: str = "data/KDDTest+.txt"
    
    # Preprocessing parameters
    categorical_features: List[str] = None
    numerical_features: List[str] = None
    target_column: str = "attack_type"
    
    # Data splitting
    test_size: float = 0.15
    validation_size: float = 0.15
    random_state: int = 42
    
    # Feature engineering
    normalization_method: str = "minmax"  # minmax, standard, robust
    feature_selection_k: int = 35  # Top k features to select
    
    # Class balancing
    balance_method: str = "smote"  # smote, class_weights, none
    remove_duplicates: bool = True
    
    def __post_init__(self):
        if self.categorical_features is None:
            self.categorical_features = ["protocol_type", "service", "flag"]
        
        if self.numerical_features is None:
            # Will be populated dynamically based on dataset
            self.numerical_features = []

@dataclass
class CNNConfig:
    """CNN model architecture and training configuration"""
    # Architecture parameters
    conv1_filters: int = 32
    conv2_filters: int = 64
    kernel_size: int = 3
    pool_size: int = 2
    
    # Regularization
    l2_reg: float = 0.001
    dropout_rates: List[float] = None
    
    # Dense layers
    dense1_units: int = 128
    dense2_units: int = 64
    
    # Training parameters
    learning_rate: float = 0.0001
    batch_size: int = 128
    epochs: int = 50
    
    # Callbacks
    early_stopping_patience: int = 7
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    
    def __post_init__(self):
        if self.dropout_rates is None:
            self.dropout_rates = [0.3, 0.4, 0.5, 0.3]

@dataclass
class BaselineConfig:
    """Baseline models configuration"""
    # Traditional ML models
    random_forest_n_estimators: int = 100
    svm_kernel: str = "linear"
    knn_n_neighbors: int = 5
    
    # Deep learning models
    dnn_layers: List[int] = None
    rnn_units: int = 64
    
    # Training parameters
    max_iter: int = 1000
    random_state: int = 42
    
    def __post_init__(self):
        if self.dnn_layers is None:
            self.dnn_layers = [128, 64, 32]

@dataclass
class EvaluationConfig:
    """Model evaluation configuration"""
    # Metrics to calculate
    metrics: List[str] = None
    
    # Cross-validation
    cv_folds: int = 5
    
    # Statistical tests
    significance_level: float = 0.05
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = [
                "accuracy", "precision_macro", "precision_weighted",
                "recall_macro", "recall_weighted", "f1_macro", 
                "f1_weighted", "roc_auc"
            ]

@dataclass
class DashboardConfig:
    """Streamlit dashboard configuration"""
    # App settings
    page_title: str = "CNN Intrusion Detection System"
    page_icon: str = "🛡️"
    layout: str = "wide"
    
    # Visualization settings
    color_palette: List[str] = None
    figure_size: List[int] = field(default_factory=lambda: [12, 8])
    
    # Performance settings
    cache_ttl: int = 3600  # 1 hour in seconds
    max_upload_size: int = 200  # MB
    
    def __post_init__(self):
        if self.color_palette is None:
            self.color_palette = [
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
            ]

@dataclass
class SystemConfig:
    """System-wide configuration"""
    # Paths
    project_root: str = os.getcwd()
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    reports_dir: str = "reports"
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}"
    
    # Performance
    n_jobs: int = -1  # Use all available cores
    memory_limit: str = "8GB"
    
    # Random seed for reproducibility
    random_seed: int = 42

# Global configuration instance
class Config:
    """Main configuration class that combines all config sections"""
    
    def __init__(self):
        self.data = DataConfig()
        self.cnn = CNNConfig()
        self.baseline = BaselineConfig()
        self.evaluation = EvaluationConfig()
        self.dashboard = DashboardConfig()
        self.system = SystemConfig()
    
    def update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration from dictionary"""
        for section, values in config_dict.items():
            if hasattr(self, section):
                section_config = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_config, key):
                        setattr(section_config, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "data": self.data.__dict__,
            "cnn": self.cnn.__dict__,
            "baseline": self.baseline.__dict__,
            "evaluation": self.evaluation.__dict__,
            "dashboard": self.dashboard.__dict__,
            "system": self.system.__dict__
        }

# Create global config instance
config = Config()

# Configuration management integration
def get_managed_config():
    """
    Get configuration from the configuration management system
    This function provides backward compatibility while enabling
    the new configuration management features.
    """
    try:
        from src.config_manager import get_config
        return get_config()
    except ImportError:
        # Fallback to default config if config manager is not available
        return config