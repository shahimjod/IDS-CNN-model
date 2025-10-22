"""
Constants and enumerations for the CNN-based Network Intrusion Detection System
Contains dataset-specific constants, attack type mappings, and system constants
"""

from enum import Enum
from typing import Dict, List

# NSL-KDD Dataset Constants
class NSLKDDConstants:
    """Constants related to NSL-KDD dataset"""
    
    # Column names for NSL-KDD dataset
    COLUMN_NAMES = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'attack_type', 'difficulty_level'
    ]
    
    # Categorical features
    CATEGORICAL_FEATURES = ['protocol_type', 'service', 'flag']
    
    # Binary features (0 or 1)
    BINARY_FEATURES = [
        'land', 'wrong_fragment', 'urgent', 'hot', 'logged_in', 'root_shell',
        'su_attempted', 'is_host_login', 'is_guest_login'
    ]
    
    # Count features
    COUNT_FEATURES = [
        'num_failed_logins', 'num_compromised', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'count', 'srv_count',
        'dst_host_count', 'dst_host_srv_count'
    ]
    
    # Rate features (0.0 to 1.0)
    RATE_FEATURES = [
        'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
        'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_same_srv_rate',
        'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
        'dst_host_srv_rerror_rate'
    ]
    
    # Continuous features
    CONTINUOUS_FEATURES = ['duration', 'src_bytes', 'dst_bytes']

# Attack Type Classifications
class AttackTypes:
    """Attack type classifications for NSL-KDD dataset"""
    
    # Original attack types in NSL-KDD
    NORMAL = 'normal'
    
    # DoS attacks
    DOS_ATTACKS = [
        'apache2', 'back', 'land', 'neptune', 'mailbomb', 'pod', 'processtable',
        'smurf', 'teardrop', 'udpstorm', 'worm'
    ]
    
    # Probe attacks
    PROBE_ATTACKS = [
        'ipsweep', 'mscan', 'nmap', 'portsweep', 'saint', 'satan'
    ]
    
    # R2L (Remote to Local) attacks
    R2L_ATTACKS = [
        'ftp_write', 'guess_passwd', 'imap', 'multihop', 'named', 'phf',
        'sendmail', 'snmpgetattack', 'snmpguess', 'warezmaster', 'xlock', 'xsnoop'
    ]
    
    # U2R (User to Root) attacks
    U2R_ATTACKS = [
        'buffer_overflow', 'httptunnel', 'loadmodule', 'perl', 'ps', 'rootkit',
        'sqlattack', 'xterm'
    ]
    
    # Binary classification mapping
    BINARY_MAPPING = {
        NORMAL: 0,
        **{attack: 1 for attack in DOS_ATTACKS + PROBE_ATTACKS + R2L_ATTACKS + U2R_ATTACKS}
    }
    
    # Multi-class classification mapping (5 classes)
    MULTICLASS_MAPPING = {
        NORMAL: 0,
        **{attack: 1 for attack in DOS_ATTACKS},      # DoS
        **{attack: 2 for attack in PROBE_ATTACKS},    # Probe
        **{attack: 3 for attack in R2L_ATTACKS},      # R2L
        **{attack: 4 for attack in U2R_ATTACKS}       # U2R
    }
    
    # Class names for multi-class classification
    CLASS_NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    
    # Class names for binary classification
    BINARY_CLASS_NAMES = ['Normal', 'Attack']

# Model Types
class ModelType(Enum):
    """Enumeration for different model types"""
    CNN = "cnn"
    NAIVE_BAYES = "naive_bayes"
    DECISION_TREE = "decision_tree"
    RANDOM_FOREST = "random_forest"
    SVM = "svm"
    LOGISTIC_REGRESSION = "logistic_regression"
    KNN = "knn"
    DNN = "dnn"
    RNN = "rnn"

# Task Types
class TaskType(Enum):
    """Enumeration for classification task types"""
    BINARY = "binary"
    MULTICLASS = "multiclass"

# Evaluation Metrics
class MetricNames:
    """Standard metric names used throughout the system"""
    ACCURACY = "accuracy"
    PRECISION_MACRO = "precision_macro"
    PRECISION_WEIGHTED = "precision_weighted"
    RECALL_MACRO = "recall_macro"
    RECALL_WEIGHTED = "recall_weighted"
    F1_MACRO = "f1_macro"
    F1_WEIGHTED = "f1_weighted"
    ROC_AUC = "roc_auc"
    FALSE_POSITIVE_RATE = "false_positive_rate"
    FALSE_NEGATIVE_RATE = "false_negative_rate"
    TRAINING_TIME = "training_time"
    PREDICTION_TIME = "prediction_time"

# File Paths and Extensions
class FilePaths:
    """Standard file paths and extensions"""
    
    # Data directories
    DATA_DIR = "data"
    MODELS_DIR = "models"
    LOGS_DIR = "logs"
    REPORTS_DIR = "reports"
    CACHE_DIR = "cache"
    
    # File extensions
    PICKLE_EXT = ".pkl"
    JSON_EXT = ".json"
    CSV_EXT = ".csv"
    H5_EXT = ".h5"
    PDF_EXT = ".pdf"
    PNG_EXT = ".png"
    SVG_EXT = ".svg"
    
    # Model file patterns
    CNN_MODEL_PATTERN = "cnn_model_{task_type}_{timestamp}"
    BASELINE_MODEL_PATTERN = "{model_type}_{task_type}_{timestamp}"
    PREPROCESSOR_PATTERN = "preprocessor_{timestamp}"
    RESULTS_PATTERN = "results_{timestamp}"

# Dashboard Configuration
class DashboardConstants:
    """Constants for Streamlit dashboard"""
    
    # Page names
    PAGES = [
        "🏠 Home/Overview",
        "📊 Data Exploration & Preprocessing", 
        "🏗️ Model Training & Architecture",
        "📈 Performance Analysis",
        "🔍 CNN Model Deep Dive",
        "📊 Statistical Analysis & Insights",
        "🎯 Real-Time Prediction Interface",
        "🎨 Visualizations Gallery",
        "⚖️ Model Comparison Dashboard",
        "📋 Reports & Export"
    ]
    
    # Color schemes
    ATTACK_COLORS = {
        'Normal': '#2E8B57',    # Sea Green
        'DoS': '#DC143C',       # Crimson
        'Probe': '#FF8C00',     # Dark Orange
        'R2L': '#9932CC',       # Dark Orchid
        'U2R': '#B22222'        # Fire Brick
    }
    
    # Chart configurations
    DEFAULT_FIGURE_SIZE = (12, 8)
    DEFAULT_DPI = 100
    
    # Performance thresholds
    GOOD_ACCURACY_THRESHOLD = 0.95
    ACCEPTABLE_ACCURACY_THRESHOLD = 0.90
    
    # Time thresholds (in seconds)
    FAST_TRAINING_THRESHOLD = 60
    ACCEPTABLE_TRAINING_THRESHOLD = 300

# System Constants
class SystemConstants:
    """System-wide constants"""
    
    # Version information
    VERSION = "1.0.0"
    
    # Default random seed
    RANDOM_SEED = 42
    
    # Memory limits
    MAX_MEMORY_GB = 8
    
    # Processing limits
    MAX_BATCH_SIZE = 1024
    MIN_BATCH_SIZE = 32
    
    # Validation limits
    MIN_SAMPLES_PER_CLASS = 10
    MAX_FEATURES = 1000
    
    # Time limits (in seconds)
    MAX_TRAINING_TIME = 3600  # 1 hour
    MAX_PREDICTION_TIME = 60   # 1 minute

# Error Messages
class ErrorMessages:
    """Standard error messages"""
    
    FILE_NOT_FOUND = "File not found: {filepath}"
    INVALID_FILE_FORMAT = "Invalid file format: {filepath}"
    INSUFFICIENT_MEMORY = "Insufficient memory for operation"
    INVALID_PARAMETERS = "Invalid parameters: {params}"
    MODEL_NOT_TRAINED = "Model has not been trained yet"
    PREPROCESSING_NOT_FITTED = "Preprocessor has not been fitted yet"
    INCOMPATIBLE_DATA_SHAPE = "Data shape incompatible with model: expected {expected}, got {actual}"
    MISSING_REQUIRED_COLUMNS = "Missing required columns: {columns}"