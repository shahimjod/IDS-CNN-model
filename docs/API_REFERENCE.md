# API Reference Documentation

## Core Classes and Methods

### Data Preprocessing

#### NSLKDDDataLoader

```python
class NSLKDDDataLoader:
    """Data loader and cleaner for NSL-KDD dataset"""
    
    def __init__(self):
        """Initialize the data loader with NSL-KDD column names and features"""
    
    def load_data(self, train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load NSL-KDD training and testing data files
        
        Args:
            train_path: Path to KDDTrain+.txt file
            test_path: Path to KDDTest+.txt file
            
        Returns:
            Tuple of (train_data, test_data) DataFrames
            
        Raises:
            FileNotFoundError: If data files are not found
            ValueError: If data format is invalid
        """
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean data by removing duplicates and handling missing values
        
        Args:
            data: Raw NSL-KDD DataFrame
            
        Returns:
            Cleaned DataFrame
        """
    
    def get_data_statistics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data statistics
        
        Args:
            data: NSL-KDD DataFrame
            
        Returns:
            Dictionary containing data statistics
        """
```

#### PreprocessingPipeline

```python
class PreprocessingPipeline:
    """Complete preprocessing pipeline for NSL-KDD data"""
    
    def __init__(self, feature_selection_k: int = 30, balance_method: str = 'smote'):
        """
        Initialize preprocessing pipeline
        
        Args:
            feature_selection_k: Number of top features to select
            balance_method: Method for class balancing ('smote' or 'class_weights')
        """
    
    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit preprocessing pipeline and transform training data
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Tuple of (transformed_X, transformed_y)
        """
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted pipeline
        
        Args:
            X: Features to transform
            
        Returns:
            Transformed features array
        """
    
    def save_preprocessors(self, path: str) -> None:
        """Save fitted preprocessors to file"""
    
    def load_preprocessors(self, path: str) -> None:
        """Load fitted preprocessors from file"""
```

### CNN Model

#### CNNModel

```python
class CNNModel:
    """CNN-based Network Intrusion Detection Model with anti-overfitting measures"""
    
    def __init__(self, l2_reg: float = 0.001, random_state: int = 42):
        """
        Initialize CNN model
        
        Args:
            l2_reg: L2 regularization coefficient
            random_state: Random seed for reproducibility
        """
    
    def build_model(self, input_shape: Tuple[int], num_classes: int, task_type: str = 'binary') -> tf.keras.Model:
        """
        Build CNN architecture with anti-overfitting measures
        
        Args:
            input_shape: Shape of input features
            num_classes: Number of output classes
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Compiled Keras model
        """
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: np.ndarray, y_val: np.ndarray, 
                   epochs: int = 50, batch_size: int = 128) -> tf.keras.callbacks.History:
        """
        Train the CNN model with callbacks
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Maximum number of training epochs
            batch_size: Training batch size
            
        Returns:
            Training history object
        """
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance on test data
        
        Args:
            X_test, y_test: Test data
            
        Returns:
            Dictionary of evaluation metrics
        """
    
    def predict(self, X: np.ndarray, return_probabilities: bool = False) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X: Input features
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Predictions or probabilities array
        """
    
    def save_model(self, filepath: str) -> None:
        """Save trained model to file"""
    
    def load_model(self, filepath: str) -> None:
        """Load trained model from file"""
```

### Baseline Models

#### TraditionalMLModels

```python
class TraditionalMLModels:
    """Traditional machine learning models for baseline comparison"""
    
    def __init__(self, random_state: int = 42):
        """Initialize traditional ML models"""
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                        task_type: str = 'binary') -> Dict[str, Any]:
        """
        Train all traditional ML models
        
        Args:
            X_train, y_train: Training data
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary of trained models and training times
        """
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray, 
                           trained_models: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all trained models
        
        Args:
            X_test, y_test: Test data
            trained_models: Dictionary of trained models
            
        Returns:
            Dictionary of model evaluation results
        """
```

#### DeepLearningModels

```python
class DeepLearningModels:
    """Deep learning baseline models (DNN, RNN)"""
    
    def __init__(self, random_state: int = 42):
        """Initialize deep learning models"""
    
    def build_dnn_model(self, input_shape: Tuple[int], num_classes: int, 
                       task_type: str = 'binary') -> tf.keras.Model:
        """
        Build Deep Neural Network model
        
        Args:
            input_shape: Shape of input features
            num_classes: Number of output classes
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Compiled DNN model
        """
    
    def build_rnn_model(self, input_shape: Tuple[int], num_classes: int, 
                       task_type: str = 'binary') -> tf.keras.Model:
        """
        Build Simple RNN model
        
        Args:
            input_shape: Shape of input features
            num_classes: Number of output classes
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Compiled RNN model
        """
    
    def train_model(self, model: tf.keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray) -> tf.keras.callbacks.History:
        """Train deep learning model with callbacks"""
```

### Evaluation Framework

#### EvaluationFramework

```python
class EvaluationFramework:
    """Comprehensive evaluation framework for intrusion detection models"""
    
    def __init__(self, results_dir: str = "results"):
        """Initialize evaluation framework"""
    
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                      y_prob: Optional[np.ndarray] = None, 
                                      task_type: str = 'binary') -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (optional)
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary of calculated metrics
        """
    
    def generate_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                 class_names: Optional[List[str]] = None) -> np.ndarray:
        """Generate and visualize confusion matrix"""
    
    def calculate_false_positive_negative_rates(self, y_true: np.ndarray, 
                                              y_pred: np.ndarray) -> Tuple[float, float]:
        """
        Calculate False Positive Rate and False Negative Rate
        
        Returns:
            Tuple of (FPR, FNR)
        """
    
    def perform_statistical_analysis(self, results_dict: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """
        Perform statistical significance testing on model results
        
        Args:
            results_dict: Dictionary of model results
            
        Returns:
            Statistical analysis results
        """
    
    def compare_models(self, results_dict: Dict[str, Dict[str, float]], 
                      metric: str = 'accuracy') -> pd.DataFrame:
        """
        Compare models and create ranking table
        
        Args:
            results_dict: Dictionary of model results
            metric: Metric to use for comparison
            
        Returns:
            DataFrame with model comparison results
        """
    
    def save_results(self, results: Dict[str, Any], filename: str) -> None:
        """Save evaluation results to file"""
    
    def load_results(self, filename: str) -> Dict[str, Any]:
        """Load evaluation results from file"""
```

### Visualization Components

#### BasicVisualizationComponents

```python
class BasicVisualizationComponents:
    """Basic visualization functions for data exploration and analysis"""
    
    def __init__(self, color_palette: str = 'viridis'):
        """Initialize visualization components"""
    
    def create_feature_distribution_plots(self, data: pd.DataFrame, features: Optional[List[str]] = None,
                                        plot_type: str = 'histogram') -> plt.Figure:
        """
        Create feature distribution plots
        
        Args:
            data: DataFrame containing features
            features: List of features to plot (optional)
            plot_type: 'histogram' or 'boxplot'
            
        Returns:
            Matplotlib figure object
        """
    
    def create_correlation_heatmap(self, data: pd.DataFrame, method: str = 'pearson') -> plt.Figure:
        """
        Create correlation heatmap
        
        Args:
            data: DataFrame for correlation analysis
            method: Correlation method ('pearson', 'spearman', 'kendall')
            
        Returns:
            Matplotlib figure object
        """
    
    def create_confusion_matrix_plot(self, cm: np.ndarray, class_names: List[str]) -> plt.Figure:
        """Create formatted confusion matrix visualization"""
```

#### AdvancedVisualizationComponents

```python
class AdvancedVisualizationComponents:
    """Advanced visualization components for model analysis"""
    
    def create_roc_curves(self, results_dict: Dict[str, Dict], task_type: str = 'binary') -> go.Figure:
        """
        Create ROC curves for model comparison
        
        Args:
            results_dict: Dictionary containing model results with probabilities
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Plotly figure object
        """
    
    def create_precision_recall_curves(self, results_dict: Dict[str, Dict]) -> go.Figure:
        """Create Precision-Recall curves for model comparison"""
    
    def create_3d_scatter_plot(self, data: np.ndarray, labels: np.ndarray, 
                              method: str = 'pca') -> go.Figure:
        """
        Create 3D scatter plot using dimensionality reduction
        
        Args:
            data: High-dimensional data
            labels: Data labels for coloring
            method: 'pca' or 'tsne'
            
        Returns:
            Plotly 3D scatter plot
        """
    
    def create_feature_importance_plot(self, importance_scores: np.ndarray, 
                                     feature_names: List[str]) -> go.Figure:
        """Create feature importance visualization"""
    
    def create_training_history_plot(self, history: tf.keras.callbacks.History) -> go.Figure:
        """Create training history plots (loss and accuracy curves)"""
```

### Dashboard Components

#### DashboardApp

```python
class DashboardApp:
    """Main Streamlit dashboard application"""
    
    def __init__(self):
        """Initialize dashboard application"""
    
    def create_sidebar_navigation(self) -> str:
        """
        Create sidebar navigation menu
        
        Returns:
            Selected page name
        """
    
    def render_home_page(self) -> None:
        """Render home/overview page"""
    
    def render_data_exploration_page(self) -> None:
        """Render data exploration and preprocessing page"""
    
    def render_model_training_page(self) -> None:
        """Render model training and architecture page"""
    
    def render_performance_analysis_page(self) -> None:
        """Render performance analysis and comparison page"""
    
    def render_prediction_interface(self) -> None:
        """Render real-time prediction interface"""
    
    def render_reports_page(self) -> None:
        """Render reports and export functionality page"""
```

### Utility Functions

#### Performance Optimization

```python
class PerformanceMonitor:
    """Monitor and optimize system performance"""
    
    @staticmethod
    def measure_execution_time(func):
        """Decorator to measure function execution time"""
    
    @staticmethod
    def monitor_memory_usage(func):
        """Decorator to monitor memory usage during function execution"""
    
    @staticmethod
    def get_optimal_batch_size(model, input_shape: Tuple[int]) -> int:
        """Determine optimal batch size for given model and input shape"""

class DataCache:
    """Caching system for expensive computations"""
    
    def __init__(self, cache_dir: str = "cache"):
        """Initialize cache system"""
    
    def get(self, key: str) -> Any:
        """Retrieve cached data"""
    
    def set(self, key: str, data: Any) -> None:
        """Store data in cache"""
    
    def clear(self) -> None:
        """Clear all cached data"""

def cached(cache_key: str):
    """Decorator for caching function results"""

class ProgressBar:
    """Progress tracking for long-running operations"""
    
    def __init__(self, total: int, description: str = "Processing"):
        """Initialize progress bar"""
    
    def update(self, increment: int = 1) -> None:
        """Update progress"""
    
    def close(self) -> None:
        """Close progress bar"""
```

#### Configuration Management

```python
class ConfigManager:
    """Configuration management system"""
    
    def __init__(self, config_path: str = "configs/default.yaml"):
        """Initialize configuration manager"""
    
    def load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """Validate configuration structure and values"""
    
    def get_config_value(self, key_path: str) -> Any:
        """Get configuration value using dot notation (e.g., 'cnn.learning_rate')"""
    
    def set_config_value(self, key_path: str, value: Any) -> None:
        """Set configuration value using dot notation"""
    
    def save_config(self, config_path: str) -> None:
        """Save current configuration to file"""
```

## Error Handling

All classes implement comprehensive error handling with specific exception types:

- `DataLoadingError`: Issues with loading NSL-KDD dataset
- `PreprocessingError`: Problems during data preprocessing
- `ModelTrainingError`: Errors during model training
- `EvaluationError`: Issues with model evaluation
- `ConfigurationError`: Configuration validation failures
- `DashboardError`: Dashboard rendering or interaction errors

## Usage Examples

### Basic Pipeline Usage

```python
# Initialize components
loader = NSLKDDDataLoader()
preprocessor = PreprocessingPipeline()
cnn_model = CNNModel()
evaluator = EvaluationFramework()

# Load and preprocess data
train_data, test_data = loader.load_data("data/KDDTrain+.txt", "data/KDDTest+.txt")
X_train, y_train = preprocessor.fit_transform(train_data)
X_test, y_test = preprocessor.transform(test_data)

# Train model
model = cnn_model.build_model(X_train.shape[1:], num_classes=2)
history = cnn_model.train_model(X_train, y_train, X_val, y_val)

# Evaluate model
results = evaluator.calculate_comprehensive_metrics(y_test, y_pred)
```

### Dashboard Usage

```python
# Run dashboard
streamlit run dashboard/app.py
```

### Configuration Usage

```python
from config import config

# Access configuration
learning_rate = config.cnn.learning_rate
batch_size = config.data.batch_size

# Modify configuration
config.cnn.learning_rate = 0.001
config.save()
```