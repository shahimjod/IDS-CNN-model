# Configuration Management

This directory contains configuration files for the CNN-based Network Intrusion Detection System. The configuration system supports environment-specific settings, validation, and easy management through CLI tools.

## Configuration Files

### Core Configuration Files

- **`default.yaml`** - Default configuration values for all environments
- **`development.yaml`** - Development environment overrides
- **`production.yaml`** - Production environment overrides  
- **`testing.yaml`** - Testing environment overrides
- **`local.yaml`** - Local overrides (not tracked in git)

### Configuration Priority

Configuration values are loaded in the following order (later values override earlier ones):

1. Default configuration (`default.yaml`)
2. Environment-specific configuration (e.g., `development.yaml`)
3. Local configuration (`local.yaml`)
4. Environment variables

## Environment Variables

The following environment variables can override configuration values:

| Environment Variable | Configuration Path | Description |
|---------------------|-------------------|-------------|
| `CNN_IDS_ENV` | - | Set the environment (development/production/testing) |
| `CNN_IDS_TRAIN_FILE` | `data.train_file` | Path to training data file |
| `CNN_IDS_TEST_FILE` | `data.test_file` | Path to test data file |
| `CNN_IDS_BATCH_SIZE` | `cnn.batch_size` | Training batch size |
| `CNN_IDS_LEARNING_RATE` | `cnn.learning_rate` | Learning rate for CNN |
| `CNN_IDS_EPOCHS` | `cnn.epochs` | Number of training epochs |
| `CNN_IDS_LOG_LEVEL` | `system.log_level` | Logging level |
| `CNN_IDS_RANDOM_SEED` | `system.random_seed` | Random seed for reproducibility |
| `CNN_IDS_N_JOBS` | `system.n_jobs` | Number of parallel jobs |
| `CNN_IDS_CACHE_TTL` | `dashboard.cache_ttl` | Dashboard cache TTL in seconds |
| `CNN_IDS_MAX_UPLOAD_SIZE` | `dashboard.max_upload_size` | Max upload size in MB |

## Configuration Sections

### Data Configuration (`data`)

Controls data loading, preprocessing, and feature engineering:

```yaml
data:
  train_file: "data/KDDTrain+.txt"        # Training data file path
  test_file: "data/KDDTest+.txt"          # Test data file path
  categorical_features:                    # List of categorical feature columns
    - "protocol_type"
    - "service"
    - "flag"
  target_column: "attack_type"             # Target column name
  test_size: 0.15                         # Test set ratio (0-1)
  validation_size: 0.15                   # Validation set ratio (0-1)
  random_state: 42                        # Random seed for data splitting
  normalization_method: "minmax"          # Normalization method (minmax/standard/robust)
  feature_selection_k: 35                 # Number of top features to select
  balance_method: "smote"                 # Class balancing method (smote/class_weights/none)
  remove_duplicates: true                 # Whether to remove duplicate records
```

### CNN Configuration (`cnn`)

Controls CNN model architecture and training:

```yaml
cnn:
  # Architecture parameters
  conv1_filters: 32                       # First conv layer filters
  conv2_filters: 64                       # Second conv layer filters
  kernel_size: 3                          # Convolution kernel size
  pool_size: 2                           # Max pooling size
  
  # Regularization
  l2_reg: 0.001                          # L2 regularization coefficient
  dropout_rates: [0.3, 0.4, 0.5, 0.3]   # Dropout rates for each layer
  
  # Dense layers
  dense1_units: 128                       # First dense layer units
  dense2_units: 64                        # Second dense layer units
  
  # Training parameters
  learning_rate: 0.0001                   # Adam optimizer learning rate
  batch_size: 128                         # Training batch size
  epochs: 50                              # Maximum training epochs
  
  # Callbacks
  early_stopping_patience: 7              # Early stopping patience
  reduce_lr_patience: 3                   # Learning rate reduction patience
  reduce_lr_factor: 0.5                   # Learning rate reduction factor
```

### Baseline Configuration (`baseline`)

Controls baseline model parameters:

```yaml
baseline:
  # Traditional ML models
  random_forest_n_estimators: 100         # Random Forest trees
  svm_kernel: "linear"                    # SVM kernel type
  knn_n_neighbors: 5                      # KNN neighbors
  
  # Deep learning models
  dnn_layers: [128, 64, 32]              # DNN layer sizes
  rnn_units: 64                          # RNN units
  
  # Training parameters
  max_iter: 1000                         # Maximum iterations
  random_state: 42                       # Random seed
```

### Evaluation Configuration (`evaluation`)

Controls model evaluation and metrics:

```yaml
evaluation:
  metrics:                               # Metrics to calculate
    - "accuracy"
    - "precision_macro"
    - "precision_weighted"
    - "recall_macro"
    - "recall_weighted"
    - "f1_macro"
    - "f1_weighted"
    - "roc_auc"
  cv_folds: 5                           # Cross-validation folds
  significance_level: 0.05               # Statistical significance level
```

### Dashboard Configuration (`dashboard`)

Controls Streamlit dashboard settings:

```yaml
dashboard:
  page_title: "CNN Intrusion Detection System"  # App title
  page_icon: "🛡️"                              # App icon
  layout: "wide"                               # Layout mode (wide/centered)
  color_palette:                               # Chart color palette
    - "#1f77b4"
    - "#ff7f0e"
    # ... more colors
  figure_size: [12, 8]                        # Default figure size
  cache_ttl: 3600                             # Cache TTL in seconds
  max_upload_size: 200                        # Max upload size in MB
```

### System Configuration (`system`)

Controls system-wide settings:

```yaml
system:
  # Paths
  data_dir: "data"                       # Data directory
  models_dir: "models"                   # Models directory
  logs_dir: "logs"                       # Logs directory
  reports_dir: "reports"                 # Reports directory
  
  # Logging
  log_level: "INFO"                      # Logging level
  log_format: "{time} | {level} | {message}"  # Log format
  
  # Performance
  n_jobs: -1                            # Parallel jobs (-1 = all cores)
  memory_limit: "8GB"                   # Memory limit
  random_seed: 42                       # Global random seed
```

## Usage Examples

### Using Configuration Manager in Code

```python
from src.config_manager import get_config_manager, get_config

# Get configuration manager
config_mgr = get_config_manager()

# Get configuration object
config = get_config()

# Access configuration values
print(f"Batch size: {config.cnn.batch_size}")
print(f"Learning rate: {config.cnn.learning_rate}")

# Update configuration
config_mgr.update_config({
    "cnn": {"batch_size": 256}
})
```

### Using CLI Tool

```bash
# Show current configuration
python src/config_cli.py show

# Show specific section
python src/config_cli.py show --section cnn

# Validate configuration
python src/config_cli.py validate

# Set configuration value
python src/config_cli.py set cnn.learning_rate 0.001

# Create environment template
python src/config_cli.py create-env staging

# Export configuration
python src/config_cli.py export backup.yaml
```

### Environment-Specific Usage

```bash
# Set environment
export CNN_IDS_ENV=production

# Or specify when running
python main.py --environment production

# Override with environment variables
export CNN_IDS_BATCH_SIZE=512
export CNN_IDS_LOG_LEVEL=WARNING
python main.py
```

## Best Practices

1. **Use Environment Files**: Create environment-specific files for different deployment scenarios
2. **Local Overrides**: Use `local.yaml` for personal development settings (not committed to git)
3. **Environment Variables**: Use environment variables for sensitive or deployment-specific values
4. **Validation**: Always validate configuration before deployment using the CLI tool
5. **Documentation**: Document any custom configuration changes in your environment files

## Validation

The configuration system includes comprehensive validation:

- **Type checking**: Ensures values are of correct type
- **Range validation**: Checks numeric values are within valid ranges
- **Path validation**: Verifies file and directory paths exist or can be created
- **Cross-section validation**: Checks dependencies between configuration sections
- **Format validation**: Validates formats like hex colors, memory limits, etc.

Run validation with:

```bash
python src/config_cli.py validate
```

## Troubleshooting

### Common Issues

1. **Configuration not loading**: Check file permissions and YAML syntax
2. **Validation errors**: Run `python src/config_cli.py validate` for detailed error messages
3. **Environment variables not working**: Ensure variable names match exactly (case-sensitive)
4. **Path errors**: Check that directories exist and are writable

### Debug Configuration Loading

```python
from src.config_manager import get_config_manager

config_mgr = get_config_manager()
info = config_mgr.get_environment_info()
print(info)
```

This will show which configuration files are loaded and the current environment settings.