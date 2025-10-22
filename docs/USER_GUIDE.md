# User Guide

## Overview

This guide provides comprehensive instructions for using the CNN-based Network Intrusion Detection System. The system offers both command-line interface and interactive dashboard for training models, analyzing performance, and making predictions.

## Getting Started

### Quick Start

1. **Setup Environment**
   ```bash
   python main.py --setup
   ```

2. **Run Complete Pipeline**
   ```bash
   python main.py --all
   ```

3. **Launch Dashboard**
   ```bash
   python main.py --dashboard
   ```

### Command Line Interface

The main entry point `main.py` provides several options:

```bash
# Show all available options
python main.py --help

# Individual components
python main.py --preprocess    # Data preprocessing only
python main.py --train         # Model training only
python main.py --evaluate      # Model evaluation only
python main.py --dashboard     # Launch dashboard only

# Combined operations
python main.py --all           # Complete pipeline
python main.py --train --evaluate  # Train and evaluate

# Configuration options
python main.py --config configs/custom.yaml --all
python main.py --environment production --train
python main.py --log-level DEBUG --all
```

## Data Management

### Dataset Requirements

The system expects NSL-KDD dataset files in the `data/` directory:
- `KDDTrain+.txt` - Training data (125,973 records)
- `KDDTest+.txt` - Testing data (22,544 records)

### Data Preprocessing

The preprocessing pipeline includes:

1. **Data Loading and Cleaning**
   - Automatic duplicate removal
   - Missing value handling
   - Data validation

2. **Feature Engineering**
   - Label encoding for categorical features (protocol_type, service, flag)
   - Min-Max normalization (0-1 scaling)
   - Feature selection (top 30-35 features)

3. **Label Processing**
   - Binary classification: Normal vs Attack
   - Multi-class classification: Normal, DoS, Probe, R2L, U2R

4. **Data Splitting and Balancing**
   - 70-15-15 train/validation/test split
   - SMOTE or class weights for imbalance handling

### Custom Data Upload

Through the dashboard, you can upload custom datasets:

1. Navigate to "Data Exploration & Preprocessing" page
2. Use the file uploader to select your dataset
3. Ensure data follows NSL-KDD format (41 features + label)
4. The system will automatically preprocess your data

## Model Training

### CNN Model

The system implements a 1D CNN with anti-overfitting measures:

**Architecture:**
- Input reshaping for 1D convolution
- Two Conv1D layers (32 and 64 filters)
- BatchNormalization and MaxPooling after each Conv1D
- Progressive Dropout (0.3 → 0.4 → 0.5)
- Dense layers with L2 regularization
- Binary or multi-class output

**Training Configuration:**
- Optimizer: Adam (learning_rate=0.0001)
- Batch size: 128 (optimized for speed)
- Early stopping: patience=7
- Learning rate reduction on plateau

### Baseline Models

The system trains multiple baseline models for comparison:

**Traditional ML Models:**
- Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Machine
- Logistic Regression
- K-Nearest Neighbors

**Deep Learning Models:**
- Deep Neural Network (3 dense layers)
- Simple RNN

### Training Process

1. **Automatic Training**
   ```bash
   python main.py --train
   ```

2. **Custom Configuration**
   ```bash
   python main.py --config configs/custom.yaml --train
   ```

3. **Monitor Training**
   - Progress bars show training status
   - Logs display detailed information
   - Dashboard shows real-time training progress

## Model Evaluation

### Comprehensive Metrics

The system calculates extensive evaluation metrics:

**Core Metrics:**
- Accuracy
- Precision (macro and weighted)
- Recall (macro and weighted)
- F1-Score (macro and weighted)
- ROC-AUC Score

**Advanced Metrics:**
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Confusion Matrix
- Classification Report
- Training and Prediction Time

### Statistical Analysis

The evaluation framework includes:
- Statistical significance testing (t-tests, ANOVA)
- Model comparison and ranking
- Performance vs complexity analysis
- Cross-validation results

### Evaluation Commands

```bash
# Evaluate all models
python main.py --evaluate

# Evaluate with custom metrics
python main.py --config configs/evaluation.yaml --evaluate
```

## Interactive Dashboard

### Accessing the Dashboard

1. **Start Dashboard**
   ```bash
   python main.py --dashboard
   ```

2. **Open Browser**
   Navigate to: `http://localhost:8501`

### Dashboard Pages

#### 1. Home/Overview
- Project introduction and objectives
- System status and workflow diagram
- Quick navigation to other pages

#### 2. Data Exploration & Preprocessing
- Dataset statistics and information
- Feature distribution plots
- Correlation heatmaps
- Class imbalance visualization
- Data upload functionality

#### 3. Model Training & Architecture
- CNN architecture visualization
- Training configuration display
- Training progress monitoring
- Training history plots (loss and accuracy)

#### 4. Performance Analysis
- Multi-model comparison tables
- Performance metrics visualization
- Confusion matrices for all models
- ROC curves and Precision-Recall curves

#### 5. CNN Model Deep Dive
- Detailed CNN performance metrics
- Feature importance analysis
- Misclassification analysis
- Confidence score distributions

#### 6. Statistical Analysis & Insights
- Statistical significance tests
- Error analysis and patterns
- Time complexity analysis
- Feature contribution analysis

#### 7. Real-Time Prediction Interface
- Upload test data for batch predictions
- Manual input form for single predictions
- Prediction confidence visualization
- Results download functionality

#### 8. Visualizations Gallery
- 3D scatter plots using PCA/t-SNE
- Interactive Plotly charts
- Attack pattern heatmaps
- Network relationship graphs

#### 9. Model Comparison Dashboard
- Side-by-side model analysis
- Radar charts for multi-metric comparison
- Performance vs complexity trade-offs
- Speed vs accuracy analysis

#### 10. Reports & Export
- PDF report generation
- Model export (.h5, .pkl formats)
- Prediction export (CSV format)
- Visualization export (PNG, SVG)

## Making Predictions

### Real-Time Predictions

1. **Through Dashboard**
   - Navigate to "Real-Time Prediction Interface"
   - Upload CSV file or use manual input form
   - View predictions with confidence scores

2. **Through Command Line**
   ```python
   from src.cnn_model import CNNModel
   
   # Load trained model
   model = CNNModel()
   model.load_model("models/cnn_model.h5")
   
   # Make predictions
   predictions = model.predict(X_new)
   probabilities = model.predict(X_new, return_probabilities=True)
   ```

### Batch Predictions

For large datasets:

1. **Prepare Data**
   - Ensure data follows NSL-KDD format
   - Save as CSV file

2. **Upload Through Dashboard**
   - Use "Real-Time Prediction Interface"
   - Upload file and download results

3. **Command Line Processing**
   ```bash
   python main.py --predict --input data/new_data.csv --output results/predictions.csv
   ```

## Configuration Management

### Configuration Structure

The system uses YAML configuration files organized by sections:

```yaml
# Example configuration
data:
  batch_size: 128
  feature_selection_k: 30
  balance_method: "smote"

cnn:
  learning_rate: 0.0001
  l2_regularization: 0.001
  dropout_rates: [0.3, 0.4, 0.5]

dashboard:
  page_title: "CNN Intrusion Detection"
  theme: "light"

system:
  random_seed: 42
  log_level: "INFO"
```

### Environment Configurations

- **Development**: `configs/development.yaml` - Debug settings, verbose logging
- **Production**: `configs/production.yaml` - Optimized for performance
- **Testing**: `configs/testing.yaml` - Minimal settings for testing

### Custom Configuration

1. **Create Custom File**
   ```bash
   cp configs/example_custom.yaml configs/my_config.yaml
   ```

2. **Edit Settings**
   ```yaml
   # Modify specific sections
   cnn:
     learning_rate: 0.001
     batch_size: 64
   ```

3. **Use Custom Configuration**
   ```bash
   python main.py --config configs/my_config.yaml --all
   ```

## Performance Optimization

### Memory Optimization

For systems with limited RAM:

```yaml
# Low memory configuration
data:
  batch_size: 32
  use_memory_optimization: true
  cache_preprocessed: false

cnn:
  reduce_model_complexity: true
```

### Speed Optimization

For faster training:

```yaml
# High performance configuration
data:
  batch_size: 256
  cache_preprocessed: true

cnn:
  use_mixed_precision: true
  parallel_training: true
```

### GPU Utilization

If GPU is available:

```yaml
system:
  use_gpu: true
  gpu_memory_growth: true
```

## Troubleshooting

### Common Issues

#### Dashboard Not Loading
```bash
# Check if port is available
netstat -an | grep 8501

# Try different port
streamlit run dashboard/app.py --server.port 8502
```

#### Memory Errors
```bash
# Reduce batch size
python main.py --config configs/low_memory.yaml --train
```

#### Training Slow/Stuck
```bash
# Enable debug logging
python main.py --log-level DEBUG --train

# Check system resources
htop  # Linux/Mac
taskmgr  # Windows
```

#### Model Performance Poor
1. Check data quality and preprocessing
2. Verify feature selection results
3. Adjust hyperparameters
4. Increase training epochs
5. Try different class balancing methods

### Log Analysis

```bash
# View recent logs
tail -f logs/cnn_ids.log

# Search for specific issues
grep "ERROR\|WARNING" logs/cnn_ids.log

# Monitor training progress
grep "Epoch\|Training" logs/cnn_ids.log
```

## Best Practices

### Data Preparation
- Ensure dataset quality and completeness
- Verify feature distributions
- Check for data leakage
- Validate preprocessing results

### Model Training
- Start with default configuration
- Monitor training curves for overfitting
- Use cross-validation for robust evaluation
- Save model checkpoints regularly

### Performance Analysis
- Compare multiple models
- Use statistical significance testing
- Analyze confusion matrices carefully
- Consider both accuracy and speed

### Dashboard Usage
- Explore data before training models
- Use visualizations to understand patterns
- Export results for further analysis
- Generate reports for documentation

## Advanced Usage

### Custom Model Development

1. **Extend CNN Architecture**
   ```python
   from src.cnn_model import CNNModel
   
   class CustomCNN(CNNModel):
       def build_model(self, input_shape, num_classes):
           # Custom architecture implementation
           pass
   ```

2. **Add New Baseline Models**
   ```python
   from src.baseline_models import TraditionalMLModels
   
   class ExtendedBaselines(TraditionalMLModels):
       def train_custom_model(self, X_train, y_train):
           # Custom model implementation
           pass
   ```

### Integration with External Systems

1. **API Integration**
   ```python
   # Create REST API endpoint
   from flask import Flask, request, jsonify
   from src.cnn_model import CNNModel
   
   app = Flask(__name__)
   model = CNNModel()
   model.load_model("models/cnn_model.h5")
   
   @app.route('/predict', methods=['POST'])
   def predict():
       data = request.json
       predictions = model.predict(data)
       return jsonify(predictions.tolist())
   ```

2. **Batch Processing**
   ```python
   # Process large datasets
   from src.data_preprocessing import PreprocessingPipeline
   
   preprocessor = PreprocessingPipeline()
   for batch in large_dataset_batches:
       processed_batch = preprocessor.transform(batch)
       predictions = model.predict(processed_batch)
   ```

## Support and Resources

### Documentation
- **Setup Guide**: `docs/SETUP_GUIDE.md`
- **API Reference**: `docs/API_REFERENCE.md`
- **Architecture**: `docs/ARCHITECTURE.md`

### Getting Help
1. Check log files for error messages
2. Review configuration settings
3. Verify system requirements
4. Consult troubleshooting section
5. Create issue with detailed information

### Contributing
1. Fork the repository
2. Create feature branch
3. Follow coding standards
4. Add tests for new features
5. Submit pull request

### Performance Benchmarks

Typical performance on standard hardware:

| Component | Time (minutes) | Memory (GB) |
|-----------|----------------|-------------|
| Data Preprocessing | 2-5 | 2-4 |
| CNN Training | 10-30 | 4-8 |
| Baseline Training | 5-15 | 2-6 |
| Evaluation | 1-3 | 1-2 |
| Dashboard Loading | <1 | 1-2 |

Results may vary based on:
- Hardware specifications
- Dataset size
- Configuration settings
- System load