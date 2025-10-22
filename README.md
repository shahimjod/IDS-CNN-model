# 🛡️ CNN-based Network Intrusion Detection System

A comprehensive deep learning solution for network security featuring **real-time monitoring**, automated threat detection, and interactive analysis dashboard.

## 🎯 Project Overview

This system implements a state-of-the-art Network Intrusion Detection System (NIDS) using Convolutional Neural Networks and traditional machine learning algorithms. The system provides both batch analysis and **real-time network monitoring** capabilities.

### 🚀 Key Features

- **🔴 Real-Time Monitoring**: Live network traffic analysis and automatic threat detection
- **🧠 Deep Learning Architecture**: Custom CNN model optimized for network intrusion detection  
- **📊 Multi-Model Comparison**: Comprehensive evaluation of 8 different algorithms
- **🚨 Intelligent Alerting**: Multi-channel notifications (Email, Slack, Webhooks)
- **🤖 Automated Response**: Automatic IP blocking and threat mitigation
- **🎛️ Interactive Dashboard**: 11-page comprehensive analysis and monitoring interface
- **📈 Advanced Analytics**: Comprehensive metrics, visualizations, and reporting
- **🐳 Production Ready**: Complete deployment pipeline with Docker support

## 🏗️ Project Structure

```
cnn-intrusion-detection/
├── dashboard/                    # Streamlit dashboard
│   ├── working_app.py           # Main dashboard application
│   └── app.py                   # Alternative dashboard
├── src/                         # Core system components
│   ├── cnn_model.py            # CNN implementation
│   ├── baseline_models.py      # Traditional ML models
│   ├── data_preprocessing.py   # Data pipeline
│   ├── evaluation_framework.py # Metrics and evaluation
│   ├── network_monitor.py      # Real-time monitoring
│   ├── alert_system.py         # Alert management
│   ├── realtime_dashboard.py   # Live monitoring interface
│   └── visualization_components.py # Charts and plots
├── config/                      # Configuration files
│   └── realtime_config.yaml    # Monitoring configuration
├── data/                        # Dataset files (NSL-KDD)
├── models/                      # Trained model files
├── docs/                        # Documentation
│   ├── SETUP_GUIDE.md          # Setup instructions
│   ├── USER_GUIDE.md           # User manual
│   ├── API_REFERENCE.md        # API documentation
│   └── ARCHITECTURE.md         # System architecture
├── deploy/                      # Deployment configurations
│   ├── Dockerfile              # Docker configuration
│   ├── docker-compose.yml      # Multi-container setup
│   └── production_config.yaml  # Production settings
├── tests/                       # Unit tests
├── logs/                        # Application logs
├── install_realtime_monitoring.py # Dependency installer
├── test_network_data.csv        # Sample test data
├── config.py                    # Configuration management
├── main.py                      # Main application entry point
├── train_models.py              # Model training script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository (if applicable)
git clone <repository-url>
cd cnn-intrusion-detection

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

Download the NSL-KDD dataset and place the files in the `data/` directory:
- `KDDTrain+.txt` - Training data
- `KDDTest+.txt` - Testing data

You can download the dataset from: [NSL-KDD Dataset](https://www.unb.ca/cic/datasets/nsl.html)

### 3. Run the System

```bash
# Setup environment and directories
python main.py --setup

# Run complete pipeline (preprocess, train, evaluate)
python main.py --all

# Launch interactive dashboard
python main.py --dashboard

# Or run individual components
python main.py --preprocess    # Data preprocessing only
python main.py --train         # Model training only
python main.py --evaluate      # Model evaluation only
```

### 4. Access Dashboard

Once the dashboard is running, open your browser and navigate to:
```
http://localhost:8501
```

## 🔴 Real-Time Monitoring Setup

### Prerequisites for Live Monitoring
- Administrator/root privileges
- Network interface access
- Additional dependencies for packet capture

### Install Monitoring Dependencies

```bash
# Automated installation
python install_realtime_monitoring.py

# Manual installation
pip install scapy psutil requests
```

### Platform-Specific Setup

#### Windows
```bash
# Run as Administrator
# Install Npcap: https://nmap.org/npcap/
```

#### Linux/macOS
```bash
# Install libpcap
sudo apt-get install libpcap-dev  # Ubuntu/Debian
brew install libpcap              # macOS

# Run with sudo
sudo streamlit run dashboard/working_app.py
```

### Configure Real-Time Monitoring

Edit `config/realtime_config.yaml`:
```yaml
network:
  interface: null  # auto-detect or specify interface
  
detection:
  confidence_threshold: 0.7
  
notifications:
  email:
    enabled: true
    smtp_server: "smtp.gmail.com"
    username: "your-email@gmail.com"
    to_email: "admin@yourcompany.com"
```

### Start Live Monitoring

1. Navigate to "🔴 Live Network Monitoring" page
2. Configure monitoring settings  
3. Click "🚀 Start Monitoring"
4. Monitor threats in real-time!

## 📊 Dashboard Features

The interactive dashboard includes 11 comprehensive pages:

1. **🏠 Home/Overview** - Project introduction and system status
2. **📊 Data Exploration** - Dataset statistics and preprocessing visualization
3. **🏗️ Model Training** - CNN architecture and training progress
4. **📈 Performance Analysis** - Multi-model comparison with advanced visualizations
5. **🔍 CNN Deep Dive** - Detailed CNN analysis and feature importance
6. **📊 Statistical Analysis** - Advanced statistical tests and insights
7. **🎯 Real-Time Predictions** - Upload data for instant classification
8. **🔴 Live Network Monitoring** - **Real-time network traffic monitoring**
9. **🎨 Visualizations Gallery** - 3D plots and interactive charts
10. **⚖️ Model Comparison** - Side-by-side model analysis
11. **📋 Reports & Export** - Generate reports and export models

### 🔴 Real-Time Monitoring Features

- **Live Packet Capture**: Monitor network traffic in real-time
- **Automatic Threat Detection**: Use trained ML models for instant detection
- **Multi-Channel Alerts**: Email, Slack, and webhook notifications
- **Attack Classification**: DoS, Probe, R2L, U2R attack identification
- **Automated Response**: Automatic IP blocking and threat mitigation
- **Interactive Dashboard**: Live metrics, charts, and network statistics

## 📚 Documentation

Comprehensive documentation is available in the `docs/` directory:

- **[Setup Guide](docs/SETUP_GUIDE.md)** - Installation and configuration instructions
- **[User Guide](docs/USER_GUIDE.md)** - Complete usage guide with examples
- **[API Reference](docs/API_REFERENCE.md)** - Detailed API documentation
- **[Architecture](docs/ARCHITECTURE.md)** - System architecture and design patterns

## 🧠 Model Architecture

### CNN Architecture
- **Input Layer**: Reshaped for 1D convolution
- **Conv1D Layer 1**: 32 filters, kernel_size=3, L2 regularization
- **BatchNormalization + MaxPooling + Dropout (0.3)**
- **Conv1D Layer 2**: 64 filters, kernel_size=3, L2 regularization
- **BatchNormalization + MaxPooling + Dropout (0.4)**
- **Dense Layer 1**: 128 units, L2 regularization, Dropout (0.5)
- **Dense Layer 2**: 64 units, Dropout (0.3)
- **Output Layer**: Binary or multi-class classification

### Anti-Overfitting Measures
- L2 regularization (coefficient: 0.001)
- Batch normalization after convolutional layers
- Progressive dropout rates (0.3 → 0.4 → 0.5)
- Early stopping with patience=7
- Learning rate reduction on plateau

### Baseline Models
- Traditional ML: Naive Bayes, Decision Tree, Random Forest, SVM, Logistic Regression, KNN
- Deep Learning: Deep Neural Network, Simple RNN

## 📈 Performance Metrics

The system evaluates models using comprehensive metrics:
- Accuracy, Precision (macro/weighted), Recall (macro/weighted)
- F1-Score (macro/weighted), ROC-AUC
- Confusion Matrix, Classification Report
- Training Time, Prediction Time
- False Positive Rate, False Negative Rate

## ⚙️ Configuration

The system uses a comprehensive configuration system in `config.py`:

```python
from config import config

# Access configuration sections
config.data.batch_size = 128
config.cnn.learning_rate = 0.0001
config.dashboard.page_title = "Custom Title"
```

Configuration sections:
- `config.data` - Data preprocessing settings
- `config.cnn` - CNN architecture and training parameters
- `config.baseline` - Baseline model parameters
- `config.evaluation` - Evaluation metrics and settings
- `config.dashboard` - Dashboard appearance and behavior
- `config.system` - System-wide settings

## 🔧 Advanced Usage

### Custom Configuration

Create a YAML configuration file:

```yaml
# custom_config.yaml
cnn:
  learning_rate: 0.001
  batch_size: 64
data:
  feature_selection_k: 30
  balance_method: "class_weights"
```

Run with custom configuration:
```bash
python main.py --config custom_config.yaml --all
```

### Logging

The system provides comprehensive logging:
- Console output with colored formatting
- File logging with rotation (logs/cnn_ids.log)
- Configurable log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)

```bash
python main.py --log-level DEBUG --train
```

## 🧪 Testing

Run tests to validate functionality:

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run tests (when implemented)
pytest tests/ -v --cov=src
```

## 📋 Requirements

### System Requirements
- Python 3.8+
- 8GB+ RAM (recommended)
- GPU support (optional, for faster training)

### Key Dependencies
- TensorFlow 2.13.0
- scikit-learn 1.3.0
- Streamlit 1.25.0
- Plotly 5.15.0
- pandas 2.0.3
- numpy 1.24.3

See `requirements.txt` for complete dependency list.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- NSL-KDD dataset creators and maintainers
- TensorFlow and scikit-learn communities
- Streamlit team for the excellent dashboard framework

## 📞 Support

For questions, issues, or contributions:
- Create an issue in the repository
- Check the documentation in the dashboard
- Review the configuration options in `config.py`

---

**Note**: This system is designed for research and educational purposes. For production deployment, additional security measures and testing should be implemented.