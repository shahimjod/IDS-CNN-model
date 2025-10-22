# Setup and Installation Guide

## System Requirements

### Hardware Requirements
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 5GB free space for dataset and models
- **CPU**: Multi-core processor (4+ cores recommended)
- **GPU**: Optional but recommended for faster training (CUDA-compatible)

### Software Requirements
- **Python**: 3.8 or higher (3.9+ recommended)
- **Operating System**: Windows 10+, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Git**: For version control (optional)

## Installation Methods

### Method 1: Standard Installation

1. **Clone or Download the Repository**
   ```bash
   git clone <repository-url>
   cd cnn-intrusion-detection
   ```

2. **Create Virtual Environment** (Recommended)
   ```bash
   # Using venv
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python main.py --help
   ```

### Method 2: Conda Installation

1. **Create Conda Environment**
   ```bash
   conda create -n cnn-ids python=3.9
   conda activate cnn-ids
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Method 3: Docker Installation (Advanced)

1. **Build Docker Image**
   ```bash
   docker build -t cnn-intrusion-detection .
   ```

2. **Run Container**
   ```bash
   docker run -p 8501:8501 -v $(pwd)/data:/app/data cnn-intrusion-detection
   ```

## Dataset Setup

### Download NSL-KDD Dataset

1. **Visit the Official Source**
   - Go to: https://www.unb.ca/cic/datasets/nsl.html
   - Download the NSL-KDD dataset

2. **Extract Required Files**
   Extract the following files to the `data/` directory:
   - `KDDTrain+.txt` - Training dataset
   - `KDDTest+.txt` - Testing dataset
   - `KDDTrain+.arff` - Training dataset (ARFF format, optional)
   - `KDDTest+.arff` - Testing dataset (ARFF format, optional)

3. **Verify Dataset Structure**
   ```
   data/
   ├── KDDTrain+.txt
   ├── KDDTest+.txt
   ├── KDDTrain+.arff (optional)
   └── KDDTest+.arff (optional)
   ```

### Alternative Dataset Sources

If the official source is unavailable, you can find the NSL-KDD dataset at:
- Kaggle: Search for "NSL-KDD dataset"
- UCI Machine Learning Repository
- Academic research repositories

## Configuration Setup

### Default Configuration

The system comes with pre-configured settings in `configs/default.yaml`. No additional configuration is required for basic usage.

### Custom Configuration

1. **Create Custom Configuration File**
   ```bash
   cp configs/example_custom.yaml configs/my_config.yaml
   ```

2. **Edit Configuration**
   ```yaml
   # my_config.yaml
   cnn:
     learning_rate: 0.001
     batch_size: 64
   
   data:
     feature_selection_k: 35
     balance_method: "class_weights"
   
   dashboard:
     page_title: "My IDS System"
   ```

3. **Use Custom Configuration**
   ```bash
   python main.py --config configs/my_config.yaml --all
   ```

### Environment-Specific Configurations

The system supports different environments:

- **Development**: `configs/development.yaml`
- **Production**: `configs/production.yaml`
- **Testing**: `configs/testing.yaml`

```bash
# Use specific environment
python main.py --environment production --all
```

## GPU Setup (Optional)

### NVIDIA GPU Setup

1. **Install NVIDIA Drivers**
   - Download from: https://www.nvidia.com/drivers/

2. **Install CUDA Toolkit**
   - Download CUDA 11.8 from: https://developer.nvidia.com/cuda-toolkit
   - Follow installation instructions for your OS

3. **Install cuDNN**
   - Download cuDNN from: https://developer.nvidia.com/cudnn
   - Extract and copy files to CUDA installation directory

4. **Verify GPU Setup**
   ```python
   import tensorflow as tf
   print("GPU Available:", tf.config.list_physical_devices('GPU'))
   ```

### AMD GPU Setup (ROCm)

1. **Install ROCm** (Linux only)
   ```bash
   # Ubuntu/Debian
   sudo apt update
   sudo apt install rocm-dkms rocm-libs
   ```

2. **Install TensorFlow-ROCm**
   ```bash
   pip install tensorflow-rocm
   ```

## Troubleshooting

### Common Installation Issues

#### Issue: TensorFlow Installation Fails
```bash
# Solution 1: Upgrade pip
pip install --upgrade pip setuptools wheel

# Solution 2: Install specific TensorFlow version
pip install tensorflow==2.13.0

# Solution 3: Use conda for TensorFlow
conda install tensorflow
```

#### Issue: Memory Errors During Training
```python
# Solution: Reduce batch size in configuration
# Edit configs/default.yaml
data:
  batch_size: 32  # Reduce from 128
```

#### Issue: Dataset Loading Fails
```bash
# Check file permissions
ls -la data/

# Verify file format
head -5 data/KDDTrain+.txt
```

#### Issue: Dashboard Won't Start
```bash
# Check Streamlit installation
streamlit --version

# Try alternative port
streamlit run dashboard/app.py --server.port 8502
```

### Performance Optimization

#### For Limited RAM (< 8GB)
```yaml
# configs/low_memory.yaml
data:
  batch_size: 32
  use_memory_optimization: true

cnn:
  reduce_model_size: true
```

#### For Faster Training
```yaml
# configs/fast_training.yaml
cnn:
  batch_size: 256
  use_mixed_precision: true
  
data:
  cache_preprocessed: true
```

### Logging and Debugging

#### Enable Debug Logging
```bash
python main.py --log-level DEBUG --train
```

#### Check Log Files
```bash
# View recent logs
tail -f logs/cnn_ids.log

# Search for errors
grep "ERROR" logs/cnn_ids.log
```

## Verification Steps

### 1. Test Data Loading
```bash
python -c "
from src.data_preprocessing import NSLKDDDataLoader
loader = NSLKDDDataLoader()
train_data, test_data = loader.load_data('data/KDDTrain+.txt', 'data/KDDTest+.txt')
print(f'Train shape: {train_data.shape}, Test shape: {test_data.shape}')
"
```

### 2. Test Model Training
```bash
python main.py --preprocess --train --evaluate
```

### 3. Test Dashboard
```bash
python main.py --dashboard
# Open browser to http://localhost:8501
```

### 4. Run Complete Pipeline
```bash
python main.py --all
```

## Development Setup

### For Contributors

1. **Install Development Dependencies**
   ```bash
   pip install -r requirements-dev.txt
   ```

2. **Install Pre-commit Hooks**
   ```bash
   pre-commit install
   ```

3. **Run Tests**
   ```bash
   pytest tests/ -v
   ```

4. **Code Formatting**
   ```bash
   black src/
   isort src/
   flake8 src/
   ```

### IDE Setup

#### VS Code
1. Install Python extension
2. Set interpreter to virtual environment
3. Configure settings.json:
   ```json
   {
     "python.defaultInterpreterPath": "./venv/bin/python",
     "python.linting.enabled": true,
     "python.linting.pylintEnabled": true
   }
   ```

#### PyCharm
1. Open project directory
2. Configure Python interpreter (File → Settings → Project → Python Interpreter)
3. Set up run configurations for main.py

## Next Steps

After successful installation:

1. **Read the User Guide**: `docs/USER_GUIDE.md`
2. **Explore the API Reference**: `docs/API_REFERENCE.md`
3. **Check Architecture Documentation**: `docs/ARCHITECTURE.md`
4. **Run the Quick Start Tutorial**: Follow README.md examples

## Support

If you encounter issues:

1. Check this troubleshooting guide
2. Review log files in `logs/` directory
3. Verify system requirements
4. Check GitHub issues (if applicable)
5. Create a new issue with:
   - System information
   - Error messages
   - Steps to reproduce
   - Log file contents

## Security Notes

- Keep dependencies updated: `pip install --upgrade -r requirements.txt`
- Use virtual environments to isolate dependencies
- Validate dataset files before processing
- Review configuration files for sensitive information
- Use HTTPS for data downloads when possible