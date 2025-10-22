# Contributing to CNN-based Network Intrusion Detection System

Thank you for your interest in contributing to this project! We welcome contributions from the community and are pleased to have you join us.

## 🤝 How to Contribute

### Reporting Issues

1. **Check existing issues** first to avoid duplicates
2. **Use the issue template** when creating new issues
3. **Provide detailed information** including:
   - Operating system and version
   - Python version
   - Steps to reproduce the issue
   - Expected vs actual behavior
   - Error messages and logs

### Suggesting Features

1. **Open a feature request** issue
2. **Describe the feature** in detail
3. **Explain the use case** and benefits
4. **Consider implementation** complexity

### Code Contributions

#### Getting Started

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/cnn-intrusion-detection.git
   cd cnn-intrusion-detection
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # If available
   ```

4. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

#### Development Guidelines

##### Code Style

- **Follow PEP 8** guidelines
- **Use type hints** where appropriate
- **Add docstrings** to all functions and classes
- **Keep functions small** and focused
- **Use meaningful variable names**

Example:
```python
def extract_features(data: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
    """
    Extract features from network traffic data.
    
    Args:
        data: Raw network traffic data
        feature_columns: List of column names to extract
        
    Returns:
        Extracted feature array
        
    Raises:
        ValueError: If required columns are missing
    """
    # Implementation here
    pass
```

##### Testing

- **Write tests** for new functionality
- **Maintain test coverage** above 80%
- **Test edge cases** and error conditions
- **Use pytest** for testing framework

```bash
# Run tests
pytest tests/ -v --cov=src

# Run specific test file
pytest tests/test_models.py -v
```

##### Documentation

- **Update README.md** if needed
- **Add docstrings** to new functions
- **Update API documentation** for new features
- **Include usage examples**

#### Commit Guidelines

##### Commit Message Format

```
<type>(<scope>): <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Examples:**
```bash
feat(monitoring): add real-time packet capture functionality

- Implement live network monitoring using scapy
- Add packet filtering and flow tracking
- Include basic threat detection rules

Closes #123
```

```bash
fix(dashboard): resolve model architecture display issue

- Fix KNeighborsClassifier layers attribute error
- Add proper model type detection
- Update visualization for scikit-learn models

Fixes #456
```

#### Pull Request Process

1. **Ensure tests pass**
   ```bash
   pytest tests/ -v
   ```

2. **Update documentation** if needed

3. **Create pull request** with:
   - Clear title and description
   - Reference to related issues
   - Screenshots if UI changes
   - Testing instructions

4. **Respond to feedback** promptly

5. **Squash commits** if requested

#### Code Review Checklist

- [ ] Code follows style guidelines
- [ ] Tests are included and passing
- [ ] Documentation is updated
- [ ] No breaking changes (or properly documented)
- [ ] Performance impact considered
- [ ] Security implications reviewed

## 🏗️ Development Areas

### High Priority

- **Real-time Monitoring Enhancements**
  - Deep packet inspection
  - Advanced threat detection rules
  - Performance optimizations

- **Machine Learning Improvements**
  - Online learning capabilities
  - Model ensemble methods
  - Hyperparameter optimization

- **Dashboard Features**
  - Mobile responsiveness
  - Advanced visualizations
  - Export capabilities

### Medium Priority

- **Testing and Quality**
  - Increase test coverage
  - Integration tests
  - Performance benchmarks

- **Documentation**
  - Video tutorials
  - API examples
  - Deployment guides

- **Infrastructure**
  - CI/CD pipeline
  - Automated testing
  - Docker optimizations

### Low Priority

- **Research Features**
  - Experimental algorithms
  - New datasets
  - Academic integrations

## 🛠️ Development Setup

### Environment Setup

```bash
# Clone repository
git clone https://github.com/yourusername/cnn-intrusion-detection.git
cd cnn-intrusion-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test categories
pytest tests/test_models.py
pytest tests/test_dashboard.py
```

### Code Formatting

```bash
# Format code with black
black src/ dashboard/ tests/

# Check with flake8
flake8 src/ dashboard/ tests/

# Type checking with mypy
mypy src/
```

## 📋 Issue Templates

### Bug Report Template

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Go to '...'
2. Click on '....'
3. See error

**Expected behavior**
What you expected to happen.

**Screenshots**
If applicable, add screenshots.

**Environment:**
- OS: [e.g. Windows 10, Ubuntu 20.04]
- Python version: [e.g. 3.9.7]
- Package versions: [run `pip freeze`]

**Additional context**
Any other context about the problem.
```

### Feature Request Template

```markdown
**Is your feature request related to a problem?**
A clear description of what the problem is.

**Describe the solution you'd like**
A clear description of what you want to happen.

**Describe alternatives you've considered**
Alternative solutions or features you've considered.

**Additional context**
Any other context or screenshots about the feature request.
```

## 🎯 Getting Help

- **Documentation**: Check the `docs/` directory
- **Issues**: Search existing issues before creating new ones
- **Discussions**: Use GitHub Discussions for questions
- **Code Review**: Request reviews from maintainers

## 🏆 Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes for significant contributions
- GitHub contributors page

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to making network security better! 🛡️