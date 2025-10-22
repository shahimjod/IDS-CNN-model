# System Architecture Documentation

## Overview

The CNN-based Network Intrusion Detection System is designed with a modular architecture that separates concerns across data processing, model training, evaluation, and visualization components.

## High-Level Architecture

```mermaid
graph TB
    A[NSL-KDD Dataset] --> B[Data Preprocessing Pipeline]
    B --> C[Feature Engineering]
    C --> D[Data Splitting & Balancing]
    D --> E[Model Training Hub]
    
    E --> F[CNN Model]
    E --> G[Baseline ML Models]
    E --> H[Deep Learning Models]
    
    F --> I[Model Evaluation Framework]
    G --> I
    H --> I
    
    I --> J[Results Storage]
    J --> K[Interactive Dashboard]
    
    K --> L[Data Exploration Pages]
    K --> M[Model Analysis Pages]
    K --> N[Prediction Interface]
    K --> O[Reporting System]
```

## Component Architecture

### 1. Data Processing Layer

```mermaid
graph LR
    A[Raw NSL-KDD] --> B[DataLoader]
    B --> C[CategoryEncoder]
    C --> D[FeatureNormalizer]
    D --> E[FeatureSelector]
    E --> F[ClassBalancer]
    F --> G[DataSplitter]
```

**Components:**
- **NSLKDDDataLoader**: Handles file loading, duplicate removal, missing value handling
- **CategoryEncoder**: Label encoding for categorical features (protocol_type, service, flag)
- **FeatureNormalizer**: Min-Max scaling for numerical features (0-1 range)
- **FeatureSelector**: Identifies top 30-35 most important features
- **ClassBalancer**: SMOTE or class weights for imbalance handling
- **DataSplitter**: 70-15-15 train/validation/test splits

### 2. Model Training Layer

```mermaid
graph TB
    A[Preprocessed Data] --> B[Model Training Hub]
    B --> C[CNN Model]
    B --> D[Traditional ML Models]
    B --> E[Deep Learning Models]
    
    C --> F[Anti-Overfitting CNN]
    F --> G[L2 Regularization]
    F --> H[BatchNormalization]
    F --> I[Progressive Dropout]
    
    D --> J[Naive Bayes]
    D --> K[Decision Tree]
    D --> L[Random Forest]
    D --> M[SVM]
    D --> N[Logistic Regression]
    D --> O[KNN]
    
    E --> P[Deep Neural Network]
    E --> Q[Simple RNN]
```

**CNN Architecture Details:**
- Input Layer: Reshape for 1D convolution [samples, features, 1]
- Conv1D Layer 1: 32 filters, kernel_size=3, ReLU, L2 reg (0.001)
- BatchNormalization + MaxPooling1D + Dropout (0.3)
- Conv1D Layer 2: 64 filters, kernel_size=3, ReLU, L2 reg (0.001)
- BatchNormalization + MaxPooling1D + Dropout (0.4)
- Flatten + Dense (128 units) + BatchNorm + Dropout (0.5)
- Dense (64 units) + Dropout (0.3)
- Output Layer: 1 unit (binary) or 5 units (multi-class)

### 3. Evaluation Layer

```mermaid
graph TB
    A[Trained Models] --> B[EvaluationFramework]
    B --> C[Core Metrics]
    B --> D[Advanced Metrics]
    B --> E[Statistical Analysis]
    
    C --> F[Accuracy]
    C --> G[Precision/Recall]
    C --> H[F1-Score]
    C --> I[ROC-AUC]
    
    D --> J[Confusion Matrix]
    D --> K[Classification Report]
    D --> L[FPR/FNR]
    D --> M[Training/Prediction Time]
    
    E --> N[Statistical Tests]
    E --> O[Model Comparison]
    E --> P[Performance Ranking]
```

### 4. Dashboard Layer

```mermaid
graph TB
    A[Streamlit App] --> B[Page Router]
    B --> C[Data Pages]
    B --> D[Model Pages]
    B --> E[Analysis Pages]
    B --> F[Utility Pages]
    
    C --> G[Home/Overview]
    C --> H[Data Exploration]
    
    D --> I[Model Training]
    D --> J[CNN Deep Dive]
    
    E --> K[Performance Analysis]
    E --> L[Statistical Analysis]
    E --> M[Model Comparison]
    
    F --> N[Real-Time Predictions]
    F --> O[Visualizations Gallery]
    F --> P[Reports & Export]
```

## Data Flow Architecture

```mermaid
sequenceDiagram
    participant U as User
    participant D as Dashboard
    participant P as Preprocessing
    participant M as Models
    participant E as Evaluation
    participant V as Visualization
    
    U->>D: Upload Dataset
    D->>P: Load NSL-KDD Data
    P->>P: Clean & Preprocess
    P->>P: Feature Engineering
    P->>P: Split & Balance
    P->>M: Preprocessed Data
    
    M->>M: Train CNN Model
    M->>M: Train Baseline Models
    M->>E: Model Predictions
    
    E->>E: Calculate Metrics
    E->>E: Statistical Analysis
    E->>V: Results Data
    
    V->>D: Visualizations
    D->>U: Interactive Dashboard
```

## Anti-Overfitting Strategy

```mermaid
graph TB
    A[Anti-Overfitting Measures] --> B[Architectural]
    A --> C[Training]
    A --> D[Data]
    A --> E[Evaluation]
    
    B --> F[L2 Regularization<br/>coefficient: 0.001]
    B --> G[Batch Normalization<br/>after Conv layers]
    B --> H[Progressive Dropout<br/>0.3 → 0.4 → 0.5]
    
    C --> I[Early Stopping<br/>patience=7]
    C --> J[Learning Rate Reduction<br/>on plateau]
    C --> K[Cross-validation<br/>for robustness]
    
    D --> L[Feature Selection<br/>reduce dimensionality]
    D --> M[Class Balancing<br/>prevent bias]
    D --> N[Duplicate Removal<br/>avoid leakage]
    
    E --> O[Multiple Metrics<br/>detect overfitting]
    E --> P[Validation Curves<br/>monitor training]
    E --> Q[Statistical Tests<br/>significance]
```

## Performance Optimization

```mermaid
graph TB
    A[Performance Optimization] --> B[Training]
    A --> C[Memory]
    A --> D[Computation]
    A --> E[Dashboard]
    
    B --> F[Batch Size: 128<br/>GPU utilization]
    B --> G[Mixed Precision<br/>faster computation]
    B --> H[Data Generators<br/>memory efficient]
    
    C --> I[NumPy Arrays<br/>efficient structures]
    C --> J[Lazy Loading<br/>large datasets]
    C --> K[Memory Mapping<br/>large files]
    
    D --> L[Vectorized Operations<br/>preprocessing]
    D --> M[GPU Acceleration<br/>deep learning]
    D --> N[Caching<br/>preprocessed data]
    
    E --> O[Lazy Loading<br/>visualization]
    E --> P[Progressive Loading<br/>large datasets]
    E --> Q[Optimized Rendering<br/>Plotly charts]
```

## Configuration Management

```mermaid
graph TB
    A[Configuration System] --> B[YAML Files]
    A --> C[Environment Configs]
    A --> D[Runtime Config]
    
    B --> E[default.yaml]
    B --> F[development.yaml]
    B --> G[production.yaml]
    B --> H[testing.yaml]
    
    C --> I[Data Settings]
    C --> J[CNN Parameters]
    C --> K[Dashboard Config]
    C --> L[System Settings]
    
    D --> M[Config Manager]
    D --> N[Validation]
    D --> O[CLI Override]
```

## Error Handling Strategy

```mermaid
graph TB
    A[Error Handling] --> B[Data Errors]
    A --> C[Model Errors]
    A --> D[Dashboard Errors]
    A --> E[System Errors]
    
    B --> F[File Not Found<br/>clear messages]
    B --> G[Invalid Format<br/>validation]
    B --> H[Memory Overflow<br/>protection]
    
    C --> I[Convergence Failure<br/>alternative optimizers]
    C --> J[Memory Allocation<br/>batch adjustment]
    C --> K[Training Interruption<br/>checkpointing]
    
    D --> L[Invalid Input<br/>validation]
    D --> M[Upload Errors<br/>format checking]
    D --> N[Rendering Errors<br/>fallback options]
    
    E --> O[Logging System<br/>comprehensive]
    E --> P[Progress Tracking<br/>monitoring]
    E --> Q[Resource Monitoring<br/>optimization]
```

## Security Considerations

- Input validation for all user uploads
- Secure file handling for dataset uploads
- Memory management to prevent DoS
- Error message sanitization
- Configuration validation
- Dependency security scanning

## Scalability Design

- Modular architecture for easy extension
- Configurable batch processing
- Memory-efficient data generators
- Caching for expensive computations
- Horizontal scaling capability for model training
- Dashboard performance optimization

## Testing Strategy

- Unit tests for core functionality
- Integration tests for complete workflows
- Performance benchmarking
- Memory usage profiling
- Dashboard responsiveness testing
- Cross-validation for model robustness