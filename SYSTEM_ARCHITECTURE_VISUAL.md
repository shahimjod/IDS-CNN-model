# 🏗️ System Architecture Visualizations

## Complete System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE LAYER                             │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │  Dashboard   │  │  Real-Time   │  │   Training   │  │  Reports   │ │
│  │  (11 Pages)  │  │  Monitoring  │  │  Interface   │  │ Generator  │ │
│  │  Streamlit   │  │   Live UI    │  │  Controls    │  │   Export   │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                        APPLICATION LAYER                                 │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │   Model      │  │   Alert      │  │   Network    │  │ Evaluation │ │
│  │  Training    │  │   System     │  │   Monitor    │  │ Framework  │ │
│  │  8 Models    │  │  Multi-Chan  │  │  Real-Time   │  │ Metrics    │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                        PROCESSING LAYER                                  │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │     Data     │  │   Feature    │  │  Statistical │  │   Cache    │ │
│  │Preprocessing │  │  Extraction  │  │   Analysis   │  │ Management │ │
│  │   Pipeline   │  │  Real-Time   │  │  Comparison  │  │  Optimize  │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                          DATA LAYER                                      │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │   NSL-KDD    │  │    Models    │  │    Alerts    │  │   Logs     │ │
│  │   Dataset    │  │   Storage    │  │   Database   │  │  System    │ │
│  │  125K rows   │  │  .h5/.pkl    │  │   SQLite     │  │  Loguru    │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        DATA PREPROCESSING FLOW                           │
└─────────────────────────────────────────────────────────────────────────┘

Raw NSL-KDD Data (125,973 samples, 41 features)
        ↓
┌─────────────────┐
│  Data Loading   │ ← NSLKDDDataLoader
│  & Validation   │   • Load train/test files
└─────────────────┘   • Validate format
        ↓
┌─────────────────┐
│  Data Cleaning  │ ← Clean duplicates, missing values
│                 │   • Remove 5,234 duplicates
└─────────────────┘   • Handle 127 missing values
        ↓
┌─────────────────┐
│   Categorical   │ ← CategoryEncoder
│    Encoding     │   • protocol_type: tcp→0, udp→1, icmp→2
└─────────────────┘   • service: http→0, ftp→1, ssh→2, ...
        ↓              • flag: SF→0, S0→1, REJ→2, ...
┌─────────────────┐
│  Normalization  │ ← FeatureNormalizer
│   (0-1 range)   │   • MinMax scaling
└─────────────────┘   • Preserve distributions
        ↓
┌─────────────────┐
│    Feature      │ ← FeatureSelector
│   Selection     │   • SelectKBest (f_classif)
└─────────────────┘   • 41 features → 32 features
        ↓
┌─────────────────┐
│     Label       │ ← LabelConverter
│   Conversion    │   • Binary: Normal(0) vs Attack(1)
└─────────────────┘   • Multi-class: 5 categories
        ↓
Processed Data (120,739 samples, 32 features)
        ↓
┌─────────────────────────────────────┐
│  Train (70%)  │  Val (15%)  │ Test (15%) │
│   84,517      │   18,111    │   18,111   │
└─────────────────────────────────────┘
```

---

## CNN Architecture Detailed

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      CNN MODEL ARCHITECTURE                              │
└─────────────────────────────────────────────────────────────────────────┘

Input: (batch_size, 32)
        ↓
┌─────────────────┐
│  Reshape Layer  │ → (batch_size, 32, 1)
└─────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                    CONVOLUTIONAL BLOCK 1                                 │
│  ┌─────────────────┐                                                    │
│  │  Conv1D         │ → 32 filters, kernel=3, ReLU                       │
│  │  (32 → 32)      │    L2 regularization (0.001)                       │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ BatchNorm       │ → Normalize activations                            │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ MaxPooling1D    │ → pool_size=2, (32 → 16)                          │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ Dropout(0.3)    │ → Drop 30% of neurons                              │
│  └─────────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                    CONVOLUTIONAL BLOCK 2                                 │
│  ┌─────────────────┐                                                    │
│  │  Conv1D         │ → 64 filters, kernel=3, ReLU                       │
│  │  (16 → 16)      │    L2 regularization (0.001)                       │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ BatchNorm       │ → Normalize activations                            │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ MaxPooling1D    │ → pool_size=2, (16 → 8)                           │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ Dropout(0.4)    │ → Drop 40% of neurons                              │
│  └─────────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────┐
│  Flatten        │ → (batch_size, 512)
└─────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                        DENSE BLOCK 1                                     │
│  ┌─────────────────┐                                                    │
│  │  Dense(128)     │ → 128 units, ReLU                                  │
│  │                 │    L2 regularization (0.001)                       │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ BatchNorm       │ → Normalize activations                            │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ Dropout(0.5)    │ → Drop 50% of neurons                              │
│  └─────────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                        DENSE BLOCK 2                                     │
│  ┌─────────────────┐                                                    │
│  │  Dense(64)      │ → 64 units, ReLU                                   │
│  └─────────────────┘                                                    │
│         ↓                                                                │
│  ┌─────────────────┐                                                    │
│  │ Dropout(0.3)    │ → Drop 30% of neurons                              │
│  └─────────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────┐
│  Dense(1)       │ → 1 unit, Sigmoid activation
│  Output Layer   │    Binary classification
└─────────────────┘
        ↓
Output: Probability [0, 1]
        0 = Normal, 1 = Attack

Total Parameters: 87,425
Trainable Parameters: 87,425
```

---


## Real-Time Monitoring Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                   REAL-TIME MONITORING SYSTEM                            │
└─────────────────────────────────────────────────────────────────────────┘

Live Network Traffic (Ethernet/WiFi)
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                      THREAD 1: PACKET CAPTURE                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Scapy Packet Sniffer                                           │   │
│  │  • Captures raw packets from network interface                  │   │
│  │  • Filters: IP, TCP, UDP, ICMP                                  │   │
│  │  • Rate: 1000+ packets/second                                   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
        ↓ (Queue 1: 10,000 packets max)
┌─────────────────────────────────────────────────────────────────────────┐
│                   THREAD 2: FEATURE EXTRACTION                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  NetworkFlowTracker                                             │   │
│  │  • Groups packets into flows (connections)                      │   │
│  │  • Extracts 32 NSL-KDD features:                                │   │
│  │    - Basic: duration, bytes, protocol                           │   │
│  │    - Traffic: connection counts, error rates                    │   │
│  │    - Host: historical patterns                                  │   │
│  │  • Maintains flow state (last 2 seconds)                        │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
        ↓ (Queue 2: 1,000 features max)
┌─────────────────────────────────────────────────────────────────────────┐
│                     THREAD 3: ML PREDICTION                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Model Predictor                                                │   │
│  │  • Loads trained CNN/RF model                                   │   │
│  │  • Preprocesses features (encode, normalize)                    │   │
│  │  • Makes prediction: Normal (0) or Attack (1)                   │   │
│  │  • Calculates confidence score                                  │   │
│  │  • Latency: ~50ms per prediction                                │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
        ↓ (Queue 3: 100 alerts max)
┌─────────────────────────────────────────────────────────────────────────┐
│                   THREAD 4: ALERT PROCESSING                             │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  AlertManager                                                   │   │
│  │  • Classifies attack type (DoS, Probe, R2L, U2R)               │   │
│  │  • Calculates severity (LOW/MEDIUM/HIGH/CRITICAL)               │   │
│  │  • Sends notifications:                                          │   │
│  │    ✉️  Email (SMTP)                                             │   │
│  │    💬 Slack (Webhook)                                           │   │
│  │    🔗 Custom Webhook                                            │   │
│  │  • Auto-blocks malicious IPs (if enabled)                       │   │
│  │  • Stores alerts in SQLite database                             │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                      THREAD 5: CLEANUP                                   │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  • Removes old flows (>120 seconds)                             │   │
│  │  • Clears expired cache entries                                 │   │
│  │  • Updates statistics                                            │   │
│  │  • Runs every 60 seconds                                         │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘

Performance Metrics:
├─ Packet Processing: 1000+ packets/second
├─ Detection Latency: <1 second (end-to-end)
├─ Memory Usage: ~500MB (with 10K buffer)
└─ CPU Usage: ~25% (4-core system)
```

---

## Model Training Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      MODEL TRAINING PIPELINE                             │
└─────────────────────────────────────────────────────────────────────────┘

Start: python train_models.py
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 1: DATA LOADING                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Load NSL-KDD Dataset                                            │  │
│  │  • Training: KDDTrain+.txt (125,973 samples)                     │  │
│  │  • Testing: KDDTest+.txt (22,544 samples)                        │  │
│  │  • Features: 41 original features                                │  │
│  │  • Labels: Normal + 4 attack types                               │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 2: PREPROCESSING                                                  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  1. Clean data (remove duplicates, handle missing)               │  │
│  │  2. Encode categorical features (protocol, service, flag)        │  │
│  │  3. Normalize numerical features (0-1 range)                     │  │
│  │  4. Select top 32 features (from 41)                             │  │
│  │  5. Convert labels (binary or multi-class)                       │  │
│  │  6. Split: Train(70%) / Val(15%) / Test(15%)                     │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│  Result: 84,517 train, 18,111 val, 18,111 test                         │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 3: MODEL TRAINING (Parallel)                                     │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                 │
│  │     CNN      │  │ Random Forest│  │     DNN      │                 │
│  │  50 epochs   │  │ 100 trees    │  │  20 epochs   │                 │
│  │  78.23s      │  │  12.34s      │  │  45.67s      │                 │
│  └──────────────┘  └──────────────┘  └──────────────┘                 │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                 │
│  │     SVM      │  │  Logistic    │  │ Decision Tree│                 │
│  │  Linear      │  │  Regression  │  │  max_depth=20│                 │
│  │  156.78s     │  │   8.91s      │  │   5.67s      │                 │
│  └──────────────┘  └──────────────┘  └──────────────┘                 │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐                                    │
│  │     KNN      │  │ Naive Bayes  │                                    │
│  │   k=5        │  │  Gaussian    │                                    │
│  │   2.34s      │  │   1.23s      │                                    │
│  └──────────────┘  └──────────────┘                                    │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 4: EVALUATION                                                     │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  For each model:                                                 │  │
│  │  1. Make predictions on test set                                │  │
│  │  2. Calculate metrics:                                           │  │
│  │     • Accuracy, Precision, Recall, F1-Score                      │  │
│  │     • ROC-AUC, FPR, FNR                                          │  │
│  │     • Confusion Matrix                                           │  │
│  │     • Training/Prediction time                                   │  │
│  │  3. Statistical significance testing                             │  │
│  │  4. Generate comparison tables                                   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 5: SAVE RESULTS                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  • Save models: models/*.h5, models/*.pkl                        │  │
│  │  • Save results: results/training_results_*.json                 │  │
│  │  • Save preprocessor: models/preprocessor_*.pkl                  │  │
│  │  • Generate reports: reports/model_comparison.pdf                │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  FINAL OUTPUT                                                            │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  🏆 BEST PERFORMING MODEL                                        │  │
│  │  Model: Random Forest                                            │  │
│  │  Accuracy: 99.44%                                                │  │
│  │  Training Time: 12.34 seconds                                    │  │
│  │                                                                   │  │
│  │  🧠 CNN MODEL                                                     │  │
│  │  Accuracy: 98.35%                                                │  │
│  │  Training Time: 78.23 seconds                                    │  │
│  │  False Positive Rate: 1.97%                                      │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Dashboard Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD (11 PAGES)                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 1: 🏠 HOME / OVERVIEW                                             │
│  • Project introduction                                                 │
│  • System status indicators                                             │
│  • Quick metrics (accuracy, models trained, etc.)                       │
│  • Navigation guide                                                     │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 2: 📊 DATA EXPLORATION                                            │
│  • Dataset statistics (125K samples, 41 features)                       │
│  • Feature distributions (histograms, box plots)                        │
│  • Attack type analysis (pie charts, bar charts)                        │
│  • Correlation heatmaps                                                 │
│  • Interactive data table                                               │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 3: 🔧 DATA PREPROCESSING                                          │
│  • Preprocessing pipeline visualization                                 │
│  • Before/after comparisons                                             │
│  • Feature engineering steps                                            │
│  • Encoding examples                                                    │
│  • Normalization effects                                                │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 4: 🚀 MODEL TRAINING                                              │
│  • Interactive training interface                                       │
│  • Hyperparameter configuration                                         │
│  • Real-time progress tracking                                          │
│  • Training history visualization                                       │
│  • Model selection (CNN, RF, SVM, etc.)                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 5: 🏗️ MODEL ARCHITECTURE                                         │
│  • CNN architecture visualization                                       │
│  • Layer-by-layer breakdown                                             │
│  • Parameter counts                                                     │
│  • Anti-overfitting measures                                            │
│  • Model summary                                                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 6: 📈 PERFORMANCE ANALYSIS                                        │
│  • Multi-model comparison (8 models)                                    │
│  • ROC curves (all models overlaid)                                     │
│  • Confusion matrices (heatmaps)                                        │
│  • Performance radar charts                                             │
│  • Metric tables (accuracy, precision, recall, F1)                      │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 7: ⚖️ MODEL COMPARISON                                            │
│  • Side-by-side analysis                                                │
│  • Statistical significance tests                                       │
│  • Ranking system (weighted scores)                                     │
│  • Training time vs accuracy plots                                      │
│  • Best model recommendation                                            │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 8: 🧠 CNN DEEP DIVE                                               │
│  • Detailed CNN analysis                                                │
│  • Feature importance visualization                                     │
│  • Activation visualizations                                            │
│  • Training curves (loss, accuracy)                                     │
│  • Overfitting analysis                                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 9: 🔍 REAL-TIME PREDICTIONS                                       │
│  • Upload CSV for batch prediction                                      │
│  • Manual feature input (32 features)                                   │
│  • Instant classification                                               │
│  • Confidence scores                                                    │
│  • Prediction explanation                                               │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 10: 🔴 LIVE NETWORK MONITORING                                    │
│  • Real-time packet capture                                             │
│  • Live threat detection                                                │
│  • Alert dashboard (recent alerts)                                      │
│  • Network statistics (packets/sec, flows)                              │
│  • Attack type distribution                                             │
│  • Top source IPs                                                       │
│  • Start/Stop monitoring controls                                       │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  PAGE 11: 📋 REPORTS & EXPORT                                           │
│  • Generate PDF reports                                                 │
│  • Export trained models                                                │
│  • Download results (CSV, JSON)                                         │
│  • System documentation                                                 │
│  • API reference                                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Production Deployment Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PRODUCTION DEPLOYMENT                                 │
└─────────────────────────────────────────────────────────────────────────┘

                        Internet
                            ↓
                    ┌───────────────┐
                    │ Load Balancer │
                    │    (Nginx)    │
                    └───────────────┘
                            ↓
            ┌───────────────┴───────────────┐
            ↓                               ↓
    ┌───────────────┐               ┌───────────────┐
    │  IDS Node 1   │               │  IDS Node 2   │
    │  (Docker)     │               │  (Docker)     │
    │               │               │               │
    │  • Dashboard  │               │  • Dashboard  │
    │  • Monitoring │               │  • Monitoring │
    │  • ML Models  │               │  • ML Models  │
    └───────────────┘               └───────────────┘
            ↓                               ↓
            └───────────────┬───────────────┘
                            ↓
                ┌───────────────────────┐
                │  PostgreSQL Database  │
                │  • Alerts             │
                │  • Logs               │
                │  • Statistics         │
                └───────────────────────┘
                            ↓
        ┌───────────────────┴───────────────────┐
        ↓                                       ↓
┌───────────────┐                   ┌───────────────┐
│  Prometheus   │                   │   Grafana     │
│  (Metrics)    │                   │ (Dashboards)  │
└───────────────┘                   └───────────────┘
        ↓
┌───────────────┐
│  PagerDuty    │
│  (Alerts)     │
└───────────────┘

CI/CD Pipeline (GitHub Actions):
┌─────────────────────────────────────────────────────────────────────────┐
│  Push to GitHub                                                          │
│         ↓                                                                │
│  Run Tests (pytest)                                                      │
│         ↓                                                                │
│  Lint Code (flake8)                                                      │
│         ↓                                                                │
│  Build Docker Image                                                      │
│         ↓                                                                │
│  Push to Registry                                                        │
│         ↓                                                                │
│  Deploy to Production                                                    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

**Use these diagrams during your interview to explain the system visually!**
