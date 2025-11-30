# CNN Intrusion Detection Dashboard - User Guide

## 🚀 Quick Start

### Start the Dashboard
```bash
python -m streamlit run dashboard/working_app.py
```

**URL**: http://localhost:8501

## ✨ Features

### 1. Auto-Loading Models
- Models automatically load on startup
- No dataset upload required
- Instant access to predictions

### 2. Real-Time Predictions
Three prediction methods:
- **Sample Data**: Test on real NSL-KDD samples
- **Manual Input**: Enter custom traffic parameters
- **File Upload**: Batch predictions on CSV files

### 3. Model Comparison
- Compare 8 different models
- View performance metrics
- Analyze accuracy, precision, recall, F1

### 4. Performance Analysis
- Confusion matrices
- ROC curves
- Feature importance
- Statistical analysis

## 📊 Dashboard Pages

### 🏠 Home/Overview
- System introduction
- Quick start guide
- Feature overview

### 📊 Data Exploration
- Dataset statistics
- Attack type distribution
- Feature correlation
- Data visualization

### 🏗️ Model Training
- Load pre-trained models
- View model information
- Performance metrics
- Architecture details

### 📈 Performance Analysis
- Model comparison
- Confusion matrices
- ROC curves
- Detailed metrics

### 🔍 CNN Deep Dive
- Training history
- Model architecture
- Layer-by-layer analysis

### 📊 Statistical Analysis
- Model ranking
- Statistical tests
- Performance comparison

### 🎯 Real-Time Predictions
- Sample data predictions
- Manual input
- Batch file upload
- Ground truth validation

### 🔴 Live Network Monitoring
- Real-time packet capture
- Network statistics
- Alert system

### 🎨 Visualizations Gallery
- 3D visualizations
- Feature distributions
- Interactive charts

### ⚖️ Model Comparison
- Side-by-side analysis
- Radar charts
- Detailed comparison

### 📋 Reports & Export
- Generate reports
- Export models
- Download results

## 🎯 How to Use

### Load Models
1. Open dashboard (models auto-load)
2. Or go to "Model Training" → Click "Load Pre-trained Models"
3. Wait 10-15 seconds
4. Ready to use!

### Make Predictions

#### Option 1: Sample Data (Recommended)
1. Go to "Real-Time Predictions"
2. Select "Sample Data"
3. Use slider to choose sample (0-90)
4. Click "Predict Sample"
5. See prediction vs ground truth

#### Option 2: Manual Input
1. Go to "Real-Time Predictions"
2. Select "Manual Input"
3. Enter traffic parameters:
   - Protocol: tcp/udp/icmp
   - Service: http/ftp/smtp/dns
   - Flag: SF/S0/REJ
   - Bytes, counts, etc.
4. Click "Predict"

#### Option 3: File Upload
1. Go to "Real-Time Predictions"
2. Select "File Upload"
3. Upload CSV file (NSL-KDD format)
4. Click "Predict Batch"
5. Download results

## 📈 Understanding Results

### Prediction Display
```
🎯 Prediction Result
🚨 ATTACK DETECTED (Confidence: 98.7%)

✅ Ground Truth
🚨 ACTUAL: SMURF

✅ CORRECT PREDICTION!
```

### Confidence Scores
- **> 90%**: Very confident
- **70-90%**: Confident
- **50-70%**: Uncertain
- **< 50%**: Predicts opposite class

## 🔧 Models Available

1. **CNN** - Convolutional Neural Network (Best: ~95% accuracy)
2. **Random Forest** - Ensemble method (~93% accuracy)
3. **SVM** - Support Vector Machine (~91% accuracy)
4. **Deep Neural Network** - DNN (~90% accuracy)
5. **Logistic Regression** - Linear model (~88% accuracy)
6. **Decision Tree** - Tree-based (~87% accuracy)
7. **Naive Bayes** - Probabilistic (~85% accuracy)
8. **KNN** - K-Nearest Neighbors (~88% accuracy)

## 📊 Test Data

The dashboard uses real NSL-KDD test data with:
- **Normal traffic**: HTTP, FTP, SMTP, SSH connections
- **Attack traffic**: Smurf, Neptune, Satan, and more
- **91 samples** with ground truth labels

### Sample Examples

**Sample 0-9**: Normal traffic
- HTTP connections
- Proper flags (SF)
- Normal byte counts

**Sample 10-12**: Smurf DoS attack
- S0 flag
- Count: 511 (very high!)
- serror_rate: 1.0

**Sample 13-15**: Neptune ICMP flood
- ICMP protocol
- dst_host_count: 255
- Flooding pattern

## 🐛 Troubleshooting

### Models Not Loading?
**Solution**: Refresh browser or go to "Model Training" → "Load Pre-trained Models"

### Predictions Not Working?
**Solution**: Ensure models are loaded (check sidebar status)

### Feature Mismatch Error?
**Solution**: Refresh browser (Ctrl+F5)

## 💡 Tips

### For Best Results
1. Use CNN model (highest accuracy)
2. Try multiple samples
3. Compare different models
4. Check ground truth

### For Learning
1. Start with normal samples
2. Try obvious attacks (Sample 10)
3. Compare model predictions
4. Analyze features

### For Demos
1. Load dashboard (auto-loads models)
2. Show Sample 10 (clear attack)
3. Show Sample 0 (normal traffic)
4. Compare models
5. Upload batch file

## 📝 Notes

- **First load takes longer**: TensorFlow initialization
- **Subsequent predictions are fast**: Models stay in memory
- **Ground truth validation**: Only with test data
- **Confidence scores**: Higher = more certain

## 🎓 Educational Value

The dashboard helps you:
- Understand network intrusion detection
- Learn ML model comparison
- See real attack patterns
- Practice with real data
- Analyze model performance

## 🚀 Advanced Features

### Model Architecture View
- See CNN layer structure
- View model parameters
- Understand anti-overfitting measures

### Performance Analysis
- Confusion matrices
- ROC curves
- Feature importance
- Statistical tests

### Real-Time Monitoring
- Live packet capture
- Network statistics
- Alert system
- Traffic analysis

## ✅ Success Indicators

- ✅ Models load automatically
- ✅ Predictions are accurate
- ✅ All three methods work
- ✅ No errors in console
- ✅ Fast response time

## 📞 Quick Commands

```bash
# Start dashboard
python -m streamlit run dashboard/working_app.py

# Stop dashboard
Ctrl+C (in terminal)

# Restart dashboard
Ctrl+C, then run again
```

## 🎉 Enjoy!

The dashboard is ready to use. Explore different pages, test predictions, and learn about network intrusion detection!

---

**Need Help?** Check the main README.md or PROJECT_SUMMARY.md
