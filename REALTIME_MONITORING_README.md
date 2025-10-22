# 🔴 Real-Time Network Monitoring System

## Overview

This real-time network monitoring system automatically detects network intrusions as they happen, without requiring manual data uploads. The system captures live network traffic, extracts features, and uses trained ML models to identify potential attacks in real-time.

## 🚀 Key Features

### **Automatic Threat Detection**
- **Live Packet Capture**: Monitors network traffic in real-time
- **Feature Extraction**: Automatically extracts NSL-KDD style features
- **ML-Based Detection**: Uses trained CNN and ML models for prediction
- **Rule-Based Fallback**: Backup detection when ML models unavailable

### **Real-Time Alerts**
- **Instant Notifications**: Email, Slack, and webhook alerts
- **Severity Classification**: Critical, High, Medium, Low severity levels
- **Attack Type Classification**: DoS, Probe, R2L, U2R attack detection
- **Rate Limiting**: Prevents alert flooding

### **Automated Response**
- **IP Blocking**: Automatic blocking of malicious IPs
- **Logging**: Comprehensive security event logging
- **Database Storage**: SQLite database for alert history
- **Response Actions**: Configurable automated responses

### **Live Dashboard**
- **Real-Time Metrics**: Live packet rates, flow counts, alert statistics
- **Interactive Charts**: Real-time visualization of network activity
- **Alert Management**: View, acknowledge, and manage security alerts
- **Network Statistics**: Protocol distribution, top source IPs

## 📋 Prerequisites

### **System Requirements**
- **Operating System**: Windows, Linux, or macOS
- **Python**: 3.7 or higher
- **Privileges**: Administrator/root access for network monitoring
- **Memory**: Minimum 4GB RAM (8GB recommended)
- **Storage**: 1GB free space for logs and database

### **Network Requirements**
- Network interface access
- Firewall permissions for monitoring application
- Optional: Dedicated monitoring network interface

## 🛠️ Installation

### **1. Install Dependencies**

Run the automated installation script:
```bash
python install_realtime_monitoring.py
```

Or install manually:
```bash
pip install scapy psutil requests
```

### **2. Platform-Specific Setup**

#### **Windows**
```bash
# Run as Administrator
# Install Npcap (recommended) or WinPcap
# Download from: https://nmap.org/npcap/
```

#### **Linux**
```bash
# Install libpcap development files
sudo apt-get install libpcap-dev  # Ubuntu/Debian
sudo yum install libpcap-devel    # CentOS/RHEL

# Run with sudo for network access
sudo python dashboard/working_app.py
```

#### **macOS**
```bash
# Install libpcap (usually pre-installed)
brew install libpcap  # if needed

# Run with sudo for network access
sudo python dashboard/working_app.py
```

### **3. Configuration**

Edit `config/realtime_config.yaml` to customize:
- Network interface selection
- Alert thresholds
- Notification settings
- Response actions

## 🚀 Quick Start

### **1. Start the Dashboard**
```bash
streamlit run dashboard/working_app.py
```

### **2. Navigate to Live Monitoring**
- Open the dashboard in your browser
- Go to "🔴 Live Network Monitoring" page
- Configure monitoring settings
- Click "🚀 Start Monitoring"

### **3. Monitor Threats**
- View real-time metrics
- Monitor security alerts
- Analyze network statistics
- Respond to threats

## 📊 Dashboard Features

### **Monitoring Controls**
- **Start/Stop Monitoring**: Control real-time monitoring
- **Interface Selection**: Choose network interface
- **Threshold Configuration**: Set detection sensitivity
- **Notification Setup**: Configure alerts

### **Real-Time Metrics**
- **Packets/Second**: Live packet processing rate
- **Active Flows**: Number of tracked network flows
- **Alert Count**: Total security alerts generated
- **System Uptime**: Monitoring system uptime

### **Security Alerts**
- **Alert Dashboard**: View recent security alerts
- **Severity Distribution**: Alert severity breakdown
- **Attack Types**: Classification of detected attacks
- **Source IP Analysis**: Top attacking IP addresses

### **Network Statistics**
- **Protocol Distribution**: TCP/UDP/ICMP traffic breakdown
- **Traffic Patterns**: Network usage patterns
- **Connection Analysis**: Flow statistics and trends

## 🔧 Configuration Options

### **Detection Settings**
```yaml
detection:
  confidence_threshold: 0.7    # Minimum confidence for alerts
  enable_rule_based_fallback: true
  update_interval: 2           # Detection frequency (seconds)
```

### **Alert Configuration**
```yaml
alerts:
  enabled: true
  rate_limit_window: 300       # Rate limiting window (seconds)
  max_alerts_per_window: 10    # Max alerts per window
```

### **Notification Setup**
```yaml
notifications:
  email:
    enabled: true
    smtp_server: "smtp.gmail.com"
    username: "your-email@gmail.com"
    to_email: "admin@yourcompany.com"
  
  slack:
    enabled: true
    webhook_url: "https://hooks.slack.com/services/..."
```

### **Response Actions**
```yaml
response:
  auto_block:
    enabled: true
    block_duration: 3600        # Block duration (seconds)
    severity_threshold: "HIGH"  # Minimum severity for auto-block
```

## 🛡️ Security Considerations

### **Network Security**
- Monitor from dedicated network segment when possible
- Use network taps or mirror ports for production monitoring
- Implement proper firewall rules for monitoring system

### **Data Privacy**
- Enable IP address hashing for privacy compliance
- Configure data retention policies
- Implement access controls for monitoring data

### **System Security**
- Run monitoring system on hardened servers
- Use encrypted communications for alerts
- Implement proper authentication for dashboard access

## 🔍 Troubleshooting

### **Common Issues**

#### **Permission Denied**
```bash
# Solution: Run with administrator/root privileges
sudo python dashboard/working_app.py  # Linux/macOS
# Run Command Prompt as Administrator (Windows)
```

#### **No Network Interface Found**
```bash
# List available interfaces
python -c "import scapy.all as scapy; print(scapy.get_if_list())"

# Specify interface in config
network:
  interface: "eth0"  # Replace with your interface
```

#### **High CPU Usage**
```yaml
# Reduce monitoring intensity
performance:
  max_flows: 50000
  cleanup_interval: 30
```

#### **Too Many Alerts**
```yaml
# Increase thresholds
detection:
  confidence_threshold: 0.8

alerts:
  rate_limit_window: 300
  max_alerts_per_window: 5
```

### **Debug Mode**
Enable debug mode for troubleshooting:
```yaml
debug:
  enabled: true
  verbose_logging: true
  packet_dump: true
```

## 📈 Performance Optimization

### **System Tuning**
- **CPU**: Multi-core systems recommended for high-traffic networks
- **Memory**: Increase packet buffer size for high-volume networks
- **Storage**: Use SSD for database and logs
- **Network**: Dedicated monitoring interface recommended

### **Configuration Tuning**
```yaml
# High-performance configuration
network:
  packet_buffer_size: 50000

performance:
  max_flows: 500000
  cleanup_interval: 30

detection:
  batch_size: 500
  update_interval: 1
```

## 🔄 Integration Options

### **SIEM Integration**
- Export alerts to SIEM systems via webhook
- Use syslog for centralized logging
- Implement custom alert forwarding

### **Network Equipment Integration**
- Configure network switches for port mirroring
- Use network taps for passive monitoring
- Integrate with firewall for automated blocking

### **Automation Integration**
- Use webhooks for custom response actions
- Integrate with orchestration platforms
- Implement custom alert processing

## 📚 API Reference

### **Alert Webhook Format**
```json
{
  "alert_id": "alert_1634567890123",
  "timestamp": "2023-10-18T14:30:00Z",
  "alert_type": "DOS_ATTACK",
  "severity": "HIGH",
  "src_ip": "192.168.1.100",
  "dst_ip": "10.0.0.1",
  "service": "http",
  "confidence": 0.85,
  "description": "Potential DoS attack detected..."
}
```

### **Configuration API**
The system can be configured programmatically:
```python
from src.network_monitor import RealTimeNetworkMonitor
from src.alert_system import AlertManager

# Initialize components
alert_manager = AlertManager(config)
monitor = RealTimeNetworkMonitor(
    interface="eth0",
    model_predictor=your_model_predictor
)

# Start monitoring
monitor.start_monitoring()
```

## 🆘 Support

### **Getting Help**
- Check the troubleshooting section above
- Review system logs in `logs/network_monitoring.log`
- Enable debug mode for detailed information
- Check network interface permissions

### **Reporting Issues**
When reporting issues, include:
- Operating system and version
- Python version
- Error messages and logs
- Network configuration details
- Monitoring configuration

## 🔮 Future Enhancements

### **Planned Features**
- **Deep Packet Inspection**: Enhanced feature extraction
- **Machine Learning Pipeline**: Online learning capabilities
- **Distributed Monitoring**: Multi-node monitoring support
- **Advanced Visualization**: 3D network topology views
- **Threat Intelligence**: Integration with threat feeds

### **Performance Improvements**
- **GPU Acceleration**: CUDA support for ML inference
- **Parallel Processing**: Multi-threaded packet processing
- **Memory Optimization**: Reduced memory footprint
- **Network Optimization**: Optimized packet capture

---

## 🎯 **Key Benefits of Real-Time Monitoring**

✅ **Automatic Detection**: No manual data uploads required  
✅ **Instant Response**: Real-time threat detection and alerting  
✅ **Comprehensive Coverage**: Monitors all network traffic  
✅ **Scalable Architecture**: Handles high-volume networks  
✅ **Production Ready**: Enterprise-grade monitoring solution  

Transform your network security from reactive to proactive with real-time intrusion detection!