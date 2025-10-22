"""
Real-time Alert System for Network Intrusion Detection
Handles alert generation, notification, and response actions
"""

import time
import json
import smtplib
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from collections import defaultdict, deque
import threading
import queue

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    import sqlite3
    SQLITE_AVAILABLE = True
except ImportError:
    SQLITE_AVAILABLE = False

class AlertSeverity:
    """Alert severity levels"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class AlertType:
    """Types of security alerts"""
    DOS_ATTACK = "DOS_ATTACK"
    PROBE_ATTACK = "PROBE_ATTACK"
    R2L_ATTACK = "R2L_ATTACK"
    U2R_ATTACK = "U2R_ATTACK"
    SUSPICIOUS_ACTIVITY = "SUSPICIOUS_ACTIVITY"
    ANOMALY_DETECTED = "ANOMALY_DETECTED"

class AlertManager:
    """Manages security alerts and notifications"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.alerts = deque(maxlen=10000)  # Keep last 10k alerts
        self.alert_counts = defaultdict(int)
        self.blocked_ips = set()
        self.alert_rules = {}
        
        # Rate limiting
        self.rate_limits = defaultdict(lambda: deque(maxlen=100))
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize database if available
        if SQLITE_AVAILABLE:
            self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database for alert storage"""
        try:
            self.db_conn = sqlite3.connect('alerts.db', check_same_thread=False)
            self.db_lock = threading.Lock()
            
            cursor = self.db_conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    service TEXT,
                    confidence REAL,
                    description TEXT,
                    raw_data TEXT,
                    status TEXT DEFAULT 'ACTIVE',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp ON alerts(timestamp);
                CREATE INDEX IF NOT EXISTS idx_src_ip ON alerts(src_ip);
                CREATE INDEX IF NOT EXISTS idx_alert_type ON alerts(alert_type);
                CREATE INDEX IF NOT EXISTS idx_severity ON alerts(severity);
            ''')
            
            self.db_conn.commit()
            self.logger.info("✅ Alert database initialized")
            
        except Exception as e:
            self.logger.error(f"Database initialization error: {e}")
            self.db_conn = None
    
    def create_alert(self, alert_data: Dict) -> Dict:
        """Create a new security alert"""
        alert = {
            'id': f"alert_{int(time.time() * 1000)}",
            'timestamp': alert_data.get('timestamp', datetime.now()),
            'alert_type': self._classify_alert_type(alert_data),
            'severity': self._calculate_severity(alert_data),
            'src_ip': alert_data.get('src_ip'),
            'dst_ip': alert_data.get('dst_ip'),
            'service': alert_data.get('service'),
            'confidence': alert_data.get('confidence', 0.0),
            'description': self._generate_description(alert_data),
            'raw_data': json.dumps(alert_data),
            'status': 'ACTIVE',
            'response_actions': []
        }
        
        # Check rate limiting
        if self._is_rate_limited(alert):
            return None
        
        # Add to memory storage
        self.alerts.append(alert)
        self.alert_counts[alert['alert_type']] += 1
        
        # Store in database
        if self.db_conn:
            self._store_alert_in_db(alert)
        
        # Trigger notifications and responses
        self._process_alert(alert)
        
        self.logger.warning(f"🚨 ALERT CREATED: {alert['alert_type']} - {alert['src_ip']} -> {alert['dst_ip']}")
        
        return alert
    
    def _classify_alert_type(self, alert_data: Dict) -> str:
        """Classify the type of attack based on features"""
        features = alert_data.get('features', {})
        service = alert_data.get('service', '')
        confidence = alert_data.get('confidence', 0.0)
        
        # High connection counts suggest DoS
        if features.get('count', 0) > 100:
            return AlertType.DOS_ATTACK
        
        # Multiple services suggest probe
        if features.get('srv_count', 0) > 10:
            return AlertType.PROBE_ATTACK
        
        # Failed login attempts suggest R2L
        if features.get('num_failed_logins', 0) > 0:
            return AlertType.R2L_ATTACK
        
        # Root shell access suggests U2R
        if features.get('root_shell', 0) > 0:
            return AlertType.U2R_ATTACK
        
        # High confidence but unclear type
        if confidence > 0.8:
            return AlertType.SUSPICIOUS_ACTIVITY
        
        return AlertType.ANOMALY_DETECTED
    
    def _calculate_severity(self, alert_data: Dict) -> str:
        """Calculate alert severity based on various factors"""
        confidence = alert_data.get('confidence', 0.0)
        features = alert_data.get('features', {})
        
        # Critical severity conditions
        if (confidence > 0.95 or 
            features.get('root_shell', 0) > 0 or
            features.get('num_compromised', 0) > 0):
            return AlertSeverity.CRITICAL
        
        # High severity conditions
        if (confidence > 0.8 or
            features.get('count', 0) > 500 or
            features.get('num_failed_logins', 0) > 5):
            return AlertSeverity.HIGH
        
        # Medium severity conditions
        if (confidence > 0.6 or
            features.get('count', 0) > 100):
            return AlertSeverity.MEDIUM
        
        return AlertSeverity.LOW
    
    def _generate_description(self, alert_data: Dict) -> str:
        """Generate human-readable alert description"""
        src_ip = alert_data.get('src_ip', 'unknown')
        dst_ip = alert_data.get('dst_ip', 'unknown')
        service = alert_data.get('service', 'unknown')
        confidence = alert_data.get('confidence', 0.0)
        
        alert_type = self._classify_alert_type(alert_data)
        
        descriptions = {
            AlertType.DOS_ATTACK: f"Potential DoS attack detected from {src_ip} targeting {dst_ip}:{service}",
            AlertType.PROBE_ATTACK: f"Network probe detected from {src_ip} scanning {dst_ip}",
            AlertType.R2L_ATTACK: f"Remote-to-Local attack attempt from {src_ip} to {dst_ip}:{service}",
            AlertType.U2R_ATTACK: f"User-to-Root privilege escalation detected on {dst_ip}",
            AlertType.SUSPICIOUS_ACTIVITY: f"Suspicious network activity from {src_ip} to {dst_ip}:{service}",
            AlertType.ANOMALY_DETECTED: f"Network anomaly detected between {src_ip} and {dst_ip}"
        }
        
        base_description = descriptions.get(alert_type, f"Security alert: {src_ip} -> {dst_ip}")
        return f"{base_description} (Confidence: {confidence:.1%})"
    
    def _is_rate_limited(self, alert: Dict) -> bool:
        """Check if alert should be rate limited"""
        key = f"{alert['src_ip']}_{alert['alert_type']}"
        current_time = time.time()
        
        # Clean old entries
        self.rate_limits[key] = deque([
            t for t in self.rate_limits[key] 
            if current_time - t < 300  # 5 minute window
        ], maxlen=100)
        
        # Check rate limit (max 10 alerts per 5 minutes per IP/type)
        if len(self.rate_limits[key]) >= 10:
            return True
        
        self.rate_limits[key].append(current_time)
        return False
    
    def _store_alert_in_db(self, alert: Dict):
        """Store alert in database"""
        if not self.db_conn:
            return
        
        try:
            with self.db_lock:
                cursor = self.db_conn.cursor()
                cursor.execute('''
                    INSERT INTO alerts (timestamp, alert_type, severity, src_ip, dst_ip, 
                                      service, confidence, description, raw_data, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    alert['timestamp'].isoformat(),
                    alert['alert_type'],
                    alert['severity'],
                    alert['src_ip'],
                    alert['dst_ip'],
                    alert['service'],
                    alert['confidence'],
                    alert['description'],
                    alert['raw_data'],
                    alert['status']
                ))
                self.db_conn.commit()
        except Exception as e:
            self.logger.error(f"Database storage error: {e}")
    
    def _process_alert(self, alert: Dict):
        """Process alert with notifications and response actions"""
        # Send notifications
        self._send_notifications(alert)
        
        # Execute response actions
        self._execute_response_actions(alert)
    
    def _send_notifications(self, alert: Dict):
        """Send alert notifications via various channels"""
        # Email notification
        if self.config.get('email_enabled', False):
            self._send_email_notification(alert)
        
        # Webhook notification
        if self.config.get('webhook_enabled', False):
            self._send_webhook_notification(alert)
        
        # Slack notification
        if self.config.get('slack_enabled', False):
            self._send_slack_notification(alert)
    
    def _send_email_notification(self, alert: Dict):
        """Send email notification"""
        try:
            smtp_config = self.config.get('smtp', {})
            if not smtp_config:
                return
            
            msg = MIMEMultipart()
            msg['From'] = smtp_config.get('from_email')
            msg['To'] = smtp_config.get('to_email')
            msg['Subject'] = f"🚨 Security Alert: {alert['alert_type']} - {alert['severity']}"
            
            body = f"""
Security Alert Detected

Alert ID: {alert['id']}
Timestamp: {alert['timestamp']}
Type: {alert['alert_type']}
Severity: {alert['severity']}
Source IP: {alert['src_ip']}
Destination IP: {alert['dst_ip']}
Service: {alert['service']}
Confidence: {alert['confidence']:.1%}

Description: {alert['description']}

Please investigate immediately if this is a HIGH or CRITICAL severity alert.
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(smtp_config.get('server'), smtp_config.get('port', 587))
            server.starttls()
            server.login(smtp_config.get('username'), smtp_config.get('password'))
            server.send_message(msg)
            server.quit()
            
            self.logger.info(f"📧 Email notification sent for alert {alert['id']}")
            
        except Exception as e:
            self.logger.error(f"Email notification error: {e}")
    
    def _send_webhook_notification(self, alert: Dict):
        """Send webhook notification"""
        if not REQUESTS_AVAILABLE:
            return
        
        try:
            webhook_url = self.config.get('webhook_url')
            if not webhook_url:
                return
            
            payload = {
                'alert_id': alert['id'],
                'timestamp': alert['timestamp'].isoformat(),
                'alert_type': alert['alert_type'],
                'severity': alert['severity'],
                'src_ip': alert['src_ip'],
                'dst_ip': alert['dst_ip'],
                'service': alert['service'],
                'confidence': alert['confidence'],
                'description': alert['description']
            }
            
            response = requests.post(webhook_url, json=payload, timeout=10)
            response.raise_for_status()
            
            self.logger.info(f"🔗 Webhook notification sent for alert {alert['id']}")
            
        except Exception as e:
            self.logger.error(f"Webhook notification error: {e}")
    
    def _send_slack_notification(self, alert: Dict):
        """Send Slack notification"""
        if not REQUESTS_AVAILABLE:
            return
        
        try:
            slack_webhook = self.config.get('slack_webhook')
            if not slack_webhook:
                return
            
            severity_colors = {
                AlertSeverity.LOW: "#36a64f",
                AlertSeverity.MEDIUM: "#ff9500",
                AlertSeverity.HIGH: "#ff0000",
                AlertSeverity.CRITICAL: "#8B0000"
            }
            
            payload = {
                "attachments": [{
                    "color": severity_colors.get(alert['severity'], "#36a64f"),
                    "title": f"🚨 Security Alert: {alert['alert_type']}",
                    "fields": [
                        {"title": "Severity", "value": alert['severity'], "short": True},
                        {"title": "Source IP", "value": alert['src_ip'], "short": True},
                        {"title": "Destination IP", "value": alert['dst_ip'], "short": True},
                        {"title": "Service", "value": alert['service'], "short": True},
                        {"title": "Confidence", "value": f"{alert['confidence']:.1%}", "short": True},
                        {"title": "Timestamp", "value": alert['timestamp'].strftime("%Y-%m-%d %H:%M:%S"), "short": True}
                    ],
                    "text": alert['description'],
                    "footer": "Network Intrusion Detection System",
                    "ts": int(alert['timestamp'].timestamp())
                }]
            }
            
            response = requests.post(slack_webhook, json=payload, timeout=10)
            response.raise_for_status()
            
            self.logger.info(f"💬 Slack notification sent for alert {alert['id']}")
            
        except Exception as e:
            self.logger.error(f"Slack notification error: {e}")
    
    def _execute_response_actions(self, alert: Dict):
        """Execute automated response actions"""
        if alert['severity'] in [AlertSeverity.HIGH, AlertSeverity.CRITICAL]:
            # Auto-block IP for critical/high severity alerts
            if self.config.get('auto_block_enabled', False):
                self._block_ip(alert['src_ip'], alert)
    
    def _block_ip(self, ip_address: str, alert: Dict):
        """Block IP address (placeholder for actual implementation)"""
        if ip_address in self.blocked_ips:
            return
        
        self.blocked_ips.add(ip_address)
        
        # Log the action
        self.logger.warning(f"🚫 BLOCKED IP: {ip_address} due to {alert['alert_type']}")
        
        # Here you would implement actual blocking logic:
        # - Add to firewall rules
        # - Update network ACLs
        # - Notify network administrators
        
        # Example: Add to iptables (Linux)
        # os.system(f"iptables -A INPUT -s {ip_address} -j DROP")
        
        alert['response_actions'].append({
            'action': 'IP_BLOCKED',
            'target': ip_address,
            'timestamp': datetime.now(),
            'reason': alert['alert_type']
        })
    
    def get_alerts(self, limit: int = 100, severity: str = None, 
                   alert_type: str = None, hours: int = 24) -> List[Dict]:
        """Get alerts with filtering options"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        filtered_alerts = []
        for alert in reversed(self.alerts):
            if len(filtered_alerts) >= limit:
                break
            
            if alert['timestamp'] < cutoff_time:
                continue
            
            if severity and alert['severity'] != severity:
                continue
            
            if alert_type and alert['alert_type'] != alert_type:
                continue
            
            filtered_alerts.append(alert)
        
        return filtered_alerts
    
    def get_alert_statistics(self, hours: int = 24) -> Dict:
        """Get alert statistics"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_alerts = [
            alert for alert in self.alerts 
            if alert['timestamp'] >= cutoff_time
        ]
        
        stats = {
            'total_alerts': len(recent_alerts),
            'by_severity': defaultdict(int),
            'by_type': defaultdict(int),
            'by_hour': defaultdict(int),
            'top_source_ips': defaultdict(int),
            'blocked_ips': len(self.blocked_ips)
        }
        
        for alert in recent_alerts:
            stats['by_severity'][alert['severity']] += 1
            stats['by_type'][alert['alert_type']] += 1
            stats['by_hour'][alert['timestamp'].hour] += 1
            stats['top_source_ips'][alert['src_ip']] += 1
        
        # Convert to regular dicts and sort
        stats['by_severity'] = dict(stats['by_severity'])
        stats['by_type'] = dict(stats['by_type'])
        stats['by_hour'] = dict(stats['by_hour'])
        stats['top_source_ips'] = dict(sorted(
            stats['top_source_ips'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10])
        
        return stats
    
    def acknowledge_alert(self, alert_id: str, user: str = "system"):
        """Acknowledge an alert"""
        for alert in self.alerts:
            if alert['id'] == alert_id:
                alert['status'] = 'ACKNOWLEDGED'
                alert['acknowledged_by'] = user
                alert['acknowledged_at'] = datetime.now()
                
                if self.db_conn:
                    try:
                        with self.db_lock:
                            cursor = self.db_conn.cursor()
                            cursor.execute(
                                "UPDATE alerts SET status = 'ACKNOWLEDGED' WHERE id = ?",
                                (alert_id,)
                            )
                            self.db_conn.commit()
                    except Exception as e:
                        self.logger.error(f"Database update error: {e}")
                
                self.logger.info(f"✅ Alert {alert_id} acknowledged by {user}")
                return True
        
        return False
    
    def close(self):
        """Close database connection"""
        if self.db_conn:
            self.db_conn.close()


# Example configuration
EXAMPLE_CONFIG = {
    'email_enabled': True,
    'smtp': {
        'server': 'smtp.gmail.com',
        'port': 587,
        'username': 'your-email@gmail.com',
        'password': 'your-app-password',
        'from_email': 'security@yourcompany.com',
        'to_email': 'admin@yourcompany.com'
    },
    'webhook_enabled': True,
    'webhook_url': 'https://your-webhook-endpoint.com/alerts',
    'slack_enabled': True,
    'slack_webhook': 'https://hooks.slack.com/services/YOUR/SLACK/WEBHOOK',
    'auto_block_enabled': True
}


if __name__ == "__main__":
    # Test the alert system
    alert_manager = AlertManager(EXAMPLE_CONFIG)
    
    # Create test alert
    test_alert_data = {
        'timestamp': datetime.now(),
        'src_ip': '192.168.1.100',
        'dst_ip': '10.0.0.1',
        'service': 'http',
        'confidence': 0.95,
        'features': {
            'count': 1000,
            'srv_count': 50,
            'num_failed_logins': 5
        }
    }
    
    alert = alert_manager.create_alert(test_alert_data)
    print(f"Created alert: {alert['id']}")
    
    # Get statistics
    stats = alert_manager.get_alert_statistics()
    print(f"Alert statistics: {json.dumps(stats, indent=2)}")
    
    alert_manager.close()