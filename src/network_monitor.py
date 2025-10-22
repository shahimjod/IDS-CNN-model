"""
Real-time Network Traffic Monitor for Intrusion Detection
Captures live network packets and extracts features for ML prediction
"""

import time
import threading
import queue
import logging
from datetime import datetime
from typing import Dict, List, Optional, Callable
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import json

try:
    import scapy.all as scapy
    from scapy.layers.inet import IP, TCP, UDP, ICMP
    from scapy.layers.http import HTTPRequest
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    print("⚠️ Scapy not available. Install with: pip install scapy")

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("⚠️ psutil not available. Install with: pip install psutil")

class NetworkFlowTracker:
    """Track network flows and extract features"""
    
    def __init__(self, flow_timeout: int = 120):
        self.flows = {}  # Track active flows
        self.flow_timeout = flow_timeout
        self.connection_counts = defaultdict(int)
        self.service_counts = defaultdict(int)
        self.host_counts = defaultdict(int)
        
    def get_flow_key(self, packet):
        """Generate unique flow key from packet"""
        if IP in packet:
            src_ip = packet[IP].src
            dst_ip = packet[IP].dst
            
            if TCP in packet:
                src_port = packet[TCP].sport
                dst_port = packet[TCP].dport
                protocol = 'tcp'
            elif UDP in packet:
                src_port = packet[UDP].sport
                dst_port = packet[UDP].dport
                protocol = 'udp'
            else:
                src_port = dst_port = 0
                protocol = 'icmp'
                
            # Create bidirectional flow key
            flow_key = tuple(sorted([
                (src_ip, src_port),
                (dst_ip, dst_port)
            ])) + (protocol,)
            
            return flow_key, src_ip, dst_ip, src_port, dst_port, protocol
        
        return None, None, None, None, None, None
    
    def update_flow(self, packet):
        """Update flow information with new packet"""
        flow_key, src_ip, dst_ip, src_port, dst_port, protocol = self.get_flow_key(packet)
        
        if not flow_key:
            return None
            
        current_time = time.time()
        
        # Initialize or update flow
        if flow_key not in self.flows:
            self.flows[flow_key] = {
                'start_time': current_time,
                'last_seen': current_time,
                'src_ip': src_ip,
                'dst_ip': dst_ip,
                'src_port': src_port,
                'dst_port': dst_port,
                'protocol': protocol,
                'packet_count': 0,
                'byte_count': 0,
                'src_bytes': 0,
                'dst_bytes': 0,
                'flags': set(),
                'services': set(),
                'tcp_flags': [],
                'is_established': False,
                'failed_connections': 0
            }
        
        flow = self.flows[flow_key]
        flow['last_seen'] = current_time
        flow['packet_count'] += 1
        flow['byte_count'] += len(packet)
        
        # Update protocol-specific information
        if TCP in packet:
            tcp_flags = packet[TCP].flags
            flow['tcp_flags'].append(tcp_flags)
            
            # Determine connection state
            if tcp_flags & 0x02:  # SYN
                flow['flags'].add('SYN')
            if tcp_flags & 0x10:  # ACK
                flow['flags'].add('ACK')
            if tcp_flags & 0x01:  # FIN
                flow['flags'].add('FIN')
            if tcp_flags & 0x04:  # RST
                flow['flags'].add('RST')
                
            # Check if connection is established
            if 'SYN' in flow['flags'] and 'ACK' in flow['flags']:
                flow['is_established'] = True
                
            # Determine service
            service = self.get_service_from_port(dst_port)
            flow['services'].add(service)
            
        # Update byte counts (simplified direction detection)
        if packet[IP].src == flow['src_ip']:
            flow['src_bytes'] += len(packet)
        else:
            flow['dst_bytes'] += len(packet)
            
        # Update connection counts
        self.connection_counts[dst_ip] += 1
        self.service_counts[self.get_service_from_port(dst_port)] += 1
        self.host_counts[src_ip] += 1
        
        return flow
    
    def get_service_from_port(self, port):
        """Map port number to service name"""
        service_map = {
            20: 'ftp_data', 21: 'ftp', 22: 'ssh', 23: 'telnet',
            25: 'smtp', 53: 'domain', 79: 'finger', 80: 'http',
            110: 'pop_3', 111: 'sunrpc', 119: 'nntp', 139: 'netbios_ssn',
            143: 'imap4', 443: 'https', 513: 'login', 514: 'shell',
            515: 'printer', 993: 'imaps', 995: 'pop3s'
        }
        return service_map.get(port, 'other')
    
    def extract_features(self, flow):
        """Extract NSL-KDD style features from flow"""
        current_time = time.time()
        duration = current_time - flow['start_time']
        
        # Basic features
        features = {
            'duration': duration,
            'protocol_type': flow['protocol'],
            'service': list(flow['services'])[0] if flow['services'] else 'other',
            'flag': self.get_connection_flag(flow),
            'src_bytes': flow['src_bytes'],
            'dst_bytes': flow['dst_bytes'],
            'land': 1 if flow['src_ip'] == flow['dst_ip'] else 0,
            'wrong_fragment': 0,  # Would need deep packet inspection
            'urgent': 0,  # Would need TCP urgent pointer analysis
            'hot': self.count_hot_indicators(flow),
            'num_failed_logins': 0,  # Would need application layer analysis
            'logged_in': 1 if flow['is_established'] else 0,
            'num_compromised': 0,  # Would need content analysis
            'root_shell': 0,  # Would need content analysis
            'su_attempted': 0,  # Would need content analysis
            'num_root': 0,  # Would need content analysis
            'num_file_creations': 0,  # Would need content analysis
            'num_shells': 0,  # Would need content analysis
            'num_access_files': 0,  # Would need content analysis
            'num_outbound_cmds': 0,  # Would need content analysis
            'is_host_login': 0,  # Would need content analysis
            'is_guest_login': 0,  # Would need content analysis
        }
        
        # Traffic features (last 2 seconds)
        recent_connections = self.get_recent_connections(flow['dst_ip'], 2)
        features.update({
            'count': len(recent_connections),
            'srv_count': self.service_counts.get(features['service'], 0),
            'serror_rate': self.calculate_error_rate(recent_connections, 'serror'),
            'srv_serror_rate': self.calculate_service_error_rate(features['service'], 'serror'),
            'rerror_rate': self.calculate_error_rate(recent_connections, 'rerror'),
            'srv_rerror_rate': self.calculate_service_error_rate(features['service'], 'rerror'),
            'same_srv_rate': self.calculate_same_service_rate(recent_connections, features['service']),
            'diff_srv_rate': self.calculate_diff_service_rate(recent_connections, features['service']),
            'srv_diff_host_rate': self.calculate_srv_diff_host_rate(features['service']),
        })
        
        # Host features (last 100 connections)
        host_connections = self.get_recent_host_connections(flow['dst_ip'], 100)
        features.update({
            'dst_host_count': len(host_connections),
            'dst_host_srv_count': self.count_host_services(host_connections, features['service']),
            'dst_host_same_srv_rate': self.calculate_host_same_srv_rate(host_connections, features['service']),
            'dst_host_diff_srv_rate': self.calculate_host_diff_srv_rate(host_connections, features['service']),
            'dst_host_same_src_port_rate': self.calculate_same_src_port_rate(host_connections, flow['src_port']),
            'dst_host_srv_diff_host_rate': self.calculate_srv_diff_host_rate_for_host(host_connections, features['service']),
            'dst_host_serror_rate': self.calculate_host_error_rate(host_connections, 'serror'),
            'dst_host_srv_serror_rate': self.calculate_host_srv_error_rate(host_connections, features['service'], 'serror'),
            'dst_host_rerror_rate': self.calculate_host_error_rate(host_connections, 'rerror'),
            'dst_host_srv_rerror_rate': self.calculate_host_srv_error_rate(host_connections, features['service'], 'rerror'),
        })
        
        return features
    
    def get_connection_flag(self, flow):
        """Determine connection flag based on TCP flags"""
        flags = flow['flags']
        if 'SYN' in flags and 'ACK' in flags and 'FIN' in flags:
            return 'SF'  # Normal connection
        elif 'SYN' in flags and 'RST' in flags:
            return 'RSTR'  # Connection reset
        elif 'SYN' in flags and not 'ACK' in flags:
            return 'S0'  # Connection attempt
        elif 'RST' in flags:
            return 'REJ'  # Connection rejected
        else:
            return 'OTH'  # Other
    
    def count_hot_indicators(self, flow):
        """Count hot indicators (simplified)"""
        hot_count = 0
        # Check for suspicious ports
        suspicious_ports = [23, 513, 514, 515]  # telnet, login, shell, printer
        if flow['dst_port'] in suspicious_ports:
            hot_count += 1
        return hot_count
    
    def get_recent_connections(self, dst_ip, time_window):
        """Get recent connections to destination IP"""
        current_time = time.time()
        recent = []
        for flow in self.flows.values():
            if (flow['dst_ip'] == dst_ip and 
                current_time - flow['last_seen'] <= time_window):
                recent.append(flow)
        return recent
    
    def get_recent_host_connections(self, dst_ip, count_limit):
        """Get recent connections to destination host"""
        connections = []
        for flow in self.flows.values():
            if flow['dst_ip'] == dst_ip:
                connections.append(flow)
        return sorted(connections, key=lambda x: x['last_seen'])[-count_limit:]
    
    def calculate_error_rate(self, connections, error_type):
        """Calculate error rate for connections"""
        if not connections:
            return 0.0
        error_count = sum(1 for conn in connections if error_type in conn.get('errors', []))
        return error_count / len(connections)
    
    def calculate_service_error_rate(self, service, error_type):
        """Calculate error rate for specific service"""
        service_connections = [flow for flow in self.flows.values() 
                             if service in flow.get('services', [])]
        return self.calculate_error_rate(service_connections, error_type)
    
    def calculate_same_service_rate(self, connections, service):
        """Calculate rate of connections to same service"""
        if not connections:
            return 0.0
        same_service = sum(1 for conn in connections if service in conn.get('services', []))
        return same_service / len(connections)
    
    def calculate_diff_service_rate(self, connections, service):
        """Calculate rate of connections to different services"""
        return 1.0 - self.calculate_same_service_rate(connections, service)
    
    def calculate_srv_diff_host_rate(self, service):
        """Calculate rate of different hosts for service"""
        service_flows = [flow for flow in self.flows.values() 
                        if service in flow.get('services', [])]
        if not service_flows:
            return 0.0
        unique_hosts = len(set(flow['dst_ip'] for flow in service_flows))
        return unique_hosts / len(service_flows) if service_flows else 0.0
    
    def count_host_services(self, connections, service):
        """Count connections to host with specific service"""
        return sum(1 for conn in connections if service in conn.get('services', []))
    
    def calculate_host_same_srv_rate(self, connections, service):
        """Calculate same service rate for host"""
        return self.calculate_same_service_rate(connections, service)
    
    def calculate_host_diff_srv_rate(self, connections, service):
        """Calculate different service rate for host"""
        return 1.0 - self.calculate_host_same_srv_rate(connections, service)
    
    def calculate_same_src_port_rate(self, connections, src_port):
        """Calculate rate of connections from same source port"""
        if not connections:
            return 0.0
        same_port = sum(1 for conn in connections if conn['src_port'] == src_port)
        return same_port / len(connections)
    
    def calculate_srv_diff_host_rate_for_host(self, connections, service):
        """Calculate service different host rate for specific host"""
        service_connections = [conn for conn in connections 
                             if service in conn.get('services', [])]
        if not service_connections:
            return 0.0
        unique_src_hosts = len(set(conn['src_ip'] for conn in service_connections))
        return unique_src_hosts / len(service_connections)
    
    def calculate_host_error_rate(self, connections, error_type):
        """Calculate error rate for host connections"""
        return self.calculate_error_rate(connections, error_type)
    
    def calculate_host_srv_error_rate(self, connections, service, error_type):
        """Calculate service-specific error rate for host"""
        service_connections = [conn for conn in connections 
                             if service in conn.get('services', [])]
        return self.calculate_error_rate(service_connections, error_type)
    
    def cleanup_old_flows(self):
        """Remove old flows to prevent memory buildup"""
        current_time = time.time()
        old_flows = [key for key, flow in self.flows.items() 
                    if current_time - flow['last_seen'] > self.flow_timeout]
        for key in old_flows:
            del self.flows[key]


class RealTimeNetworkMonitor:
    """Real-time network monitoring system"""
    
    def __init__(self, interface: str = None, model_predictor: Callable = None):
        self.interface = interface
        self.model_predictor = model_predictor
        self.flow_tracker = NetworkFlowTracker()
        self.packet_queue = queue.Queue(maxsize=10000)
        self.feature_queue = queue.Queue(maxsize=1000)
        self.alert_queue = queue.Queue(maxsize=100)
        
        self.is_monitoring = False
        self.packet_count = 0
        self.alert_count = 0
        self.start_time = time.time()
        
        # Statistics
        self.stats = {
            'packets_processed': 0,
            'flows_tracked': 0,
            'alerts_generated': 0,
            'last_alert_time': None,
            'attack_types_detected': defaultdict(int)
        }
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def start_monitoring(self):
        """Start real-time network monitoring"""
        if not SCAPY_AVAILABLE:
            raise RuntimeError("Scapy is required for network monitoring")
            
        self.is_monitoring = True
        self.start_time = time.time()
        
        # Start packet capture thread
        capture_thread = threading.Thread(target=self._packet_capture_worker)
        capture_thread.daemon = True
        capture_thread.start()
        
        # Start feature extraction thread
        feature_thread = threading.Thread(target=self._feature_extraction_worker)
        feature_thread.daemon = True
        feature_thread.start()
        
        # Start prediction thread
        prediction_thread = threading.Thread(target=self._prediction_worker)
        prediction_thread.daemon = True
        prediction_thread.start()
        
        # Start cleanup thread
        cleanup_thread = threading.Thread(target=self._cleanup_worker)
        cleanup_thread.daemon = True
        cleanup_thread.start()
        
        self.logger.info(f"🚀 Started real-time network monitoring on interface: {self.interface or 'default'}")
    
    def stop_monitoring(self):
        """Stop network monitoring"""
        self.is_monitoring = False
        self.logger.info("🛑 Stopped network monitoring")
    
    def _packet_capture_worker(self):
        """Worker thread for packet capture"""
        def packet_handler(packet):
            if self.is_monitoring:
                try:
                    self.packet_queue.put(packet, timeout=0.1)
                    self.packet_count += 1
                except queue.Full:
                    pass  # Drop packet if queue is full
        
        try:
            scapy.sniff(
                iface=self.interface,
                prn=packet_handler,
                store=False,
                stop_filter=lambda x: not self.is_monitoring
            )
        except Exception as e:
            self.logger.error(f"Packet capture error: {e}")
    
    def _feature_extraction_worker(self):
        """Worker thread for feature extraction"""
        while self.is_monitoring:
            try:
                packet = self.packet_queue.get(timeout=1.0)
                
                # Update flow tracker
                flow = self.flow_tracker.update_flow(packet)
                
                if flow:
                    # Extract features
                    features = self.flow_tracker.extract_features(flow)
                    
                    # Add to feature queue
                    feature_data = {
                        'timestamp': datetime.now(),
                        'flow_key': str(flow),
                        'features': features,
                        'src_ip': flow['src_ip'],
                        'dst_ip': flow['dst_ip'],
                        'service': features['service']
                    }
                    
                    try:
                        self.feature_queue.put(feature_data, timeout=0.1)
                        self.stats['packets_processed'] += 1
                    except queue.Full:
                        pass  # Drop if queue is full
                        
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Feature extraction error: {e}")
    
    def _prediction_worker(self):
        """Worker thread for ML prediction"""
        while self.is_monitoring:
            try:
                feature_data = self.feature_queue.get(timeout=1.0)
                
                if self.model_predictor:
                    # Prepare features for prediction
                    features_array = self._prepare_features_for_prediction(feature_data['features'])
                    
                    # Make prediction
                    prediction, confidence = self.model_predictor(features_array)
                    
                    # Check for attack
                    if prediction == 1:  # Attack detected
                        alert = {
                            'timestamp': feature_data['timestamp'],
                            'src_ip': feature_data['src_ip'],
                            'dst_ip': feature_data['dst_ip'],
                            'service': feature_data['service'],
                            'confidence': confidence,
                            'features': feature_data['features'],
                            'attack_type': 'unknown'  # Could be enhanced with multi-class prediction
                        }
                        
                        try:
                            self.alert_queue.put(alert, timeout=0.1)
                            self.stats['alerts_generated'] += 1
                            self.stats['last_alert_time'] = datetime.now()
                            self.logger.warning(f"🚨 ATTACK DETECTED: {feature_data['src_ip']} -> {feature_data['dst_ip']} (Confidence: {confidence:.2%})")
                        except queue.Full:
                            pass  # Drop alert if queue is full
                            
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Prediction error: {e}")
    
    def _cleanup_worker(self):
        """Worker thread for periodic cleanup"""
        while self.is_monitoring:
            try:
                time.sleep(60)  # Cleanup every minute
                self.flow_tracker.cleanup_old_flows()
                self.stats['flows_tracked'] = len(self.flow_tracker.flows)
            except Exception as e:
                self.logger.error(f"Cleanup error: {e}")
    
    def _prepare_features_for_prediction(self, features):
        """Convert features dict to array format for ML model"""
        # Define feature order (same as training data)
        feature_order = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
            'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
            'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
        ]
        
        # Encode categorical features
        protocol_map = {'tcp': 0, 'udp': 1, 'icmp': 2}
        service_map = {'http': 0, 'ftp': 1, 'smtp': 2, 'telnet': 3, 'ssh': 4, 'other': 5}
        flag_map = {'SF': 0, 'S0': 1, 'REJ': 2, 'RSTR': 3, 'OTH': 4}
        
        # Convert features to array
        feature_array = []
        for feature_name in feature_order:
            value = features.get(feature_name, 0)
            
            # Encode categorical features
            if feature_name == 'protocol_type':
                value = protocol_map.get(value, 2)
            elif feature_name == 'service':
                value = service_map.get(value, 5)
            elif feature_name == 'flag':
                value = flag_map.get(value, 4)
                
            feature_array.append(float(value))
        
        return np.array([feature_array])  # Return as 2D array for prediction
    
    def get_recent_alerts(self, count: int = 10) -> List[Dict]:
        """Get recent alerts"""
        alerts = []
        temp_queue = queue.Queue()
        
        # Extract alerts from queue
        while not self.alert_queue.empty() and len(alerts) < count:
            try:
                alert = self.alert_queue.get_nowait()
                alerts.append(alert)
                temp_queue.put(alert)  # Keep for re-queuing
            except queue.Empty:
                break
        
        # Re-queue alerts
        while not temp_queue.empty():
            try:
                self.alert_queue.put(temp_queue.get_nowait())
            except queue.Full:
                break
        
        return sorted(alerts, key=lambda x: x['timestamp'], reverse=True)
    
    def get_statistics(self) -> Dict:
        """Get monitoring statistics"""
        current_time = time.time()
        uptime = current_time - self.start_time
        
        stats = self.stats.copy()
        stats.update({
            'uptime_seconds': uptime,
            'packets_per_second': self.stats['packets_processed'] / uptime if uptime > 0 else 0,
            'is_monitoring': self.is_monitoring,
            'queue_sizes': {
                'packets': self.packet_queue.qsize(),
                'features': self.feature_queue.qsize(),
                'alerts': self.alert_queue.qsize()
            }
        })
        
        return stats


# Example usage and testing
if __name__ == "__main__":
    def dummy_predictor(features):
        """Dummy predictor for testing"""
        # Simple rule-based detection for testing
        if features[0][4] > 10000 or features[0][5] > 10000:  # High byte counts
            return 1, 0.8  # Attack with 80% confidence
        return 0, 0.2  # Normal with 20% confidence
    
    # Create monitor
    monitor = RealTimeNetworkMonitor(model_predictor=dummy_predictor)
    
    try:
        # Start monitoring
        monitor.start_monitoring()
        
        # Monitor for 30 seconds
        time.sleep(30)
        
        # Print statistics
        stats = monitor.get_statistics()
        print(f"Statistics: {json.dumps(stats, indent=2, default=str)}")
        
        # Print recent alerts
        alerts = monitor.get_recent_alerts()
        print(f"Recent alerts: {len(alerts)}")
        for alert in alerts:
            print(f"  {alert['timestamp']}: {alert['src_ip']} -> {alert['dst_ip']} ({alert['confidence']:.2%})")
            
    finally:
        monitor.stop_monitoring()