"""
Real-time Dashboard Integration for Network Intrusion Detection
Provides live monitoring interface with real-time updates
"""

import streamlit as st
import time
import threading
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.network_monitor import RealTimeNetworkMonitor
from src.alert_system import AlertManager, AlertSeverity, AlertType

class RealTimeDashboard:
    """Real-time monitoring dashboard"""
    
    def __init__(self):
        self.monitor = None
        self.alert_manager = None
        self.is_monitoring = False
        
        # Initialize session state
        if 'monitoring_active' not in st.session_state:
            st.session_state.monitoring_active = False
        if 'alerts_data' not in st.session_state:
            st.session_state.alerts_data = []
        if 'network_stats' not in st.session_state:
            st.session_state.network_stats = {}
    
    def show_realtime_monitoring_page(self):
        """Display real-time monitoring dashboard"""
        st.header("🔴 Real-Time Network Monitoring")
        
        # Control panel
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown("### 🎛️ Monitoring Controls")
            
        with col2:
            if st.button("🚀 Start Monitoring", disabled=st.session_state.monitoring_active):
                self._start_monitoring()
                
        with col3:
            if st.button("🛑 Stop Monitoring", disabled=not st.session_state.monitoring_active):
                self._stop_monitoring()
        
        # Status indicator
        if st.session_state.monitoring_active:
            st.success("🟢 **MONITORING ACTIVE** - Real-time threat detection enabled")
        else:
            st.info("🔴 **MONITORING INACTIVE** - Click 'Start Monitoring' to begin")
        
        # Configuration section
        with st.expander("⚙️ Monitoring Configuration"):
            self._show_configuration_panel()
        
        # Real-time metrics
        if st.session_state.monitoring_active:
            self._show_realtime_metrics()
        
        # Alert dashboard
        self._show_alert_dashboard()
        
        # Network statistics
        self._show_network_statistics()
        
        # Auto-refresh
        if st.session_state.monitoring_active:
            time.sleep(2)
            st.rerun()
    
    def _show_configuration_panel(self):
        """Show monitoring configuration options"""
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Network Interface**")
            interface = st.selectbox(
                "Select network interface:",
                ["auto", "eth0", "wlan0", "lo"],
                help="Network interface to monitor (auto = default)"
            )
            
            st.markdown("**Alert Thresholds**")
            confidence_threshold = st.slider(
                "Confidence threshold for alerts:",
                0.0, 1.0, 0.7, 0.05,
                help="Minimum confidence level to trigger alerts"
            )
            
        with col2:
            st.markdown("**Notification Settings**")
            email_alerts = st.checkbox("Enable email alerts", value=False)
            slack_alerts = st.checkbox("Enable Slack notifications", value=False)
            auto_block = st.checkbox("Auto-block suspicious IPs", value=False)
            
            st.markdown("**Monitoring Parameters**")
            packet_buffer = st.number_input(
                "Packet buffer size:",
                1000, 50000, 10000,
                help="Number of packets to buffer for analysis"
            )
        
        # Store configuration
        st.session_state.monitor_config = {
            'interface': interface if interface != "auto" else None,
            'confidence_threshold': confidence_threshold,
            'email_alerts': email_alerts,
            'slack_alerts': slack_alerts,
            'auto_block': auto_block,
            'packet_buffer': packet_buffer
        }
    
    def _start_monitoring(self):
        """Start real-time monitoring"""
        try:
            # Initialize alert manager
            alert_config = {
                'email_enabled': st.session_state.monitor_config.get('email_alerts', False),
                'slack_enabled': st.session_state.monitor_config.get('slack_alerts', False),
                'auto_block_enabled': st.session_state.monitor_config.get('auto_block', False)
            }
            
            self.alert_manager = AlertManager(alert_config)
            
            # Create model predictor
            def model_predictor(features):
                """Use trained model for prediction"""
                if 'cnn_model' in st.session_state:
                    try:
                        prediction = st.session_state.cnn_model.predict(features, verbose=0)
                        confidence = float(prediction[0][0])
                        return (1 if confidence > st.session_state.monitor_config['confidence_threshold'] else 0), confidence
                    except:
                        pass
                
                # Fallback rule-based detection
                return self._rule_based_detection(features)
            
            # Initialize network monitor
            interface = st.session_state.monitor_config.get('interface')
            self.monitor = RealTimeNetworkMonitor(
                interface=interface,
                model_predictor=model_predictor
            )
            
            # Start monitoring
            self.monitor.start_monitoring()
            st.session_state.monitoring_active = True
            
            st.success("✅ Real-time monitoring started successfully!")
            
        except Exception as e:
            st.error(f"❌ Failed to start monitoring: {str(e)}")
            st.info("💡 Note: Real-time monitoring requires administrator privileges and may not work in all environments.")
    
    def _stop_monitoring(self):
        """Stop real-time monitoring"""
        try:
            if self.monitor:
                self.monitor.stop_monitoring()
            
            st.session_state.monitoring_active = False
            st.success("✅ Monitoring stopped successfully!")
            
        except Exception as e:
            st.error(f"❌ Failed to stop monitoring: {str(e)}")
    
    def _rule_based_detection(self, features):
        """Simple rule-based detection as fallback"""
        try:
            # Extract key features
            src_bytes = features[0][4] if len(features[0]) > 4 else 0
            dst_bytes = features[0][5] if len(features[0]) > 5 else 0
            count = features[0][22] if len(features[0]) > 22 else 0
            
            # Simple rules
            if count > 100:  # High connection count
                return 1, 0.8
            if src_bytes > 50000 or dst_bytes > 50000:  # High byte transfer
                return 1, 0.7
            if src_bytes == 0 and dst_bytes == 0 and count > 10:  # Potential scan
                return 1, 0.6
                
            return 0, 0.2
            
        except:
            return 0, 0.1
    
    def _show_realtime_metrics(self):
        """Display real-time monitoring metrics"""
        st.markdown("---")
        st.subheader("📊 Real-Time Metrics")
        
        # Get current statistics
        if self.monitor:
            stats = self.monitor.get_statistics()
            st.session_state.network_stats = stats
        else:
            stats = st.session_state.network_stats
        
        # Metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "Packets/sec",
                f"{stats.get('packets_per_second', 0):.1f}",
                delta=None
            )
        
        with col2:
            st.metric(
                "Active Flows",
                stats.get('flows_tracked', 0),
                delta=None
            )
        
        with col3:
            st.metric(
                "Total Alerts",
                stats.get('alerts_generated', 0),
                delta=None
            )
        
        with col4:
            uptime = stats.get('uptime_seconds', 0)
            uptime_str = f"{int(uptime//3600):02d}:{int((uptime%3600)//60):02d}:{int(uptime%60):02d}"
            st.metric(
                "Uptime",
                uptime_str,
                delta=None
            )
        
        with col5:
            queue_sizes = stats.get('queue_sizes', {})
            total_queue = sum(queue_sizes.values())
            st.metric(
                "Queue Size",
                total_queue,
                delta=None
            )
        
        # Real-time charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Packet rate chart (simulated)
            self._show_packet_rate_chart()
        
        with col2:
            # Alert frequency chart
            self._show_alert_frequency_chart()
    
    def _show_packet_rate_chart(self):
        """Show real-time packet rate chart"""
        st.markdown("#### 📈 Packet Rate (Last 60 seconds)")
        
        # Generate simulated data for demonstration
        current_time = datetime.now()
        times = [current_time - timedelta(seconds=i) for i in range(60, 0, -1)]
        
        # Simulate packet rates
        np.random.seed(int(time.time()) % 1000)
        base_rate = 50 + np.random.normal(0, 10)
        rates = [max(0, base_rate + np.random.normal(0, 15)) for _ in times]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times,
            y=rates,
            mode='lines+markers',
            name='Packets/sec',
            line=dict(color='#1f77b4', width=2),
            fill='tonexty'
        ))
        
        fig.update_layout(
            title="Real-time Packet Rate",
            xaxis_title="Time",
            yaxis_title="Packets/sec",
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_alert_frequency_chart(self):
        """Show alert frequency chart"""
        st.markdown("#### 🚨 Alert Frequency (Last 24 hours)")
        
        # Generate simulated alert data
        current_time = datetime.now()
        hours = [(current_time - timedelta(hours=i)).hour for i in range(24, 0, -1)]
        
        # Simulate alert counts
        np.random.seed(42)
        alert_counts = [max(0, int(np.random.poisson(2))) for _ in hours]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=hours,
            y=alert_counts,
            name='Alerts',
            marker_color='red',
            opacity=0.7
        ))
        
        fig.update_layout(
            title="Alerts by Hour",
            xaxis_title="Hour of Day",
            yaxis_title="Alert Count",
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_alert_dashboard(self):
        """Display alert dashboard"""
        st.markdown("---")
        st.subheader("🚨 Security Alerts")
        
        # Alert summary
        if self.alert_manager:
            alert_stats = self.alert_manager.get_alert_statistics()
            recent_alerts = self.alert_manager.get_alerts(limit=10)
        else:
            # Simulated data for demonstration
            alert_stats = self._generate_sample_alert_stats()
            recent_alerts = self._generate_sample_alerts()
        
        # Alert statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Alerts (24h)", alert_stats.get('total_alerts', 0))
        
        with col2:
            critical_count = alert_stats.get('by_severity', {}).get(AlertSeverity.CRITICAL, 0)
            st.metric("Critical Alerts", critical_count, delta="🔴" if critical_count > 0 else None)
        
        with col3:
            high_count = alert_stats.get('by_severity', {}).get(AlertSeverity.HIGH, 0)
            st.metric("High Severity", high_count, delta="🟠" if high_count > 0 else None)
        
        with col4:
            blocked_ips = alert_stats.get('blocked_ips', 0)
            st.metric("Blocked IPs", blocked_ips)
        
        # Alert severity distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Alert Severity Distribution")
            severity_data = alert_stats.get('by_severity', {})
            if severity_data:
                fig = px.pie(
                    values=list(severity_data.values()),
                    names=list(severity_data.keys()),
                    color_discrete_map={
                        AlertSeverity.CRITICAL: '#8B0000',
                        AlertSeverity.HIGH: '#FF0000',
                        AlertSeverity.MEDIUM: '#FF9500',
                        AlertSeverity.LOW: '#36a64f'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No alerts to display")
        
        with col2:
            st.markdown("#### 🎯 Attack Types")
            attack_data = alert_stats.get('by_type', {})
            if attack_data:
                fig = px.bar(
                    x=list(attack_data.values()),
                    y=list(attack_data.keys()),
                    orientation='h',
                    color=list(attack_data.values()),
                    color_continuous_scale='Reds'
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No attack data to display")
        
        # Recent alerts table
        st.markdown("#### 📋 Recent Alerts")
        if recent_alerts:
            alert_df = pd.DataFrame([
                {
                    'Timestamp': alert['timestamp'].strftime('%H:%M:%S'),
                    'Type': alert['alert_type'],
                    'Severity': alert['severity'],
                    'Source IP': alert['src_ip'],
                    'Destination IP': alert['dst_ip'],
                    'Service': alert['service'],
                    'Confidence': f"{alert['confidence']:.1%}",
                    'Status': alert['status']
                }
                for alert in recent_alerts[:10]
            ])
            
            # Color code by severity
            def highlight_severity(row):
                colors = {
                    AlertSeverity.CRITICAL: 'background-color: #ffebee',
                    AlertSeverity.HIGH: 'background-color: #fff3e0',
                    AlertSeverity.MEDIUM: 'background-color: #f3e5f5',
                    AlertSeverity.LOW: 'background-color: #e8f5e8'
                }
                return [colors.get(row['Severity'], '')] * len(row)
            
            styled_df = alert_df.style.apply(highlight_severity, axis=1)
            st.dataframe(styled_df, use_container_width=True)
        else:
            st.info("No recent alerts")
    
    def _show_network_statistics(self):
        """Display network statistics"""
        st.markdown("---")
        st.subheader("🌐 Network Statistics")
        
        # Top source IPs
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔍 Top Source IPs")
            if self.alert_manager:
                stats = self.alert_manager.get_alert_statistics()
                top_ips = stats.get('top_source_ips', {})
            else:
                # Sample data
                top_ips = {
                    '192.168.1.100': 15,
                    '10.0.0.50': 8,
                    '172.16.0.25': 5,
                    '192.168.1.200': 3,
                    '10.0.0.100': 2
                }
            
            if top_ips:
                ip_df = pd.DataFrame([
                    {'IP Address': ip, 'Alert Count': count}
                    for ip, count in top_ips.items()
                ])
                st.dataframe(ip_df, use_container_width=True)
            else:
                st.info("No IP statistics available")
        
        with col2:
            st.markdown("#### 📊 Protocol Distribution")
            # Sample protocol distribution
            protocol_data = {'TCP': 65, 'UDP': 25, 'ICMP': 10}
            
            fig = px.pie(
                values=list(protocol_data.values()),
                names=list(protocol_data.keys()),
                title="Network Protocol Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def _generate_sample_alert_stats(self):
        """Generate sample alert statistics for demonstration"""
        return {
            'total_alerts': 25,
            'by_severity': {
                AlertSeverity.CRITICAL: 2,
                AlertSeverity.HIGH: 5,
                AlertSeverity.MEDIUM: 10,
                AlertSeverity.LOW: 8
            },
            'by_type': {
                AlertType.DOS_ATTACK: 8,
                AlertType.PROBE_ATTACK: 6,
                AlertType.R2L_ATTACK: 4,
                AlertType.SUSPICIOUS_ACTIVITY: 7
            },
            'blocked_ips': 3,
            'top_source_ips': {
                '192.168.1.100': 8,
                '10.0.0.50': 5,
                '172.16.0.25': 3
            }
        }
    
    def _generate_sample_alerts(self):
        """Generate sample alerts for demonstration"""
        sample_alerts = []
        current_time = datetime.now()
        
        for i in range(10):
            alert = {
                'id': f'alert_{i}',
                'timestamp': current_time - timedelta(minutes=i*5),
                'alert_type': np.random.choice([
                    AlertType.DOS_ATTACK,
                    AlertType.PROBE_ATTACK,
                    AlertType.R2L_ATTACK,
                    AlertType.SUSPICIOUS_ACTIVITY
                ]),
                'severity': np.random.choice([
                    AlertSeverity.LOW,
                    AlertSeverity.MEDIUM,
                    AlertSeverity.HIGH,
                    AlertSeverity.CRITICAL
                ], p=[0.4, 0.3, 0.2, 0.1]),
                'src_ip': f'192.168.1.{100 + i}',
                'dst_ip': f'10.0.0.{10 + i}',
                'service': np.random.choice(['http', 'ssh', 'ftp', 'telnet']),
                'confidence': np.random.uniform(0.6, 0.95),
                'status': 'ACTIVE'
            }
            sample_alerts.append(alert)
        
        return sample_alerts


def show_realtime_monitoring_page():
    """Main function to display real-time monitoring page"""
    dashboard = RealTimeDashboard()
    dashboard.show_realtime_monitoring_page()


if __name__ == "__main__":
    # For testing
    show_realtime_monitoring_page()