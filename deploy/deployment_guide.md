# Deployment Guide

## Overview

This guide provides comprehensive instructions for deploying the CNN-based Network Intrusion Detection System in production environments.

## Deployment Options

### 1. Docker Deployment (Recommended)

#### Prerequisites
- Docker 20.10+
- Docker Compose 2.0+
- 8GB+ RAM
- 4+ CPU cores
- 10GB+ storage

#### Quick Start
```bash
# Clone repository
git clone <repository-url>
cd cnn-intrusion-detection

# Prepare data
mkdir -p data
# Copy NSL-KDD dataset files to data/ directory

# Build and start services
cd deploy
docker-compose up -d

# Check status
docker-compose ps
docker-compose logs cnn-ids
```

#### Access Points
- Main Application: https://localhost (or http://localhost:8501)
- Monitoring: http://localhost:9090 (Prometheus)
- Dashboards: http://localhost:3000 (Grafana)

### 2. Kubernetes Deployment

#### Prerequisites
- Kubernetes 1.20+
- kubectl configured
- Helm 3.0+ (optional)

#### Deployment Steps
```bash
# Create namespace
kubectl create namespace cnn-ids

# Deploy application
kubectl apply -f k8s/ -n cnn-ids

# Check deployment
kubectl get pods -n cnn-ids
kubectl get services -n cnn-ids
```

### 3. Cloud Deployment

#### AWS ECS
```bash
# Build and push image
docker build -t cnn-ids:latest -f deploy/Dockerfile .
docker tag cnn-ids:latest <account>.dkr.ecr.<region>.amazonaws.com/cnn-ids:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/cnn-ids:latest

# Deploy using ECS task definition
aws ecs create-service --cluster cnn-ids-cluster --service-name cnn-ids --task-definition cnn-ids:1
```

#### Google Cloud Run
```bash
# Build and deploy
gcloud builds submit --tag gcr.io/<project>/cnn-ids
gcloud run deploy cnn-ids --image gcr.io/<project>/cnn-ids --platform managed --region us-central1
```

#### Azure Container Instances
```bash
# Create resource group
az group create --name cnn-ids-rg --location eastus

# Deploy container
az container create --resource-group cnn-ids-rg --name cnn-ids --image <registry>/cnn-ids:latest --ports 8501
```

## Configuration

### Environment Variables
```bash
# Required
ENVIRONMENT=production
PYTHONPATH=/app

# Optional
TF_CPP_MIN_LOG_LEVEL=2
CUDA_VISIBLE_DEVICES=""
LOG_LEVEL=INFO
```

### Configuration Files
- `configs/production.yaml` - Production settings
- `configs/development.yaml` - Development settings
- `configs/testing.yaml` - Testing settings

### Custom Configuration
```yaml
# custom-config.yaml
data:
  train_file: "/custom/path/KDDTrain+.txt"
  test_file: "/custom/path/KDDTest+.txt"

cnn:
  batch_size: 256
  learning_rate: 0.0005

system:
  log_level: "DEBUG"
```

## Security

### SSL/TLS Configuration
```bash
# Generate self-signed certificate (development)
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout deploy/ssl/key.pem \
  -out deploy/ssl/cert.pem

# For production, use certificates from CA
```

### Authentication Setup
```yaml
# In production config
dashboard:
  enable_authentication: true
  auth_provider: "oauth2"  # or "ldap", "basic"
  session_timeout: 3600
```

### Network Security
- Use firewall rules to restrict access
- Enable VPN for internal access
- Implement rate limiting
- Use HTTPS only

## Monitoring and Logging

### Application Monitoring
- Health checks: `/health` endpoint
- Metrics: Prometheus format at `/metrics`
- Logs: Structured JSON logging

### System Monitoring
```yaml
# Monitoring configuration
monitoring:
  track_memory_usage: true
  track_cpu_usage: true
  alert_on_drift: true
  health_check_interval: 300
```

### Log Management
```yaml
# Logging configuration
system:
  log_level: "INFO"
  log_file: "/app/logs/cnn_ids.log"
  log_rotation: "10 MB"
  log_retention: "30 days"
```

## Performance Optimization

### Resource Allocation
```yaml
# Docker Compose
deploy:
  resources:
    limits:
      memory: 8G
      cpus: '4.0'
    reservations:
      memory: 4G
      cpus: '2.0'
```

### Caching Configuration
```yaml
# Redis caching
performance:
  enable_caching: true
  cache_size_limit: "2GB"
  cache_ttl: 3600
```

### GPU Support
```yaml
# For GPU deployment
cnn:
  use_gpu: true
system:
  gpu_memory_growth: true
```

## Backup and Recovery

### Automated Backups
```bash
# Model backup script
#!/bin/bash
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf /backups/models_$DATE.tar.gz /app/models/
find /backups -name "models_*.tar.gz" -mtime +30 -delete
```

### Recovery Procedures
```bash
# Restore from backup
tar -xzf /backups/models_20231201_120000.tar.gz -C /

# Restart services
docker-compose restart cnn-ids
```

## Scaling

### Horizontal Scaling
```yaml
# Docker Compose scaling
version: '3.8'
services:
  cnn-ids:
    deploy:
      replicas: 3
      update_config:
        parallelism: 1
        delay: 10s
```

### Load Balancing
```nginx
# Nginx upstream
upstream cnn_ids_app {
    server cnn-ids-1:8501;
    server cnn-ids-2:8501;
    server cnn-ids-3:8501;
}
```

## Troubleshooting

### Common Issues

#### Memory Issues
```bash
# Check memory usage
docker stats cnn-ids-app

# Increase memory limit
docker-compose up -d --scale cnn-ids=1 --memory=16g
```

#### Performance Issues
```bash
# Check CPU usage
top -p $(docker inspect -f '{{.State.Pid}}' cnn-ids-app)

# Enable GPU
docker run --gpus all cnn-ids:latest
```

#### Network Issues
```bash
# Check connectivity
docker exec cnn-ids-app curl -f http://localhost:8501/health

# Check logs
docker-compose logs cnn-ids
```

### Debug Mode
```bash
# Enable debug logging
docker-compose -f docker-compose.yml -f docker-compose.debug.yml up -d
```

## Maintenance

### Updates
```bash
# Update application
git pull origin main
docker-compose build cnn-ids
docker-compose up -d cnn-ids

# Update dependencies
pip install -r requirements.txt --upgrade
```

### Health Checks
```bash
# Manual health check
curl -f http://localhost:8501/_stcore/health

# Automated monitoring
*/5 * * * * curl -f http://localhost:8501/health || echo "Service down" | mail admin@company.com
```

### Performance Monitoring
```bash
# Check system metrics
docker exec cnn-ids-app python -c "
import psutil
print(f'CPU: {psutil.cpu_percent()}%')
print(f'Memory: {psutil.virtual_memory().percent}%')
"
```

## Security Checklist

- [ ] SSL/TLS certificates configured
- [ ] Authentication enabled
- [ ] Firewall rules configured
- [ ] Regular security updates
- [ ] Access logs monitored
- [ ] Sensitive data encrypted
- [ ] Network segmentation implemented
- [ ] Backup encryption enabled

## Production Checklist

- [ ] Configuration reviewed and tested
- [ ] SSL certificates installed
- [ ] Monitoring configured
- [ ] Backup procedures tested
- [ ] Performance benchmarks established
- [ ] Security measures implemented
- [ ] Documentation updated
- [ ] Team training completed
- [ ] Incident response plan ready
- [ ] Rollback procedures tested

## Support

### Documentation
- Setup Guide: `docs/SETUP_GUIDE.md`
- User Guide: `docs/USER_GUIDE.md`
- API Reference: `docs/API_REFERENCE.md`
- Architecture: `docs/ARCHITECTURE.md`

### Monitoring Dashboards
- Application metrics: Grafana dashboard
- System metrics: Prometheus alerts
- Log analysis: ELK stack (optional)

### Contact Information
- Technical Support: support@company.com
- Emergency Contact: +1-xxx-xxx-xxxx
- Documentation: https://docs.company.com/cnn-ids