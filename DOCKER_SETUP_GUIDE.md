# 🐳 Docker Setup Guide - Quick Transfer to New Laptop

## Prerequisites
- Docker Desktop installed on new laptop
- Project folder transferred (via Git, USB, or network)

## Setup Steps

### 1. Install Docker Desktop
**Windows**: Download from https://www.docker.com/products/docker-desktop
- Install and restart computer if prompted
- Ensure Docker Desktop is running (check system tray)

### 2. Transfer Project
```bash
# Option A: Git clone
git clone <repository-url>
cd cnn-intrusion-detection

# Option B: Copy entire folder
# Just copy the project folder to new laptop
```

### 3. Add Dataset
Place NSL-KDD dataset files in `data/` folder:
- `KDDTrain+.txt`
- `KDDTest+.txt`

### 4. Run with Docker

#### Simple Deployment (Dashboard Only)
```bash
# Build and start
docker-compose -f deploy/docker-compose.yml up --build

# Access dashboard at: http://localhost:8501
```

#### Stop Services
```bash
# Press Ctrl+C in terminal, then:
docker-compose -f deploy/docker-compose.yml down
```

#### Run in Background
```bash
docker-compose -f deploy/docker-compose.yml up -d --build

# View logs
docker-compose -f deploy/docker-compose.yml logs -f

# Stop
docker-compose -f deploy/docker-compose.yml down
```

## What Docker Handles Automatically
✅ Python 3.9 environment  
✅ All pip dependencies  
✅ TensorFlow, scikit-learn, Streamlit  
✅ Port configuration  
✅ Volume mounting for data persistence  
✅ Environment variables  

## Advantages Over Manual Setup

| Aspect | Docker | Manual Setup |
|--------|--------|--------------|
| Setup Time | 5 minutes | 20-30 minutes |
| Dependencies | Automatic | Manual pip install |
| Conflicts | Isolated | Possible system conflicts |
| Portability | Works anywhere | OS-specific issues |
| Updates | Rebuild container | Reinstall dependencies |

## Troubleshooting

### Docker Desktop Not Running
```bash
# Windows: Start Docker Desktop from Start Menu
# Check system tray for Docker icon
```

### Port Already in Use
```bash
# Edit deploy/docker-compose.yml
# Change port mapping:
ports:
  - "8502:8501"  # Use 8502 instead of 8501
```

### Permission Issues (Windows)
```bash
# Run PowerShell/CMD as Administrator
```

### View Container Logs
```bash
docker-compose -f deploy/docker-compose.yml logs app
```

### Rebuild After Code Changes
```bash
docker-compose -f deploy/docker-compose.yml up --build
```

## Advanced: Production Deployment

For production with monitoring and alerts:
```bash
# Use production config
docker-compose -f deploy/docker-compose.yml --env-file deploy/production_config.yaml up -d
```

## File Persistence

Docker volumes ensure these persist across container restarts:
- `./data` - Dataset files
- `./models` - Trained models
- `./logs` - Application logs
- `./cache` - Preprocessing cache

## When to Use Manual Setup Instead

Use manual setup (without Docker) if:
- You need to modify/develop code frequently
- You need real-time network monitoring (requires system-level access)
- Docker Desktop isn't available
- You want to use GPU acceleration (requires additional Docker GPU setup)

## Summary

**Docker = Copy project + Run one command + Access dashboard**

No Python installation, no dependency management, no configuration headaches!
