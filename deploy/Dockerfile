# Dockerfile for CNN Intrusion Detection System
# Multi-stage build for optimized production deployment

# Build stage
FROM python:3.9-slim as builder

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    make \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Production stage
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages from builder stage
COPY --from=builder /root/.local /root/.local

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Create necessary directories
RUN mkdir -p /app/data /app/models /app/logs /app/reports /app/cache

# Copy application code
COPY src/ /app/src/
COPY dashboard/ /app/dashboard/
COPY configs/ /app/configs/
COPY deploy/production_config.yaml /app/configs/
COPY main.py /app/
COPY config.py /app/

# Copy deployment configuration
COPY deploy/production_config.yaml /app/configs/production.yaml

# Set environment variables
ENV PYTHONPATH=/app
ENV ENVIRONMENT=production
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV CUDA_VISIBLE_DEVICES=""

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash app && \
    chown -R app:app /app
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Expose port
EXPOSE 8501

# Default command (can be overridden)
CMD ["python", "main.py", "--dashboard", "--config", "configs/production.yaml"]