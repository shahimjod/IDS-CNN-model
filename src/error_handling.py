"""
Comprehensive Error Handling and Logging System for CNN-based Network Intrusion Detection System

This module provides robust error handling, logging, and recovery mechanisms for all system components.
Implements different severity levels, error recovery strategies, and comprehensive logging.
"""

import os
import sys
import traceback
import functools
import time
from typing import Any, Dict, List, Optional, Callable, Union, Type
from pathlib import Path
from enum import Enum
import logging
from loguru import logger
import json
from datetime import datetime

# Custom Exception Classes
class CNNIDSError(Exception):
    """Base exception class for CNN-IDS system"""
    def __init__(self, message: str, error_code: str = None, details: Dict[str, Any] = None):
        self.message = message
        self.error_code = error_code or "GENERAL_ERROR"
        self.details = details or {}
        self.timestamp = datetime.now().isoformat()
        super().__init__(self.message)

class DataLoadingError(CNNIDSError):
    """Exception raised for data loading errors"""
    def __init__(self, message: str, filepath: str = None, **kwargs):
        super().__init__(message, "DATA_LOADING_ERROR", {"filepath": filepath, **kwargs})

class DataValidationError(CNNIDSError):
    """Exception raised for data validation errors"""
    def __init__(self, message: str, validation_type: str = None, **kwargs):
        super().__init__(message, "DATA_VALIDATION_ERROR", {"validation_type": validation_type, **kwargs})

class ModelTrainingError(CNNIDSError):
    """Exception raised for model training errors"""
    def __init__(self, message: str, model_name: str = None, **kwargs):
        super().__init__(message, "MODEL_TRAINING_ERROR", {"model_name": model_name, **kwargs})

class ModelPredictionError(CNNIDSError):
    """Exception raised for model prediction errors"""
    def __init__(self, message: str, model_name: str = None, **kwargs):
        super().__init__(message, "MODEL_PREDICTION_ERROR", {"model_name": model_name, **kwargs})

class PreprocessingError(CNNIDSError):
    """Exception raised for preprocessing errors"""
    def __init__(self, message: str, preprocessing_step: str = None, **kwargs):
        super().__init__(message, "PREPROCESSING_ERROR", {"preprocessing_step": preprocessing_step, **kwargs})

class ConfigurationError(CNNIDSError):
    """Exception raised for configuration errors"""
    def __init__(self, message: str, config_key: str = None, **kwargs):
        super().__init__(message, "CONFIGURATION_ERROR", {"config_key": config_key, **kwargs})

class ResourceError(CNNIDSError):
    """Exception raised for resource-related errors (memory, disk, etc.)"""
    def __init__(self, message: str, resource_type: str = None, **kwargs):
        super().__init__(message, "RESOURCE_ERROR", {"resource_type": resource_type, **kwargs})

class DashboardError(CNNIDSError):
    """Exception raised for dashboard-related errors"""
    def __init__(self, message: str, component: str = None, **kwargs):
        super().__init__(message, "DASHBOARD_ERROR", {"component": component, **kwargs})

# Error Severity Levels
class ErrorSeverity(Enum):
    """Error severity levels"""
    CRITICAL = "CRITICAL"
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"
    DEBUG = "DEBUG"

# Logging Configuration
class LoggingConfig:
    """Configuration for logging system"""
    
    def __init__(self, 
                 log_level: str = "INFO",
                 log_dir: str = "logs",
                 max_file_size: str = "10 MB",
                 retention_days: int = 30,
                 enable_console: bool = True,
                 enable_file: bool = True,
                 enable_json: bool = True):
        self.log_level = log_level
        self.log_dir = log_dir
        self.max_file_size = max_file_size
        self.retention_days = retention_days
        self.enable_console = enable_console
        self.enable_file = enable_file
        self.enable_json = enable_json
        
        # Create log directory
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

class ErrorHandler:
    """Comprehensive error handling and logging system"""
    
    def __init__(self, config: LoggingConfig = None):
        self.config = config or LoggingConfig()
        self.error_counts = {}
        self.error_history = []
        self.recovery_strategies = {}
        
        # Setup logging
        self._setup_logging()
        
        # Register default recovery strategies
        self._register_default_recovery_strategies()
    
    def _setup_logging(self) -> None:
        """Setup comprehensive logging configuration"""
        # Remove default logger
        logger.remove()
        
        # Console logging
        if self.config.enable_console:
            logger.add(
                sink=sys.stdout,
                level=self.config.log_level,
                format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>",
                colorize=True
            )
        
        # File logging
        if self.config.enable_file:
            log_file = os.path.join(self.config.log_dir, "cnn_ids_{time:YYYY-MM-DD}.log")
            logger.add(
                sink=log_file,
                level=self.config.log_level,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
                rotation=self.config.max_file_size,
                retention=f"{self.config.retention_days} days",
                compression="zip"
            )
        
        # JSON logging for structured logs
        if self.config.enable_json:
            json_log_file = os.path.join(self.config.log_dir, "cnn_ids_structured_{time:YYYY-MM-DD}.json")
            logger.add(
                sink=json_log_file,
                level="WARNING",  # Only log warnings and above to JSON
                format="{message}",
                serialize=True,
                rotation=self.config.max_file_size,
                retention=f"{self.config.retention_days} days"
            )
        
        # Error-specific log file
        error_log_file = os.path.join(self.config.log_dir, "errors_{time:YYYY-MM-DD}.log")
        logger.add(
            sink=error_log_file,
            level="ERROR",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}\n{exception}",
            rotation=self.config.max_file_size,
            retention=f"{self.config.retention_days} days"
        )
        
        logger.info("Logging system initialized successfully")
    
    def _register_default_recovery_strategies(self) -> None:
        """Register default recovery strategies for common errors"""
        
        # Data loading recovery
        self.recovery_strategies[DataLoadingError] = self._recover_data_loading
        
        # Model training recovery
        self.recovery_strategies[ModelTrainingError] = self._recover_model_training
        
        # Preprocessing recovery
        self.recovery_strategies[PreprocessingError] = self._recover_preprocessing
        
        # Resource error recovery
        self.recovery_strategies[ResourceError] = self._recover_resource_error
    
    def handle_error(self, 
                    error: Exception, 
                    context: Dict[str, Any] = None,
                    severity: ErrorSeverity = ErrorSeverity.ERROR,
                    attempt_recovery: bool = True) -> Optional[Any]:
        """
        Handle errors with comprehensive logging and optional recovery
        
        Args:
            error: The exception that occurred
            context: Additional context information
            severity: Error severity level
            attempt_recovery: Whether to attempt automatic recovery
            
        Returns:
            Recovery result if successful, None otherwise
        """
        context = context or {}
        error_info = self._create_error_info(error, context, severity)
        
        # Log the error
        self._log_error(error_info)
        
        # Track error statistics
        self._track_error(error_info)
        
        # Attempt recovery if enabled
        if attempt_recovery and type(error) in self.recovery_strategies:
            try:
                logger.info(f"Attempting recovery for {type(error).__name__}")
                recovery_result = self.recovery_strategies[type(error)](error, context)
                
                if recovery_result is not None:
                    logger.info(f"Recovery successful for {type(error).__name__}")
                    return recovery_result
                else:
                    logger.warning(f"Recovery failed for {type(error).__name__}")
            
            except Exception as recovery_error:
                logger.error(f"Recovery attempt failed: {str(recovery_error)}")
        
        # Re-raise critical errors
        if severity == ErrorSeverity.CRITICAL:
            raise error
        
        return None
    
    def _create_error_info(self, 
                          error: Exception, 
                          context: Dict[str, Any], 
                          severity: ErrorSeverity) -> Dict[str, Any]:
        """Create comprehensive error information dictionary"""
        
        error_info = {
            "timestamp": datetime.now().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "severity": severity.value,
            "context": context,
            "traceback": traceback.format_exc(),
            "system_info": {
                "python_version": sys.version,
                "platform": sys.platform,
                "cwd": os.getcwd()
            }
        }
        
        # Add custom error details if available
        if isinstance(error, CNNIDSError):
            error_info.update({
                "error_code": error.error_code,
                "error_details": error.details,
                "error_timestamp": error.timestamp
            })
        
        return error_info
    
    def _log_error(self, error_info: Dict[str, Any]) -> None:
        """Log error with appropriate severity level"""
        
        severity = error_info["severity"]
        message = f"{error_info['error_type']}: {error_info['error_message']}"
        
        # Add context if available
        if error_info["context"]:
            context_str = ", ".join([f"{k}={v}" for k, v in error_info["context"].items()])
            message += f" | Context: {context_str}"
        
        # Log based on severity
        if severity == ErrorSeverity.CRITICAL.value:
            logger.critical(message)
        elif severity == ErrorSeverity.ERROR.value:
            logger.error(message)
        elif severity == ErrorSeverity.WARNING.value:
            logger.warning(message)
        elif severity == ErrorSeverity.INFO.value:
            logger.info(message)
        else:
            logger.debug(message)
    
    def _track_error(self, error_info: Dict[str, Any]) -> None:
        """Track error statistics and history"""
        
        error_type = error_info["error_type"]
        
        # Update error counts
        if error_type not in self.error_counts:
            self.error_counts[error_type] = 0
        self.error_counts[error_type] += 1
        
        # Add to error history (keep last 1000 errors)
        self.error_history.append(error_info)
        if len(self.error_history) > 1000:
            self.error_history.pop(0)
    
    def _recover_data_loading(self, error: DataLoadingError, context: Dict[str, Any]) -> Optional[Any]:
        """Recovery strategy for data loading errors"""
        
        filepath = error.details.get("filepath")
        if not filepath:
            return None
        
        # Try alternative file paths
        alternative_paths = [
            filepath.replace(".txt", ".csv"),
            filepath.replace("KDDTrain+", "KDDTrain"),
            filepath.replace("KDDTest+", "KDDTest"),
            os.path.join("data", os.path.basename(filepath))
        ]
        
        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                logger.info(f"Found alternative data file: {alt_path}")
                return alt_path
        
        return None
    
    def _recover_model_training(self, error: ModelTrainingError, context: Dict[str, Any]) -> Optional[Any]:
        """Recovery strategy for model training errors"""
        
        # Suggest reduced batch size or simplified model
        recovery_suggestions = {
            "reduce_batch_size": True,
            "reduce_model_complexity": True,
            "increase_patience": True,
            "reduce_learning_rate": True
        }
        
        logger.info("Model training recovery suggestions:")
        for suggestion, enabled in recovery_suggestions.items():
            if enabled:
                logger.info(f"  - {suggestion.replace('_', ' ').title()}")
        
        return recovery_suggestions
    
    def _recover_preprocessing(self, error: PreprocessingError, context: Dict[str, Any]) -> Optional[Any]:
        """Recovery strategy for preprocessing errors"""
        
        preprocessing_step = error.details.get("preprocessing_step")
        
        if preprocessing_step == "normalization":
            # Suggest alternative normalization methods
            return {"alternative_method": "robust_scaler"}
        
        elif preprocessing_step == "encoding":
            # Suggest handling unknown categories
            return {"handle_unknown": "ignore"}
        
        elif preprocessing_step == "feature_selection":
            # Suggest reducing number of features
            return {"reduce_features": True}
        
        return None
    
    def _recover_resource_error(self, error: ResourceError, context: Dict[str, Any]) -> Optional[Any]:
        """Recovery strategy for resource errors"""
        
        resource_type = error.details.get("resource_type")
        
        if resource_type == "memory":
            return {
                "reduce_batch_size": True,
                "enable_data_generators": True,
                "clear_cache": True
            }
        
        elif resource_type == "disk":
            return {
                "cleanup_temp_files": True,
                "compress_data": True
            }
        
        return None
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get comprehensive error statistics"""
        
        total_errors = sum(self.error_counts.values())
        
        statistics = {
            "total_errors": total_errors,
            "error_counts": self.error_counts.copy(),
            "error_rates": {
                error_type: count / total_errors if total_errors > 0 else 0
                for error_type, count in self.error_counts.items()
            },
            "recent_errors": len([
                error for error in self.error_history
                if (datetime.now() - datetime.fromisoformat(error["timestamp"])).seconds < 3600
            ]),
            "critical_errors": len([
                error for error in self.error_history
                if error["severity"] == ErrorSeverity.CRITICAL.value
            ])
        }
        
        return statistics
    
    def export_error_report(self, filepath: str) -> None:
        """Export comprehensive error report to file"""
        
        report = {
            "report_timestamp": datetime.now().isoformat(),
            "statistics": self.get_error_statistics(),
            "error_history": self.error_history[-100:],  # Last 100 errors
            "recovery_strategies": list(self.recovery_strategies.keys())
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Error report exported to {filepath}")

# Decorator for automatic error handling
def handle_errors(severity: ErrorSeverity = ErrorSeverity.ERROR,
                 attempt_recovery: bool = True,
                 context_func: Callable = None):
    """
    Decorator for automatic error handling
    
    Args:
        severity: Error severity level
        attempt_recovery: Whether to attempt recovery
        context_func: Function to generate context information
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # Generate context
                context = {
                    "function": func.__name__,
                    "args": str(args)[:200],  # Limit length
                    "kwargs": str(kwargs)[:200]
                }
                
                if context_func:
                    try:
                        additional_context = context_func(*args, **kwargs)
                        context.update(additional_context)
                    except:
                        pass
                
                # Handle error using global error handler
                global_error_handler.handle_error(e, context, severity, attempt_recovery)
                
                # Re-raise if critical
                if severity == ErrorSeverity.CRITICAL:
                    raise
                
                return None
        
        return wrapper
    return decorator

# Global error handler instance
global_error_handler = ErrorHandler()

# Convenience functions
def log_info(message: str, **kwargs) -> None:
    """Log info message with optional context"""
    logger.info(message, **kwargs)

def log_warning(message: str, **kwargs) -> None:
    """Log warning message with optional context"""
    logger.warning(message, **kwargs)

def log_error(message: str, **kwargs) -> None:
    """Log error message with optional context"""
    logger.error(message, **kwargs)

def log_critical(message: str, **kwargs) -> None:
    """Log critical message with optional context"""
    logger.critical(message, **kwargs)

def setup_error_handling(config: LoggingConfig = None) -> ErrorHandler:
    """
    Setup global error handling system
    
    Args:
        config: Logging configuration
        
    Returns:
        Configured error handler
    """
    global global_error_handler
    global_error_handler = ErrorHandler(config)
    return global_error_handler

# Context managers for error handling
class ErrorContext:
    """Context manager for handling errors in specific code blocks"""
    
    def __init__(self, 
                 operation_name: str,
                 severity: ErrorSeverity = ErrorSeverity.ERROR,
                 attempt_recovery: bool = True):
        self.operation_name = operation_name
        self.severity = severity
        self.attempt_recovery = attempt_recovery
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"Starting operation: {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        
        if exc_type is None:
            logger.info(f"Operation completed successfully: {self.operation_name} ({duration:.2f}s)")
        else:
            context = {
                "operation": self.operation_name,
                "duration": duration
            }
            
            global_error_handler.handle_error(
                exc_val, context, self.severity, self.attempt_recovery
            )
            
            # Suppress exception if not critical
            return self.severity != ErrorSeverity.CRITICAL

# Performance monitoring with error handling
class PerformanceMonitor:
    """Monitor performance and detect potential issues"""
    
    def __init__(self, memory_threshold_mb: float = 1000, time_threshold_s: float = 300):
        self.memory_threshold_mb = memory_threshold_mb
        self.time_threshold_s = time_threshold_s
        self.operations = []
    
    def monitor_operation(self, operation_name: str):
        """Decorator to monitor operation performance"""
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                start_memory = self._get_memory_usage()
                
                try:
                    result = func(*args, **kwargs)
                    
                    # Check performance
                    duration = time.time() - start_time
                    memory_used = self._get_memory_usage() - start_memory
                    
                    # Log performance metrics
                    logger.info(f"Operation {operation_name}: {duration:.2f}s, {memory_used:.1f}MB")
                    
                    # Check thresholds
                    if duration > self.time_threshold_s:
                        logger.warning(f"Operation {operation_name} exceeded time threshold: {duration:.2f}s")
                    
                    if memory_used > self.memory_threshold_mb:
                        logger.warning(f"Operation {operation_name} exceeded memory threshold: {memory_used:.1f}MB")
                    
                    # Store operation info
                    self.operations.append({
                        "name": operation_name,
                        "duration": duration,
                        "memory_used": memory_used,
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    return result
                
                except Exception as e:
                    duration = time.time() - start_time
                    raise ResourceError(
                        f"Performance issue in {operation_name}: {str(e)}",
                        resource_type="performance",
                        duration=duration,
                        operation=operation_name
                    )
            
            return wrapper
        return decorator
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get performance monitoring report"""
        if not self.operations:
            return {}
        
        durations = [op["duration"] for op in self.operations]
        memory_usage = [op["memory_used"] for op in self.operations]
        
        return {
            "total_operations": len(self.operations),
            "average_duration": sum(durations) / len(durations),
            "max_duration": max(durations),
            "average_memory": sum(memory_usage) / len(memory_usage),
            "max_memory": max(memory_usage),
            "operations_over_time_threshold": len([d for d in durations if d > self.time_threshold_s]),
            "operations_over_memory_threshold": len([m for m in memory_usage if m > self.memory_threshold_mb])
        }

# Global performance monitor
global_performance_monitor = PerformanceMonitor()