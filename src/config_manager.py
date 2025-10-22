"""
Configuration Management System for CNN-based Network Intrusion Detection System
Provides comprehensive configuration handling with environment-specific settings,
validation, and default value management.
"""

import os
import json
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, fields
from loguru import logger

from config import Config, DataConfig, CNNConfig, BaselineConfig, EvaluationConfig, DashboardConfig, SystemConfig


class ConfigValidationError(Exception):
    """Custom exception for configuration validation errors"""
    pass


class ConfigManager:
    """
    Comprehensive configuration management system that handles:
    - Environment-specific configurations
    - Configuration validation
    - Default value management
    - Environment variable overrides
    - Configuration file loading and saving
    """
    
    def __init__(self, config_dir: str = "configs", environment: str = None):
        """
        Initialize the configuration manager
        
        Args:
            config_dir: Directory containing configuration files
            environment: Environment name (development, production, testing)
        """
        self.config_dir = Path(config_dir)
        self.environment = environment or os.getenv("CNN_IDS_ENV", "development")
        self.config = Config()
        
        # Create config directory if it doesn't exist
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuration file paths
        self.default_config_path = self.config_dir / "default.yaml"
        self.env_config_path = self.config_dir / f"{self.environment}.yaml"
        self.local_config_path = self.config_dir / "local.yaml"
        
        # Load configurations in order of priority
        self._load_configurations()
        
        # Apply environment variable overrides
        self._apply_env_overrides()
        
        # Validate configuration
        self.validate_config()
    
    def _load_configurations(self) -> None:
        """Load configurations in order of priority: default -> environment -> local"""
        
        # Load default configuration
        if self.default_config_path.exists():
            try:
                default_config = self._load_yaml_file(self.default_config_path)
                self.config.update_from_dict(default_config)
                logger.info(f"Loaded default configuration from {self.default_config_path}")
            except Exception as e:
                logger.warning(f"Failed to load default config: {e}")
        else:
            # Create default configuration file
            self._create_default_config()
        
        # Load environment-specific configuration
        if self.env_config_path.exists():
            try:
                env_config = self._load_yaml_file(self.env_config_path)
                self.config.update_from_dict(env_config)
                logger.info(f"Loaded {self.environment} configuration from {self.env_config_path}")
            except Exception as e:
                logger.warning(f"Failed to load environment config: {e}")
        
        # Load local configuration (highest priority)
        if self.local_config_path.exists():
            try:
                local_config = self._load_yaml_file(self.local_config_path)
                self.config.update_from_dict(local_config)
                logger.info(f"Loaded local configuration from {self.local_config_path}")
            except Exception as e:
                logger.warning(f"Failed to load local config: {e}")
    
    def _load_yaml_file(self, filepath: Path) -> Dict[str, Any]:
        """Load YAML configuration file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"Error loading YAML file {filepath}: {e}")
            raise ConfigValidationError(f"Invalid YAML configuration: {e}")
    
    def _create_default_config(self) -> None:
        """Create default configuration file"""
        default_config = self.config.to_dict()
        
        # Add comments and documentation
        config_with_docs = {
            "# CNN-based Network Intrusion Detection System Configuration": None,
            "# This is the default configuration file": None,
            "# Override values in environment-specific files or local.yaml": None,
            "": None,
            **default_config
        }
        
        try:
            with open(self.default_config_path, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, default_flow_style=False, indent=2)
            logger.info(f"Created default configuration file: {self.default_config_path}")
        except Exception as e:
            logger.error(f"Failed to create default config: {e}")
    
    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides"""
        env_mappings = {
            # Data configuration
            "CNN_IDS_TRAIN_FILE": ("data", "train_file"),
            "CNN_IDS_TEST_FILE": ("data", "test_file"),
            "CNN_IDS_BATCH_SIZE": ("cnn", "batch_size"),
            "CNN_IDS_LEARNING_RATE": ("cnn", "learning_rate"),
            "CNN_IDS_EPOCHS": ("cnn", "epochs"),
            
            # System configuration
            "CNN_IDS_LOG_LEVEL": ("system", "log_level"),
            "CNN_IDS_RANDOM_SEED": ("system", "random_seed"),
            "CNN_IDS_N_JOBS": ("system", "n_jobs"),
            
            # Dashboard configuration
            "CNN_IDS_CACHE_TTL": ("dashboard", "cache_ttl"),
            "CNN_IDS_MAX_UPLOAD_SIZE": ("dashboard", "max_upload_size"),
        }
        
        for env_var, (section, key) in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                try:
                    # Convert to appropriate type
                    section_config = getattr(self.config, section)
                    current_value = getattr(section_config, key)
                    
                    if isinstance(current_value, bool):
                        value = value.lower() in ('true', '1', 'yes', 'on')
                    elif isinstance(current_value, int):
                        value = int(value)
                    elif isinstance(current_value, float):
                        value = float(value)
                    
                    setattr(section_config, key, value)
                    logger.info(f"Applied environment override: {env_var}={value}")
                    
                except (ValueError, AttributeError) as e:
                    logger.warning(f"Failed to apply environment override {env_var}: {e}")
    
    def validate_config(self) -> None:
        """Validate configuration values"""
        errors = []
        
        # Validate data configuration
        if not (0 < self.config.data.test_size < 1):
            errors.append("data.test_size must be between 0 and 1")
        
        if not (0 < self.config.data.validation_size < 1):
            errors.append("data.validation_size must be between 0 and 1")
        
        if self.config.data.test_size + self.config.data.validation_size >= 1:
            errors.append("Sum of test_size and validation_size must be less than 1")
        
        if self.config.data.feature_selection_k <= 0:
            errors.append("data.feature_selection_k must be positive")
        
        # Validate CNN configuration
        if self.config.cnn.learning_rate <= 0:
            errors.append("cnn.learning_rate must be positive")
        
        if self.config.cnn.batch_size <= 0:
            errors.append("cnn.batch_size must be positive")
        
        if self.config.cnn.epochs <= 0:
            errors.append("cnn.epochs must be positive")
        
        if not (0 <= self.config.cnn.l2_reg <= 1):
            errors.append("cnn.l2_reg must be between 0 and 1")
        
        # Validate dropout rates
        for rate in self.config.cnn.dropout_rates:
            if not (0 <= rate <= 1):
                errors.append(f"Dropout rate {rate} must be between 0 and 1")
        
        # Validate system configuration
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.config.system.log_level not in valid_log_levels:
            errors.append(f"system.log_level must be one of {valid_log_levels}")
        
        # Validate paths exist
        required_paths = [
            self.config.system.data_dir,
            self.config.system.models_dir,
            self.config.system.logs_dir
        ]
        
        for path in required_paths:
            if not os.path.exists(path):
                try:
                    os.makedirs(path, exist_ok=True)
                    logger.info(f"Created directory: {path}")
                except Exception as e:
                    errors.append(f"Cannot create directory {path}: {e}")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {error}" for error in errors)
            logger.error(error_msg)
            raise ConfigValidationError(error_msg)
        
        logger.info("Configuration validation passed")
    
    def save_config(self, filepath: Optional[str] = None, section: Optional[str] = None) -> None:
        """
        Save current configuration to file
        
        Args:
            filepath: Path to save configuration (defaults to environment config)
            section: Specific section to save (saves all if None)
        """
        if filepath is None:
            filepath = self.env_config_path
        else:
            filepath = Path(filepath)
        
        try:
            if section:
                if hasattr(self.config, section):
                    config_data = {section: getattr(self.config, section).__dict__}
                else:
                    raise ValueError(f"Unknown configuration section: {section}")
            else:
                config_data = self.config.to_dict()
            
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.dump(config_data, f, default_flow_style=False, indent=2)
            
            logger.info(f"Saved configuration to {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise
    
    def get_config(self) -> Config:
        """Get the current configuration object"""
        return self.config
    
    def update_config(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration with new values
        
        Args:
            updates: Dictionary of configuration updates
        """
        try:
            self.config.update_from_dict(updates)
            self.validate_config()
            logger.info("Configuration updated successfully")
        except Exception as e:
            logger.error(f"Failed to update configuration: {e}")
            raise
    
    def reset_to_defaults(self) -> None:
        """Reset configuration to default values"""
        self.config = Config()
        logger.info("Configuration reset to defaults")
    
    def get_environment_info(self) -> Dict[str, Any]:
        """Get information about the current environment and configuration"""
        return {
            "environment": self.environment,
            "config_dir": str(self.config_dir),
            "config_files": {
                "default": self.default_config_path.exists(),
                "environment": self.env_config_path.exists(),
                "local": self.local_config_path.exists()
            },
            "validation_status": "valid"
        }
    
    def create_environment_template(self, environment: str) -> None:
        """
        Create a template configuration file for a specific environment
        
        Args:
            environment: Environment name (e.g., 'production', 'testing')
        """
        template_path = self.config_dir / f"{environment}.yaml"
        
        # Create environment-specific overrides
        env_overrides = {}
        
        if environment == "production":
            env_overrides = {
                "system": {
                    "log_level": "WARNING",
                    "n_jobs": -1
                },
                "cnn": {
                    "batch_size": 256,
                    "epochs": 100
                },
                "dashboard": {
                    "cache_ttl": 7200
                }
            }
        elif environment == "testing":
            env_overrides = {
                "system": {
                    "log_level": "DEBUG",
                    "random_seed": 123
                },
                "cnn": {
                    "batch_size": 32,
                    "epochs": 5
                },
                "data": {
                    "feature_selection_k": 10
                }
            }
        elif environment == "development":
            env_overrides = {
                "system": {
                    "log_level": "INFO"
                },
                "cnn": {
                    "batch_size": 64,
                    "epochs": 20
                }
            }
        
        try:
            with open(template_path, 'w', encoding='utf-8') as f:
                f.write(f"# Configuration for {environment} environment\n")
                f.write(f"# Override default values as needed\n\n")
                yaml.dump(env_overrides, f, default_flow_style=False, indent=2)
            
            logger.info(f"Created {environment} configuration template: {template_path}")
            
        except Exception as e:
            logger.error(f"Failed to create environment template: {e}")
            raise


# Global configuration manager instance
config_manager = None

def get_config_manager(config_dir: str = "configs", environment: str = None) -> ConfigManager:
    """
    Get or create the global configuration manager instance
    
    Args:
        config_dir: Directory containing configuration files
        environment: Environment name
        
    Returns:
        ConfigManager instance
    """
    global config_manager
    
    if config_manager is None:
        config_manager = ConfigManager(config_dir, environment)
    
    return config_manager

def get_config() -> Config:
    """
    Get the current configuration object
    
    Returns:
        Config instance
    """
    return get_config_manager().get_config()