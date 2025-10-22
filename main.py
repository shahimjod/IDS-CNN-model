"""
Main entry point for the CNN-based Network Intrusion Detection System
Provides command-line interface for training models and running the dashboard
"""

import argparse
import sys
import os
from pathlib import Path

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils import setup_logging, create_directories, set_random_seeds
from config import config
from src.config_manager import get_config_manager
from loguru import logger

def setup_environment(environment=None):
    """Setup the environment for the application"""
    
    # Initialize configuration manager
    config_mgr = get_config_manager(environment=environment)
    managed_config = config_mgr.get_config()
    
    # Create necessary directories
    directories = [
        managed_config.system.data_dir,
        managed_config.system.models_dir,
        managed_config.system.logs_dir,
        managed_config.system.reports_dir,
        "reports",
        "cache"
    ]
    create_directories(directories)
    
    # Setup logging
    log_file = os.path.join(managed_config.system.logs_dir, "cnn_ids.log")
    setup_logging(managed_config.system.log_level, log_file)
    
    # Set random seeds for reproducibility
    set_random_seeds(managed_config.system.random_seed)
    
    logger.info(f"Environment setup complete for '{config_mgr.environment}' environment")
    
    # Log configuration info
    info = config_mgr.get_environment_info()
    logger.info(f"Configuration loaded from: {info['config_dir']}")
    
    return managed_config

def run_preprocessing():
    """Run data preprocessing pipeline"""
    logger.info("Starting data preprocessing...")
    # This will be implemented in task 2
    logger.info("Data preprocessing functionality will be implemented in task 2")

def run_training():
    """Run model training"""
    logger.info("Starting model training...")
    # This will be implemented in task 3
    logger.info("Model training functionality will be implemented in task 3")

def run_evaluation():
    """Run model evaluation"""
    logger.info("Starting model evaluation...")
    # This will be implemented in task 5
    logger.info("Model evaluation functionality will be implemented in task 5")

def run_dashboard():
    """Run Streamlit dashboard"""
    logger.info("Starting Streamlit dashboard...")
    try:
        import streamlit as st
        # Use Python module approach instead of direct streamlit command
        os.system("python -m streamlit run dashboard/working_app.py")
    except ImportError:
        logger.error("Streamlit not installed. Please install requirements first.")
    except Exception as e:
        logger.error(f"Error starting dashboard: {str(e)}")

def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(
        description="CNN-based Network Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --setup                    # Setup environment only
  python main.py --preprocess              # Run data preprocessing
  python main.py --train                   # Train all models
  python main.py --evaluate                # Evaluate trained models
  python main.py --dashboard               # Launch dashboard
  python main.py --all                     # Run complete pipeline
        """
    )
    
    parser.add_argument(
        "--setup", 
        action="store_true",
        help="Setup environment and create directories"
    )
    
    parser.add_argument(
        "--preprocess", 
        action="store_true",
        help="Run data preprocessing pipeline"
    )
    
    parser.add_argument(
        "--train", 
        action="store_true",
        help="Train CNN and baseline models"
    )
    
    parser.add_argument(
        "--evaluate", 
        action="store_true",
        help="Evaluate all trained models"
    )
    
    parser.add_argument(
        "--dashboard", 
        action="store_true",
        help="Launch Streamlit dashboard"
    )
    
    parser.add_argument(
        "--all", 
        action="store_true",
        help="Run complete pipeline (preprocess, train, evaluate)"
    )
    
    parser.add_argument(
        "--config", 
        type=str,
        help="Path to custom configuration file"
    )
    
    parser.add_argument(
        "--log-level", 
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Set logging level"
    )
    
    parser.add_argument(
        "--environment",
        type=str,
        help="Environment name (development, production, testing)"
    )
    
    args = parser.parse_args()
    
    # Update log level if specified
    if args.log_level:
        config.system.log_level = args.log_level
    
    # Load custom configuration if specified
    if args.config:
        try:
            from src.utils import load_yaml
            custom_config = load_yaml(args.config)
            config.update_from_dict(custom_config)
            logger.info(f"Loaded custom configuration from {args.config}")
        except Exception as e:
            logger.error(f"Error loading configuration file: {str(e)}")
            sys.exit(1)
    
    # Setup environment
    managed_config = setup_environment(args.environment)
    
    # Execute requested operations
    try:
        if args.setup or args.all:
            logger.info("Environment setup completed")
        
        if args.preprocess or args.all:
            run_preprocessing()
        
        if args.train or args.all:
            run_training()
        
        if args.evaluate or args.all:
            run_evaluation()
        
        if args.dashboard:
            run_dashboard()
        
        # If no specific action is requested, show help
        if not any([args.setup, args.preprocess, args.train, args.evaluate, args.dashboard, args.all]):
            parser.print_help()
            
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()