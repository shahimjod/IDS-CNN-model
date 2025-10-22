#!/usr/bin/env python3
"""
Configuration Management CLI Tool
Provides command-line interface for managing CNN-IDS configurations
"""

import argparse
import sys
import json
import os
from pathlib import Path
from typing import Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from src.config_manager import ConfigManager, get_config_manager


def setup_logging():
    """Setup basic logging for CLI"""
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<level>{level}</level>: {message}")


def cmd_show(args):
    """Show current configuration"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        config = config_mgr.get_config()
        
        if args.section:
            if hasattr(config, args.section):
                section_config = getattr(config, args.section)
                config_dict = {args.section: section_config.__dict__}
            else:
                logger.error(f"Unknown configuration section: {args.section}")
                return 1
        else:
            config_dict = config.to_dict()
        
        if args.format == "json":
            print(json.dumps(config_dict, indent=2, default=str))
        else:
            import yaml
            print(yaml.dump(config_dict, default_flow_style=False, indent=2))
        
        return 0
        
    except Exception as e:
        logger.error(f"Failed to show configuration: {e}")
        return 1


def cmd_validate(args):
    """Validate configuration"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        config_mgr.validate_config()
        logger.info("✅ Configuration is valid")
        return 0
        
    except Exception as e:
        logger.error(f"❌ Configuration validation failed: {e}")
        return 1


def cmd_info(args):
    """Show environment and configuration information"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        info = config_mgr.get_environment_info()
        
        print(f"Environment: {info['environment']}")
        print(f"Config Directory: {info['config_dir']}")
        print("\nConfiguration Files:")
        for file_type, exists in info['config_files'].items():
            status = "✅" if exists else "❌"
            print(f"  {file_type}: {status}")
        
        print(f"\nValidation Status: {info['validation_status']}")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to get configuration info: {e}")
        return 1


def cmd_create_env(args):
    """Create environment configuration template"""
    try:
        config_mgr = get_config_manager(args.config_dir)
        config_mgr.create_environment_template(args.environment_name)
        logger.info(f"✅ Created {args.environment_name} environment template")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to create environment template: {e}")
        return 1


def cmd_set(args):
    """Set configuration value"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        
        # Parse the key path (e.g., "cnn.learning_rate")
        key_parts = args.key.split('.')
        if len(key_parts) != 2:
            logger.error("Key must be in format 'section.key' (e.g., 'cnn.learning_rate')")
            return 1
        
        section, key = key_parts
        
        # Convert value to appropriate type
        value = args.value
        try:
            # Try to parse as number
            if '.' in value:
                value = float(value)
            else:
                value = int(value)
        except ValueError:
            # Try to parse as boolean
            if value.lower() in ('true', 'false'):
                value = value.lower() == 'true'
            # Otherwise keep as string
        
        # Update configuration
        updates = {section: {key: value}}
        config_mgr.update_config(updates)
        
        # Save to environment file
        config_mgr.save_config()
        
        logger.info(f"✅ Set {args.key} = {value}")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to set configuration: {e}")
        return 1


def cmd_reset(args):
    """Reset configuration to defaults"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        
        if not args.force:
            response = input("Are you sure you want to reset configuration to defaults? (y/N): ")
            if response.lower() != 'y':
                logger.info("Reset cancelled")
                return 0
        
        config_mgr.reset_to_defaults()
        logger.info("✅ Configuration reset to defaults")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to reset configuration: {e}")
        return 1


def cmd_export(args):
    """Export configuration to file"""
    try:
        config_mgr = get_config_manager(args.config_dir, args.environment)
        config_mgr.save_config(args.output_file, args.section)
        logger.info(f"✅ Configuration exported to {args.output_file}")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to export configuration: {e}")
        return 1


def main():
    """Main CLI entry point"""
    setup_logging()
    
    parser = argparse.ArgumentParser(
        description="CNN-IDS Configuration Management Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show current configuration
  python config_cli.py show
  
  # Show specific section
  python config_cli.py show --section cnn
  
  # Validate configuration
  python config_cli.py validate
  
  # Show environment info
  python config_cli.py info
  
  # Create production environment template
  python config_cli.py create-env production
  
  # Set configuration value
  python config_cli.py set cnn.learning_rate 0.001
  
  # Export configuration
  python config_cli.py export config_backup.yaml
        """
    )
    
    parser.add_argument(
        "--config-dir",
        default="configs",
        help="Configuration directory (default: configs)"
    )
    
    parser.add_argument(
        "--environment",
        default=None,
        help="Environment name (default: from CNN_IDS_ENV or 'development')"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Show command
    show_parser = subparsers.add_parser("show", help="Show configuration")
    show_parser.add_argument("--section", help="Show specific section only")
    show_parser.add_argument("--format", choices=["yaml", "json"], default="yaml", help="Output format")
    show_parser.set_defaults(func=cmd_show)
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate configuration")
    validate_parser.set_defaults(func=cmd_validate)
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show environment information")
    info_parser.set_defaults(func=cmd_info)
    
    # Create environment command
    create_env_parser = subparsers.add_parser("create-env", help="Create environment template")
    create_env_parser.add_argument("environment_name", help="Environment name to create")
    create_env_parser.set_defaults(func=cmd_create_env)
    
    # Set command
    set_parser = subparsers.add_parser("set", help="Set configuration value")
    set_parser.add_argument("key", help="Configuration key (e.g., 'cnn.learning_rate')")
    set_parser.add_argument("value", help="Configuration value")
    set_parser.set_defaults(func=cmd_set)
    
    # Reset command
    reset_parser = subparsers.add_parser("reset", help="Reset configuration to defaults")
    reset_parser.add_argument("--force", action="store_true", help="Skip confirmation")
    reset_parser.set_defaults(func=cmd_reset)
    
    # Export command
    export_parser = subparsers.add_parser("export", help="Export configuration to file")
    export_parser.add_argument("output_file", help="Output file path")
    export_parser.add_argument("--section", help="Export specific section only")
    export_parser.set_defaults(func=cmd_export)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    try:
        return args.func(args)
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())