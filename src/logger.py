"""
Logging Module for Dog vs Cat Image Classification System.
Configures structured console and file logging.
"""

import sys
import logging
from pathlib import Path
from config import config

def get_logger(name: str = "DogCatCNN") -> logging.Logger:
    """
    Get or create a configured logger instance.
    
    Args:
        name (str): Module logger name.
        
    Returns:
        logging.Logger: Configured Python logger.
    """
    config.ensure_directories()
    logger = logging.getLogger(name)
    
    # Avoid duplicate handlers if logger is already initialized
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Stream Handler (Console)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    logger.addHandler(console_handler)
    
    # File Handler
    try:
        file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)
    except Exception as e:
        console_handler.emit(
            logging.LogRecord(
                name=name,
                level=logging.WARNING,
                pathname=__file__,
                lineno=45,
                msg=f"Could not initialize log file handler: {e}",
                args=(),
                exc_info=None
            )
        )
        
    return logger

# Module-level default logger instance
logger = get_logger("DogCatCNN")
