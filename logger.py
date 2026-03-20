"""
Logging utility for the Phishing Detection System
"""
import logging
from pathlib import Path
from config import LOG_CONFIG


def setup_logger(name):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_CONFIG["level"]))
    if logger.handlers:
        return logger

    log_file = Path(LOG_CONFIG["file"])
    log_file.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_CONFIG["format"])

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, LOG_CONFIG["level"]))
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_CONFIG["level"]))
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
