"""
Logging configuration for TariffSense Pro.

This module provides a centralized logging setup with support for
different environments and output formats.
"""

import logging
import sys
from typing import Optional
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_format: Optional[str] = None,
    log_file: Optional[Path] = None,
    include_timestamp: bool = True
) -> logging.Logger:
    """
    Set up application logging.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Custom log format string
        log_file: Optional file path for file logging
        include_timestamp: Whether to include timestamps in logs

    Returns:
        Configured root logger
    """
    # Default format
    if log_format is None:
        if include_timestamp:
            log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        else:
            log_format = "%(name)s - %(levelname)s - %(message)s"

    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear existing handlers
    root_logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(log_format)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class LoggerAdapter(logging.LoggerAdapter):
    """
    Custom logger adapter for adding context to log messages.

    Useful for adding request IDs, user IDs, or other context.
    """

    def process(self, msg: str, kwargs: dict) -> tuple:
        """Add context to log message."""
        extra = self.extra or {}
        context_str = " ".join(f"[{k}={v}]" for k, v in extra.items())
        if context_str:
            msg = f"{context_str} {msg}"
        return msg, kwargs


def create_contextual_logger(
    name: str,
    **context
) -> LoggerAdapter:
    """
    Create a logger with contextual information.

    Args:
        name: Logger name
        **context: Key-value pairs to include in all log messages

    Returns:
        Logger adapter with context
    """
    logger = get_logger(name)
    return LoggerAdapter(logger, context)
