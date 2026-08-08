from __future__ import annotations

import logging
import sys

from .config import LogFormat, LoggingConfig
from .context import logging_context
from .events import log_event
from .formatters import (
    ConsoleEventFormatter,
    JsonEventFormatter,
)


def configure_logging(config: LoggingConfig) -> None:
    """Настраивает корневой logger для структурированных событий."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonEventFormatter()
        if config.format == LogFormat.JSON
        else ConsoleEventFormatter()
    )

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(
        getattr(logging, config.level.upper(), logging.INFO)
    )


__all__ = [
    "LogFormat",
    "LoggingConfig",
    "configure_logging",
    "log_event",
    "logging_context",
]
