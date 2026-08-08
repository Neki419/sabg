from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from .context import get_log_context


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str | None = None,
    exc_info: bool = False,
    **fields: Any,
) -> None:
    """Записывает одно структурированное событие."""
    if not logger.isEnabledFor(level):
        return

    event_fields = _normalize(
        {
            **get_log_context(),
            **fields,
        }
    )

    logger.log(
        level,
        message or event,
        extra={
            "event": event,
            "event_fields": event_fields,
        },
        exc_info=exc_info,
    )


def _normalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalize(value.model_dump(mode="json"))

    if is_dataclass(value) and not isinstance(value, type):
        return _normalize(asdict(value))

    if isinstance(value, Mapping):
        return {
            str(_normalize(key)): _normalize(item)
            for key, item in value.items()
            if item is not None
        }

    if isinstance(value, (tuple, list, set, frozenset)):
        return [
            _normalize(item)
            for item in value
        ]

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return value.item()

    return value
