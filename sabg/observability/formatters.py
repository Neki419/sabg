from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any


class JsonEventFormatter(logging.Formatter):
    """Форматирует событие одной JSON-строкой."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "event_fields", {}))

        if record.exc_info:
            payload["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )


class ConsoleEventFormatter(logging.Formatter):
    """Компактный человекочитаемый формат структурированных событий."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", record.getMessage())
        fields = getattr(record, "event_fields", {})

        parts = [
            _timestamp(record),
            record.levelname,
            event,
        ]

        message = record.getMessage()
        if message and message != event:
            parts.append(message)

        if fields:
            parts.extend(
                f"{key}={_format_value(value)}"
                for key, value in sorted(fields.items())
            )

        if record.exc_info:
            parts.append(self.formatException(record.exc_info))

        return " ".join(parts)


def _timestamp(record: logging.LogRecord) -> str:
    return (
        datetime
        .fromtimestamp(record.created, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
