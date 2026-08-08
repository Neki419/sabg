from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_log_context: ContextVar[dict[str, Any]] = ContextVar(
    "sabg_log_context",
    default={},
)


def get_log_context() -> dict[str, Any]:
    return dict(_log_context.get())


@contextmanager
def logging_context(**values: Any) -> Iterator[None]:
    """Временно добавляет поля ко всем логам текущего выполнения."""
    current = _log_context.get()
    updated = {
        **current,
        **{
            key: value
            for key, value in values.items()
            if value is not None
        },
    }
    token = _log_context.set(updated)

    try:
        yield
    finally:
        _log_context.reset(token)
