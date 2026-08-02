from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ConfigModel(BaseModel):
    """Базовый класс всех конфигурационных моделей SABG."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )