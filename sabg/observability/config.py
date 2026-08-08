from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from sabg.config.base import ConfigModel


class LogFormat(StrEnum):
    CONSOLE = "console"
    JSON = "json"


class LoggingConfig(ConfigModel):
    """Настройки журналирования SABG."""

    level: str = Field(
        default="INFO",
        description="Минимальный уровень сообщений.",
    )
    format: LogFormat = Field(
        default=LogFormat.CONSOLE,
        description="Формат сообщений: console или json.",
    )
    log_stage_statistics: bool = Field(
        default=True,
        description="Выводить агрегаты отдельных этапов.",
    )
    log_image_statistics: bool = Field(
        default=True,
        description="Выводить итоговую статистику изображений.",
    )
    slow_image_threshold_ms: float = Field(
        default=5_000.0,
        gt=0.0,
        description="Порог предупреждения о медленном анализе изображения.",
    )
    maximum_logged_items: int = Field(
        default=20,
        ge=0,
        description="Максимальное число идентификаторов в одном сообщении.",
    )
