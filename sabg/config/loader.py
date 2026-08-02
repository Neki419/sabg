from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .app import AppConfig
from .errors import ConfigLoadingError


def load_app_config(
    path: str | Path,
) -> AppConfig:
    """Загружает и проверяет конфигурацию приложения из YAML."""
    config_path = Path(path)

    if not config_path.is_file():
        raise ConfigLoadingError(
            f"Конфигурационный файл не найден: {config_path}.",
            config_path=config_path,
        )

    try:
        with config_path.open(
            mode="r",
            encoding="utf-8",
        ) as file:
            raw_config: Any = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ConfigLoadingError(
            f"Некорректный YAML в файле {config_path}.",
            config_path=config_path,
        ) from error
    except OSError as error:
        raise ConfigLoadingError(
            f"Не удалось прочитать файл {config_path}.",
            config_path=config_path,
        ) from error

    if raw_config is None:
        raw_config = {}

    if not isinstance(raw_config, Mapping):
        raise ConfigLoadingError(
            "Корнем конфигурационного файла должен быть объект YAML.",
            config_path=config_path,
        )

    return AppConfig.model_validate(raw_config)