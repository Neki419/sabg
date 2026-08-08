from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from sabg.observability.events import log_event

from .app import AppConfig
from .errors import ConfigLoadingError


def load_app_config(
    path: str | Path,
) -> AppConfig:
    """Загружает и проверяет конфигурацию приложения из YAML."""
    config_path = Path(path)
    logger = logging.getLogger(__name__)

    if not config_path.is_file():
        log_event(
            logger,
            logging.ERROR,
            "config.loading.not_found",
            config_path=config_path,
        )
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
        log_event(
            logger,
            logging.ERROR,
            "config.loading.invalid_yaml",
            config_path=config_path,
        )
        raise ConfigLoadingError(
            f"Некорректный YAML в файле {config_path}.",
            config_path=config_path,
        ) from error
    except OSError as error:
        log_event(
            logger,
            logging.ERROR,
            "config.loading.read_failed",
            config_path=config_path,
        )
        raise ConfigLoadingError(
            f"Не удалось прочитать файл {config_path}.",
            config_path=config_path,
        ) from error

    if raw_config is None:
        raw_config = {}

    if not isinstance(raw_config, Mapping):
        log_event(
            logger,
            logging.ERROR,
            "config.loading.invalid_root",
            config_path=config_path,
        )
        raise ConfigLoadingError(
            "Корнем конфигурационного файла должен быть объект YAML.",
            config_path=config_path,
        )

    config = AppConfig.model_validate(raw_config)

    log_event(
        logger,
        logging.INFO,
        "config.loading.completed",
        config_path=config_path,
    )

    return config
