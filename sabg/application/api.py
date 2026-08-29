from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from threading import RLock

from sabg.batch_processing import DiagnosticsMode, ImageTaskOutcome
from sabg.config.app import AppConfig
from sabg.image_analysis import ImageAnalysisResult, ImageInput

from .service import AnalysisService

_DEFAULT_CONFIG_PATH = Path(__file__).parents[1] / "config" / "default.yaml"
_service: AnalysisService | None = None
_service_lock = RLock()


def configure(
    config: AppConfig | str | Path | None = None,
) -> AnalysisService:
    """Создаёт и запоминает сервис для функционального API."""
    from sabg.bootstrap import build_application
    from sabg.config.loader import load_app_config

    resolved_config = (
        config
        if isinstance(config, AppConfig)
        else load_app_config(config or _DEFAULT_CONFIG_PATH)
    )

    service = build_application(resolved_config)

    global _service
    with _service_lock:
        _service = service

    return service


def get_service() -> AnalysisService:
    """Возвращает общий сервис, лениво создавая его при необходимости."""
    with _service_lock:
        if _service is not None:
            return _service

        return configure()


def analyze_image(
    image: ImageInput,
    *,
    include_diagnostic: bool | None = None,
    export: bool | None = None,
    output_directory: str | Path | None = None,
) -> ImageAnalysisResult:
    return get_service().analyze_image(
        image,
        include_diagnostic=include_diagnostic,
        export=export,
        output_directory=output_directory,
    )


def analyze_image_path(
    path: str | Path,
    *,
    include_diagnostic: bool | None = None,
    export: bool | None = None,
    output_directory: str | Path | None = None,
) -> ImageAnalysisResult:
    return get_service().analyze_image_path(
        path,
        include_diagnostic=include_diagnostic,
        export=export,
        output_directory=output_directory,
    )


def iter_images(
    images: Iterable[ImageInput],
    *,
    include_diagnostic: bool | None = None,
    export: bool | None = None,
    output_directory: str | Path | None = None,
) -> Iterator[ImageAnalysisResult]:
    return get_service().iter_images(
        images,
        include_diagnostic=include_diagnostic,
        export=export,
        output_directory=output_directory,
    )


def iter_folder(
    folder_path: str | Path,
    *,
    include_diagnostic: bool | None = None,
    export: bool | None = None,
    output_directory: str | Path | None = None,
) -> Iterator[ImageAnalysisResult]:
    return get_service().iter_folder(
        folder_path,
        include_diagnostic=include_diagnostic,
        export=export,
        output_directory=output_directory,
    )


def iter_path(
    path: str | Path,
    *,
    include_diagnostic: bool | None = None,
    export: bool | None = None,
    output_directory: str | Path | None = None,
) -> Iterator[ImageAnalysisResult]:
    return get_service().iter_path(
        path,
        include_diagnostic=include_diagnostic,
        export=export,
        output_directory=output_directory,
    )


def iter_batch_folder(
    folder_path: str | Path,
    *,
    output_directory: str | Path,
    diagnostics_mode: DiagnosticsMode | None = None,
) -> Iterator[ImageTaskOutcome]:
    return get_service().iter_batch_folder(
        folder_path,
        output_directory=output_directory,
        diagnostics_mode=diagnostics_mode,
    )
