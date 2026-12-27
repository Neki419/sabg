"""Последовательный анализ папки с сохранением результата каждого снимка."""

from datetime import datetime
from hashlib import file_digest
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from tqdm.auto import tqdm

from .config import OutputConfig
from .export import Run, append_record, prepare_output, read_records, write_reports


def _find_images(root: Path, settings: OutputConfig) -> list[Path]:
    if not root.is_dir():
        raise NotADirectoryError(root)
    extensions = {suffix.lower() for suffix in settings.allowed_extensions}
    paths = []
    for current, dirs, names in os.walk(root):
        if "metadata.json" in names and "results.jsonl" in names:
            dirs.clear()
            continue
        paths.extend(Path(current) / name for name in names if Path(name).suffix.lower() in extensions)
        if not settings.recursive:
            break
    if not paths:
        raise ValueError(f"В {root} нет подходящих изображений")
    return sorted(paths)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _resume(output: Path, root: Path, paths: list[Path]) -> set[str]:
    """Проверить прежние входные файлы до записи. Незавершённые задачи запустить заново."""
    previous = read_records(output)
    names = {path.relative_to(root).as_posix() for path in paths}
    completed = set()
    for name, record in previous.items():
        if record["status"] != "completed":
            continue
        if name not in names or _sha256(root / name) != record["task"]["sha256"]:
            raise ValueError(f"Изменился исходный файл {name}. Начните новый запуск.")
        if all((output / path).is_file() for path in record["diagnostics"]):
            completed.add(name)

    # Одно успешное измерение на файл. Удаляем оборванный хвост через атомарную замену.
    temporary = output / "results.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        for name, record in previous.items():
            if name in completed:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output / "results.jsonl")
    return completed


def _analyze_one(analyzer, path: Path, root: Path, output: Path, settings: OutputConfig, logger):
    started = perf_counter()
    relative = path.relative_to(root)
    name = relative.as_posix()
    group = Path(*relative.parent.parts[:settings.group_depth]).as_posix()
    task = {
        "task_id": name, "image_path": str(path), "relative_path": name, "group_id": group,
    }
    try:
        task["sha256"] = _sha256(path)
        result = analyzer.analyze_image(path, image_id=name)
    except Exception as error:
        logger.exception("Ошибка анализа %s", name)
        append_record(output, task, error=error, duration_seconds=perf_counter() - started)
        if not settings.continue_on_error:
            raise
        return

    # Ошибка записи должна прервать запуск, иначе можно потерять все следующие результаты.
    append_record(output, task, result=result, duration_seconds=perf_counter() - started)
    logger.info("%s — клеток %d", name, result.cell_count)


def analyze_folder(
    analyzer, folder, *, output=None, recursive=None, resume=False, progress=True
) -> Run:
    root = Path(folder).expanduser().resolve()
    config = analyzer.config.model_copy(deep=True)
    settings = config.output
    if recursive is not None:
        settings.recursive = recursive
    paths = _find_images(root, settings)

    if output is None:
        if resume:
            raise ValueError("Для продолжения укажите папку предыдущего запуска в output")
        output = settings.directory / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output = Path(output).expanduser().resolve()
    settings.directory = output
    prepare_output(
        output, config, source=str(root), kind="folder", model_info=analyzer.model_info, resume=resume
    )
    done = _resume(output, root, paths) if resume else set()

    logger = logging.Logger("sabg.batch", level=logging.INFO)
    handler = logging.FileHandler(output / "analysis.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("Найдено %d снимков, ранее обработано %d", len(paths), len(done))
        for path in tqdm(paths, unit="снимок", disable=not progress):
            if path.relative_to(root).as_posix() not in done:
                _analyze_one(analyzer, path, root, output, settings, logger)
        run = write_reports(output)
        logger.info("Завершено %s", run.summary)
        return run
    finally:
        handler.close()
