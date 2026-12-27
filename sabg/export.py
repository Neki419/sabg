"""Запись результатов на диск и сводные таблицы без повторного анализа."""

from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import __version__
from .config import Config, load_config
from .structures import Cell, ImageResult, RegionMetrics

REGION_FIELDS = [f.name for f in fields(RegionMetrics)]
CELL_COLUMNS = [
    "image_id", "cell_id", "class_label", "confidence",
    "x_min", "y_min", "x_max", "y_max", "area_px", "background_status",
    "background_pixel_count", "background_candidate_pixel_count", "background_coverage_ratio",
    "analysis_status",
    *(f"cell_{key}" for key in REGION_FIELDS),
    *(f"background_{key}" for key in REGION_FIELDS),
    "absolute_excess", "relative_dominance",
]


def cell_record(image_id: str, cell: Cell) -> dict:
    """Сохранить прежние 26 столбцов, включая измерения обеих областей."""
    metrics = cell.metrics
    if metrics is None:
        raise ValueError(f"Для клетки {cell.id} ещё не рассчитаны метрики")
    x_min, y_min, x_max, y_max = cell.box
    row = {
        "image_id": image_id,
        "cell_id": cell.id,
        "class_label": cell.class_label,
        "confidence": cell.confidence,
        "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max,
        "area_px": cell.area,
        "background_status": cell.background_status,
        "background_pixel_count": metrics.background.total_pixel_count if metrics.background else None,
        "background_candidate_pixel_count": cell.background_candidate_pixel_count,
        "background_coverage_ratio": cell.background_coverage_ratio,
        "analysis_status": "complete" if metrics.background else "background_unavailable",
        "absolute_excess": metrics.absolute_excess,
        "relative_dominance": metrics.relative_dominance,
    }
    for prefix, region in (("cell", metrics.cell), ("background", metrics.background)):
        for name in REGION_FIELDS:
            row[f"{prefix}_{name}"] = getattr(region, name, None)
    return row


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Не удалось сохранить {path}")
    path.write_bytes(encoded.tobytes())


def save_artifacts(result: ImageResult, output: Path, relative: Path) -> list[str]:
    """Сохранить выбранные изображения и точные маски. Оставить расширение исходника."""
    settings = result.config.output
    extension = settings.image_format
    paths = []
    if settings.save_masks:
        path = output / "masks" / f"{relative}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"score_map": result.score_map}
        for cell in result.cells:
            arrays[f"mask_{cell.id}"] = cell.mask
            arrays[f"analysis_{cell.id}"] = cell.analysis_mask
            if cell.background_mask is not None:
                arrays[f"background_{cell.id}"] = cell.background_mask
        np.savez_compressed(path, **arrays)
        paths.append(path)

    if settings.save_overlay:
        path = output / "overlays" / f"{relative}.{extension}"
        _write_image(path, result.render("segmentation"))
        paths.append(path)
    if settings.diagnostics != "none":
        views = ["all"]
        if settings.diagnostics == "full":
            from .visualization import PANELS

            views.extend(PANELS)
        for view in views:
            path = output / "diagnostics" / relative / f"{view}.{extension}"
            _write_image(path, result.render(view))
            paths.append(path)
    return [path.relative_to(output).as_posix() for path in paths]


def _read_settings(output: Path) -> tuple[Config, dict]:
    config = load_config(output / "config.yaml")
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if metadata["config_sha256"] != sha256(config.model_dump_json().encode()).hexdigest():
        raise ValueError("Сохранённый config.yaml изменён. Для новых параметров нужен новый запуск.")
    return config, metadata


def prepare_output(
    output: Path, config: Config, *, source: str, kind: str, model_info: dict, resume: bool = False
) -> None:
    """Отделить новый эксперимент от продолжения с теми же входами и настройками."""
    identity = {"version": __version__, "kind": kind, "source": source, "model": model_info}
    metadata_path = output / "metadata.json"
    if resume:
        original, metadata = _read_settings(output)
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError("Изменились источник, модель или версия SABG. Начните новый запуск.")
        if original != config:
            raise ValueError("Изменились параметры анализа. Выберите новую папку результатов.")
        # После прерывания последняя строка могла остаться недописанной.
        journal = output / "results.jsonl"
        if journal.stat().st_size:
            with journal.open("rb") as file:
                file.seek(-1, 2)
                interrupted = file.read() != b"\n"
            if interrupted:
                _replace_records(output, read_records(output))
        return

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"В {output} уже есть данные. Укажите новую папку или resume=True.")
    config.save(output / "config.yaml")
    identity["config_sha256"] = sha256(config.model_dump_json().encode()).hexdigest()
    identity["created_at"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "results.jsonl").touch()


def append_record(output: Path, task: dict, *, result=None, error=None, duration_seconds=0.0):
    """После каждого файла закрыть строку журнала, независимо от форматов отчёта."""
    record = {
        "task": task,
        "duration_seconds": duration_seconds,
        "status": "failed" if error is not None else "completed",
    }
    if error is not None:
        record["error"] = str(error)
    else:
        record["diagnostics"] = save_artifacts(result, output, Path(task["relative_path"]))
        record["result"] = {
            **result.summary,
            "rejected_by_reason": result.rejected,
            "cells": [cell_record(result.image_id, cell) for cell in result.cells],
        }
    with (output / "results.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_records(output: Path) -> dict[str, dict]:
    """Последняя попытка для каждого файла. Оборванная последняя строка не завершена."""
    records = {}
    with (output / "results.jsonl").open("rb") as file:
        for line in file:
            if line.endswith(b"\n"):
                record = json.loads(line)
                records[record["task"]["task_id"]] = record
    return records


def _replace_records(output: Path, records: dict) -> None:
    """Оставить по одной целой строке на снимок, включая последнюю ошибку."""
    temporary = output / "results.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        for record in records.values():
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output / "results.jsonl")


def _group_summary(images: pd.DataFrame) -> pd.DataFrame:
    """Показать обе схемы усреднения, исключив неопределённые значения."""
    columns = [
        "group_id", "image_count", "measured_image_count", "cell_count",
        "measured_cell_count", "mean_by_image", "mean_by_cell",
    ]
    rows = []
    for group_id, group in images.groupby("group_id", sort=True):
        measured = group[group["measured_cell_count"] > 0]
        means = measured["mean_relative_dominance"]
        counts = measured["measured_cell_count"]
        rows.append({
            "group_id": group_id,
            "image_count": len(group),
            "measured_image_count": len(measured),
            "cell_count": group["cell_count"].sum(),
            "measured_cell_count": counts.sum(),
            "mean_by_image": means.mean() if len(measured) else None,
            "mean_by_cell": np.average(means, weights=counts) if len(measured) else None,
        })
    return pd.DataFrame(rows, columns=columns)


@dataclass
class Run:
    """Численные результаты запуска без массива изображений и масок."""

    output: Path
    config: Config
    metadata: dict
    tasks: pd.DataFrame
    images: pd.DataFrame
    cells: pd.DataFrame
    groups: pd.DataFrame

    @property
    def errors(self) -> pd.DataFrame:
        return self.tasks[self.tasks["status"] == "failed"]

    @property
    def summary(self) -> dict:
        measured_images = self.images["mean_relative_dominance"].dropna()
        measured_cells = self.cells["relative_dominance"].dropna()
        return {
            "images": len(self.images),
            "failed": len(self.errors),
            "empty_images": int((self.images["cell_count"] == 0).sum()),
            "cells": len(self.cells),
            "measured_images": len(measured_images),
            "measured_cells": len(measured_cells),
            "mean_by_image": float(measured_images.mean()) if len(measured_images) else None,
            "mean_by_cell": float(measured_cells.mean()) if len(measured_cells) else None,
        }


def load_run(output: str | Path) -> Run:
    """Открыть готовый или прерванный анализ по журналу без загрузки модели."""
    output = Path(output).expanduser()
    config, metadata = _read_settings(output)
    tasks, images, cells = [], [], []
    for record in read_records(output).values():
        task = record["task"]
        tasks.append({
            **task, "status": record["status"], "duration_seconds": record["duration_seconds"],
            "error": record.get("error"),
        })
        if record["status"] == "completed":
            result = record["result"]
            cells.extend(result.pop("cells"))
            images.append({"group_id": task["group_id"], **result})

    tasks = pd.DataFrame(tasks, columns=[
        "task_id", "status", "image_path", "relative_path", "group_id", "sha256",
        "duration_seconds", "error",
    ])
    images = pd.DataFrame(images, columns=[
        "image_id", "group_id", "width_px", "height_px", "cell_count", "measured_cell_count",
        "mean_relative_dominance", "rejected_count", "rejected_by_reason",
    ])
    return Run(
        output=output,
        config=config,
        metadata=metadata,
        tasks=tasks,
        images=images,
        cells=pd.DataFrame(cells, columns=CELL_COLUMNS),
        groups=_group_summary(images),
    )


def write_reports(output: Path) -> Run:
    """Построить все таблицы из одного журнала, включая ранее выполненные задачи."""
    run = load_run(output)
    with (output / "results.jsonl").open("rb") as file:
        attempts = sum(1 for _ in file)
    if attempts > len(run.tasks):
        _replace_records(output, read_records(output))
    tables = {"Groups": run.groups, "Images": run.images, "Cells": run.cells, "Tasks": run.tasks}
    if run.config.output.save_csv:
        for name, frame in tables.items():
            frame.to_csv(output / f"{name.lower()}.csv", index=False)

    if run.config.output.save_excel:
        write_workbook(output / "results.xlsx", report_sheets(run))
    return run


def report_sheets(run: Run) -> dict[str, pd.DataFrame]:
    settings = pd.json_normalize(run.config.model_dump(mode="json")).T.reset_index()
    settings.columns = ["parameter", "value"]
    return {
        "Summary": pd.DataFrame([run.summary]),
        "Groups": run.groups,
        "Images": run.images,
        "Cells": run.cells,
        "Settings": settings,
        "Errors": run.errors,
    }


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
            sheet = writer.sheets[name]
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                # Имена файлов и сообщения об ошибках являются текстом, даже начиная с "=".
                for cell in column:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                width = max(len(str(cell.value)) for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = min(60, width + 3)


def save_image_result(result: ImageResult, output: Path) -> Run:
    source = str(result.source_path or result.image_id)
    output = output.expanduser().resolve()
    config = result.config.model_copy(deep=True)
    config.output.directory = output
    prepare_output(output, config, source=source, kind="image", model_info=result.model_info)
    name = Path(result.image_id).name
    task = {
        "task_id": result.image_id, "relative_path": name if name not in ("", "..") else "image",
        "image_path": source, "group_id": ".",
    }
    append_record(output, task, result=result)
    return write_reports(output)
