"""Одна серия на диске. Интерфейс держит в памяти маски только открытого снимка."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from ..analyzer import Analyzer, load_image
from ..background import find_backgrounds
from ..batch import file_sha256, find_images, image_task
from ..config import Config
from ..export import Run, append_record, load_run, prepare_output, write_reports
from ..metrics import calculate_cell_metrics
from ..review import Review
from ..structures import Cell, ImageResult


class Engine:
    """Повторно использовать веса при смене папки или порогов."""

    def __init__(self, factory=Analyzer):
        self.factory = factory
        self.analyzer = None
        self.settings = None

    def get(self, config: Config) -> Analyzer:
        if self.settings != config.model:
            self.analyzer = self.factory(config)
            self.settings = config.model.model_copy()
        else:
            previous = self.analyzer.config.model
            self.analyzer.config = config.model_copy(deep=True)
            self.analyzer.config.model = previous
        return self.analyzer


def load_masks(run: Run, name: str, path: Path, image: np.ndarray, archive: Path) -> ImageResult:
    """Восстановить измерение из NPZ, без запуска модели и без перенумерации клеток."""
    cells = []
    with np.load(archive, allow_pickle=False) as arrays:
        score = arrays["score_map"]
        if score.shape != image.shape[:2]:
            raise ValueError("Размер сохранённой карты не совпадает с изображением")
        for row in run.cells[run.cells.image_id == name].itertuples():
            n = row.cell_id
            has_bg = row.background_status == "available"
            cells.append(Cell(
                id=n, confidence=row.confidence, class_label=row.class_label,
                box=(row.x_min, row.y_min, row.x_max, row.y_max),
                mask=arrays[f"mask_{n}"], analysis_mask=arrays[f"analysis_{n}"],
                background_mask=arrays[f"background_{n}"] if has_bg else None,
                background_status=row.background_status,
                background_candidate_pixel_count=int(row.background_candidate_pixel_count) if has_bg else None,
                background_coverage_ratio=row.background_coverage_ratio if has_bg else None,
            ))
    calculate_cell_metrics(cells, score, run.config.metrics)
    rejected = run.images.loc[run.images.image_id == name, "rejected_by_reason"].iloc[0]
    return ImageResult(name, image, cells, score, run.config, rejected, run.metadata["model"], path)


class Session:
    def __init__(self, root: Path, config: Config, engine: Engine, *, run: Run | None = None):
        self.root = root.resolve()
        self.config = config.model_copy(deep=True)
        self.engine = engine
        self.run = None
        self.review = None
        self.output = None
        self.done = set()
        if run is None:
            self.paths = find_images(self.root, self.config.output)
        else:
            self.config.output.directory = run.output.parent
            self._use_run(run)
            self.paths = self._saved_paths(run)

    @classmethod
    def open(cls, output: Path, engine: Engine):
        run = load_run(output.resolve())
        root = Path(run.metadata["source"])
        if not root.is_absolute():
            root = run.output / root
        if run.metadata["kind"] == "image":
            root = root.parent
        return cls(root, run.config, engine, run=run)

    def _saved_paths(self, run: Run) -> list[Path]:
        if run.metadata["kind"] == "image":
            return [Path(run.metadata["source"])]
        paths = {self.root / name for name in run.tasks.relative_path}
        if self.root.is_dir():
            try:
                paths.update(find_images(self.root, self.config.output))
            except ValueError:
                # Можно изучать таблицы и при недоступных исходных снимках.
                pass
        return sorted(paths)

    def _use_run(self, run: Run):
        self.review = Review(run)
        self.run = run
        self.output = run.output
        self.done = set(run.images.image_id)

    def name(self, path: Path) -> str:
        if self.run and self.run.metadata["kind"] == "image":
            return self.run.images.image_id.iloc[0]
        return path.relative_to(self.root).as_posix()

    def _directory(self):
        return self.config.output.directory.expanduser().resolve() / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )

    def read(self, path: Path):
        """Вернуть исходник и результат, если снимок уже был обработан."""
        path = path.parent.resolve() / path.name
        name = self.name(path)
        if name not in self.done:
            return load_image(path), None
        task = self.run.tasks[self.run.tasks.task_id == name].iloc[0]
        if isinstance(task.sha256, str) and file_sha256(path) != task.sha256:
            raise ValueError("Снимок изменён после анализа. Откройте исходную папку заново.")
        archive = self.output / "masks" / (task.relative_path + ".npz")
        if archive.is_file():
            result = load_masks(self.run, name, path, load_image(path), archive)
        else:
            # Старые запуски могли содержать только таблицы.
            result = self.engine.get(self.config).analyze_image(path, image_id=name)
        expected = self.run.cells[self.run.cells.image_id == name].reset_index(drop=True)
        actual = result.to_dataframe()
        # У целой серии и одного снимка пропуски могут иметь разный тип (NaN и None).
        if len(expected) != len(actual) or not (
            actual.eq(expected) | (actual.isna() & expected.isna())
        ).all().all():
            raise ValueError("Маски или измерения не совпадают с сохранённым запуском")
        return result.image, result

    def check_image(self, path: Path, previous: ImageResult | None = None) -> ImageResult:
        """Сохранить проверенный снимок как часть серии. Не считать его второй раз."""
        path = path.parent.resolve() / path.name
        name = self.name(path)
        if name in self.done:
            return self.read(path)[1]
        started = perf_counter()
        task = image_task(path, self.root, self.config.output)
        task["sha256"] = file_sha256(path)
        if previous is not None:
            model = self.config.model.model_copy()
            if model.device == "auto":
                model.device = previous.config.model.device
            if model != previous.config.model or self.config.segmentation != previous.config.segmentation:
                raise ValueError("Параметры сегментации или модели изменились. Нужны новые маски.")
            if previous.source_path != path.resolve() or not np.array_equal(load_image(path), previous.image):
                raise ValueError("Исходный снимок изменился. Откройте папку заново.")
            result = previous.recalculate(self.config.metrics)
            if previous.config.background != self.config.background:
                find_backgrounds(result.cells, self.config.background)
                calculate_cell_metrics(result.cells, result.score_map, self.config.metrics)
            effective = self.config.model_copy(deep=True)
            effective.model = previous.config.model.model_copy()
            result = replace(result, image_id=name, config=effective)
        else:
            result = self.engine.get(self.config).analyze_image(path, image_id=name)

        output = self.output or self._directory()
        result.config.output.directory = output
        prepare_output(
            output, result.config, source=str(self.root), kind="folder",
            model_info=result.model_info, resume=self.output is not None,
        )
        self.output = output
        append_record(output, task, result=result, duration_seconds=perf_counter() - started)
        self._use_run(write_reports(output))
        return result

    def process(self, progress, stop_requested):
        analyzer = self.engine.get(self.config)
        resume = self.output is not None
        output = self.output or self._directory()
        try:
            run = analyzer.analyze_folder(
                self.root, output=output, resume=resume,
                progress=progress, stop_requested=stop_requested,
            )
        except Exception:
            if (output / "results.jsonl").exists():
                self._use_run(load_run(output))
            raise
        self._use_run(run)
        self.paths = self._saved_paths(run)
