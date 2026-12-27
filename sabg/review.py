"""Ручная проверка численных результатов. Исходные предсказания остаются в results.jsonl."""

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from .export import Run, _group_summary, report_sheets, write_workbook


class Review:
    """История решений для конкретного запуска, отдельно от результатов модели."""

    def __init__(self, run: Run):
        self.original = run
        self.path = run.output / "review.json"
        self.events = []
        self.excluded = set()
        self._cells = run.cells.set_index(["image_id", "cell_id"])
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["created_at"] != run.metadata["created_at"]:
                raise ValueError("История проверки принадлежит другому запуску")
            for event in data["events"]:
                key = (event["image_id"], event["cell_id"])
                if self._signature(key) != event["signature"]:
                    raise ValueError(f"Изменилась исходная клетка {key}. Проверьте историю.")
                self._apply(event)
        self._summarize()

    def _signature(self, key: tuple[str, int]) -> str:
        if key not in self._cells.index:
            raise ValueError(f"Нет исходной клетки {key}")
        row = self._cells.loc[key]
        fields = ["x_min", "y_min", "x_max", "y_max", "area_px", "confidence"]
        return sha256(row[fields].to_json(double_precision=15).encode()).hexdigest()

    def _apply(self, event: dict) -> None:
        key = (event["image_id"], event["cell_id"])
        if event["excluded"]:
            self.excluded.add(key)
        else:
            self.excluded.discard(key)
        self.events.append(event)

    def toggle(self, image_id: str, cell_id: int, reason: str = "") -> None:
        """Исключить клетку или вернуть её в расчёт с тем же номером и масками."""
        key = image_id, int(cell_id)
        event = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "image_id": image_id,
            "cell_id": int(cell_id),
            "excluded": key not in self.excluded,
            "reason": reason.strip(),
            "signature": self._signature(key),
        }
        data = {"created_at": self.original.metadata["created_at"], "events": self.events + [event]}
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)
        self._apply(event)
        self._summarize()

    def _summarize(self) -> None:
        raw = self.original
        self.flagged = raw.cells.assign(excluded=self._cells.index.isin(self.excluded))
        if not self.excluded:
            self.current = raw
            return
        cells = raw.cells.loc[~self.flagged.excluded].copy()
        images = raw.images.copy()
        grouped = cells.groupby("image_id")["relative_dominance"]
        for key, values in (("cell_count", grouped.size()), ("measured_cell_count", grouped.count())):
            images[key] = images.image_id.map(values).fillna(0).astype(int)
        images["mean_relative_dominance"] = images.image_id.map(grouped.mean())
        self.current = replace(raw, cells=cells, images=images, groups=_group_summary(images))

    @property
    def history(self) -> pd.DataFrame:
        columns = ["time_utc", "image_id", "cell_id", "excluded", "reason"]
        return pd.DataFrame(self.events, columns=columns)

    def export(self, path: Path) -> None:
        """В книге видны итог, исходные значения всех клеток и история решений."""
        if path.suffix.lower() != ".xlsx":
            raise ValueError("Для книги проверки выберите файл с расширением .xlsx")
        if path.resolve() == (self.original.output / "results.xlsx").resolve():
            raise ValueError("Выберите отдельное имя для проверенной книги")
        sheets = report_sheets(self.current)
        sheets["Summary"]["excluded"] = len(self.excluded)
        sheets["Cells"] = self.flagged
        sheets["History"] = self.history
        sheets["Original"] = pd.DataFrame([self.original.summary])
        write_workbook(path, sheets)
