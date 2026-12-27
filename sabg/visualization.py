"""Отрисовка готовых результатов. Все панели и цвета хранятся в RGB."""

import cv2
import numpy as np

from .config import VisualizationConfig
from .structures import ImageResult

PANELS = {
    "segmentation": "Detection",
    "background": "Analysis regions",
    "score_map": "Pixel score",
    "dominance": "Relative dominance",
}
PINK = (255, 0, 200)
YELLOW = (255, 220, 0)
ORANGE = (255, 120, 0)
RED = (255, 40, 40)
WHITE = (255, 255, 255)
GRAY = (120, 120, 120)
INFERNO = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_INFERNO)[:, 0, ::-1]


def _outline(panel, mask, color, thickness):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, contours, -1, color, thickness)


def _text(panel, text, position, config):
    args = (panel, text, position, cv2.FONT_HERSHEY_SIMPLEX, config.font_scale)
    cv2.putText(*args, (0, 0, 0), config.font_thickness_px + 2, cv2.LINE_AA)
    cv2.putText(*args, WHITE, config.font_thickness_px, cv2.LINE_AA)


def _label(panel, cell, config, view):
    parts = []
    if config.draw_cell_ids:
        parts.append(str(cell.id))
    if config.draw_confidence and view == "segmentation":
        parts.append(f"c={cell.confidence:.2f}")
    if config.draw_relative_dominance and view in ("segmentation", "dominance"):
        value = cell.metrics.relative_dominance
        parts.append("d=n/a" if value is None else f"d={value:.4g}")
    if parts:
        moments = cv2.moments(cell.analysis_mask.astype(np.uint8), binaryImage=True)
        x = int(moments["m10"] / moments["m00"])
        y = int(moments["m01"] / moments["m00"])
        text = " ".join(parts)
        (w, h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, config.font_scale, config.font_thickness_px
        )
        right_margin = 32 if view in ("score_map", "dominance") else 4
        x = max(4, min(x - w // 2, panel.shape[1] - w - right_margin))
        y = max(h + 3, min(y + h // 2, panel.shape[0] - baseline - 3))
        _text(panel, text, (x, y), config)


def _regions(result, config):
    panel = result.image.copy()
    # Накладываем заливку фона один раз даже при пересечении колец.
    background = np.zeros(result.score_map.shape, dtype=bool)
    analysis = np.zeros_like(background)
    for cell in result.cells:
        analysis |= cell.analysis_mask
        if cell.background_mask is not None:
            background |= cell.background_mask
    colors = panel.copy()
    colors[background] = ORANGE
    colors[analysis] = YELLOW
    alpha = config.overlay_alpha
    return cv2.addWeighted(panel, 1 - alpha, colors, alpha, 0)


def _dominance(result, maximum):
    panel = np.zeros_like(result.image)
    for cell in sorted(result.cells, key=lambda c: c.confidence):
        value = cell.metrics.relative_dominance
        color = GRAY if value is None else INFERNO[round(min(value / maximum, 1) * 255)]
        panel[cell.analysis_mask] = color
    return panel


def _scale(panel, maximum, config):
    height, width = panel.shape[:2]
    if height < 100 or width < 160:
        return
    size = min(height - 48, max(64, height // 4))
    indexes = np.linspace(255, 0, size).astype(np.uint8)
    panel[24:24 + size, -24:-10] = INFERNO[indexes, None]
    _text(panel, f"{maximum:.3g}", (width - 100, 20), config)
    _text(panel, "0", (width - 30, size + 44), config)


def _panel(result, view, config, *, draw_scale=True):
    if view == "original":
        return result.image.copy()
    if view == "segmentation":
        panel = result.image.copy()
    elif view == "background":
        panel = _regions(result, config)
    elif view == "score_map":
        panel = INFERNO[np.rint(result.score_map * 255).astype(np.uint8)]
    elif view == "dominance":
        panel = _dominance(result, config.dominance_max)
    else:
        raise ValueError(f"Неизвестный вид {view!r}. Доступны original, all, {', '.join(PANELS)}")

    thickness = config.contour_thickness_px
    for cell in result.cells:
        if view == "segmentation":
            _outline(panel, cell.mask, PINK, thickness)
        elif view == "background":
            if cell.background_mask is not None:
                _outline(panel, cell.background_mask, ORANGE, thickness)
            _outline(panel, cell.mask, PINK if cell.background_mask is not None else RED, thickness)
            _outline(panel, cell.analysis_mask, YELLOW, thickness)
        else:
            missing = view == "dominance" and cell.background_mask is None
            _outline(panel, cell.analysis_mask, RED if missing else WHITE, thickness)
        _label(panel, cell, config, view)

    if draw_scale and view in ("score_map", "dominance"):
        _scale(panel, config.dominance_max if view == "dominance" else 1, config)
    if not result.cells:
        _text(panel, "NO CELLS", (8, panel.shape[0] // 2), config)
    return panel


def _board(result, config):
    height, width = result.image.shape[:2]
    scale = min(1.0, config.maximum_panel_side_px / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    gap, title = config.board_gap_px, config.title_height_px
    board = np.full((2 * (h + title) + gap, 2 * w + gap, 3), 28, dtype=np.uint8)
    # При уменьшении снимка подписи должны оставаться читаемыми.
    panel_style = config.model_copy(update={
        "font_scale": config.font_scale / scale,
        "font_thickness_px": round(config.font_thickness_px / scale),
        "contour_thickness_px": round(config.contour_thickness_px / scale),
    })
    for index, (view, name) in enumerate(PANELS.items()):
        panel = _panel(result, view, panel_style, draw_scale=False)
        x = index % 2 * (w + gap)
        y = index // 2 * (h + title + gap)
        _text(board, name, (x + 8, y + title - 8), config)
        if view in ("score_map", "dominance") and w >= 500:
            maximum = config.dominance_max if view == "dominance" else 1
            start = x + w - 240
            middle = y + title // 2
            board[middle - 5:middle + 5, start:start + 128] = INFERNO[::2]
            _text(board, "0", (start - 24, middle + 7), config)
            _text(board, f"{maximum:.3g}", (start + 138, middle + 7), config)
        board[y + title:y + title + h, x:x + w] = cv2.resize(
            panel, (w, h), interpolation=cv2.INTER_AREA
        )
    return board


def render(result: ImageResult, view: str = "all", **options) -> np.ndarray:
    """Сформировать одну панель или доску 2 × 2, временно переопределив стиль."""
    defaults = result.config.visualization.model_dump()
    config = VisualizationConfig(**(defaults | options))
    return _board(result, config) if view == "all" else _panel(result, view, config)


def show(result: ImageResult, view: str = "all", *, figsize=(12, 8), **options):
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(render(result, view, **options))
    ax.set_title(result.image_id)
    ax.axis("off")
    plt.show()
    return figure, ax


def plot_cell_metric(result: ImageResult, metric="relative_dominance", *, figsize=(12, 5), ax=None):
    """Показать выбранный столбец таблицы по номерам клеток."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    data = result.to_dataframe().dropna(subset=[metric])
    ax.scatter(data.cell_id, data[metric])
    ax.set(xlabel="Cell ID", ylabel=metric, title=result.image_id)
    return ax.figure, ax


def plot_dominance_distribution(
    result: ImageResult, metric="relative_dominance", *, bins=20, figsize=(9, 6), ax=None
):
    """Построить гистограмму измеренных значений."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.hist(result.to_dataframe()[metric].dropna(), bins=bins)
    ax.set(xlabel=metric, ylabel="Cell count", title=result.image_id)
    return ax.figure, ax
