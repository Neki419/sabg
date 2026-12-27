"""Просмотр в координатах исходного снимка. Оба окна сравнения делят один масштаб."""

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget

from ..visualization import INFERNO
from .common import number


def rgb_image(array):
    data = np.ascontiguousarray(array, dtype=np.uint8)
    h, w = data.shape[:2]
    return QImage(data.data, w, h, data.strides[0], QImage.Format.Format_RGB888).copy()


def contour(mask):
    paths, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outline = QPainterPath()
    for path in paths:
        points = cv2.approxPolyDP(path, 0.6, True).reshape(-1, 2)
        outline.addPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in points]))
        outline.closeSubpath()
    return outline


class Viewer(QWidget):
    cell_clicked = Signal(int)
    scale_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 170)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.mode = "background"
        self.compare = self.peek = False
        self.alpha = 0.35
        self.draw_ids = True
        self.show_confidence = self.show_dominance = False
        self.maximum = 1.0
        self.thickness = 2
        self.drag = None
        self.set_data(None)

    def set_data(self, image, result=None, *, keep_view=False):
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.result = result
        self.selected = None
        self.excluded = set()
        self.image = rgb_image(image) if image is not None else QImage()
        self.paths = {}
        self.layers = {}
        self.centers = {}
        self.tags = []
        if result is not None:
            for cell in result.cells:
                n = cell.id
                self.paths[n] = (contour(cell.mask), contour(cell.analysis_mask),
                                 contour(cell.background_mask) if cell.background_mask is not None else None)
                moments = cv2.moments(cell.analysis_mask.astype(np.uint8), binaryImage=True)
                self.centers[n] = QPointF(moments["m10"]/moments["m00"], moments["m01"]/moments["m00"])
        if not keep_view:
            self.fit()
        self.update()

    def fit(self):
        self.zoom = 1.0
        self.center = QPointF(self.image.width()/2, self.image.height()/2)
        self.scale_changed.emit(self.zoom)
        self.update()

    def focus_cell(self):
        if self.selected in self.paths:
            box = self.paths[self.selected][0].boundingRect()
            self.center = box.center()
            ratio = min(self.image.width()/max(1, box.width()), self.image.height()/max(1, box.height()))
            self.zoom = min(16, max(1, ratio * 0.65))
            self._limit()
            self.scale_changed.emit(self.zoom)
            self.update()

    def _limit(self):
        for size, coord, setter in ((self.image.width(), self.center.x(), self.center.setX),
                                    (self.image.height(), self.center.y(), self.center.setY)):
            margin = size / (2 * self.zoom)
            setter(max(margin, min(size - margin, coord)))

    def panes(self):
        rect = QRectF(self.rect())
        if self.compare and self.result:
            width = (rect.width() - 3) / 2
            return [QRectF(0, 0, width, rect.height()), QRectF(width+3, 0, width, rect.height())]
        return [rect]

    def transform(self, pane):
        scale = min(pane.width()/self.image.width(), pane.height()/self.image.height()) * self.zoom
        transform = QTransform()
        transform.translate(pane.center().x(), pane.center().y())
        transform.scale(scale, scale)
        transform.translate(-self.center.x(), -self.center.y())
        return transform

    def image_point(self, pos):
        pane = next((p for p in self.panes() if p.contains(pos)), self.panes()[-1])
        return self.transform(pane).inverted()[0].map(pos)

    def wheelEvent(self, event):
        if self.image.isNull():
            return
        before = self.image_point(event.position())
        self.zoom = max(1, min(32, self.zoom * 1.2**(event.angleDelta().y()/120)))
        self.center += before - self.image_point(event.position())
        self._limit()
        self.scale_changed.emit(self.zoom)
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        if self.image.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return
        self.drag = (event.position(), QPointF(self.center))
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        pos, center = self.drag
        self.center = center - (event.position()-pos) / self.transform(self.panes()[0]).m11()
        self._limit()
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag is None:
            return
        start, _ = self.drag
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if not self.result or (event.position() - start).manhattanLength() > 5:
            return
        for rect, n in reversed(self.tags):
            if rect.contains(event.position()):
                self.cell_clicked.emit(n)
                return
        point = self.image_point(event.position())
        if not (0 <= point.x() < self.image.width() and 0 <= point.y() < self.image.height()):
            return
        for cell in self.result.cells:
            if cell.mask[int(point.y()), int(point.x())]:
                self.cell_clicked.emit(cell.id)
                return

    def _texture(self):
        if self.mode not in ("score_map", "dominance"):
            return self.image
        if self.mode not in self.layers:
            if self.mode == "score_map":
                data = INFERNO[np.rint(self.result.score_map * 255).astype(np.uint8)]
            else:
                data = np.zeros_like(self.result.image)
                for cell in reversed(self.result.cells):
                    value = cell.metrics.relative_dominance
                    color = (110, 110, 110) if value is None else INFERNO[round(min(1, value/self.maximum)*255)]
                    data[cell.analysis_mask] = color
            self.layers[self.mode] = rgb_image(data)
        return self.layers[self.mode]

    def _draw_masks(self, painter, transform):
        heat = self.mode in ("score_map", "dominance")
        for cell in self.result.cells:
            n = cell.id
            selected, excluded = n == self.selected, n in self.excluded
            mask, inside, ring = self.paths[n]
            if selected and self.mode == "background" and ring is not None:
                fill = QColor("#ffc655")
                fill.setAlphaF(self.alpha)
                painter.setBrush(fill)
                painter.setPen(QPen(QColor("#915d04"), 1.3, Qt.PenStyle.DashLine))
                painter.drawPath(transform.map(ring))
            outline = inside if self.mode == "background" or heat else mask
            color = "#c8f3ee" if heat else "#015b64"
            if selected:
                color = "#ffb127"
            if excluded:
                color = "#aa3326" if not heat else "#ff7762"
            style = Qt.PenStyle.DashLine if excluded else Qt.PenStyle.SolidLine
            width = self.thickness + (1.2 if selected else 0)
            painter.setPen(QPen(QColor(color), width, style))
            fill = QColor(color)
            fill.setAlphaF(self.alpha if selected and not heat else 0)
            painter.setBrush(fill)
            painter.drawPath(transform.map(outline))

    def _draw_tags(self, painter, transform, pane):
        for cell in self.result.cells:
            n = cell.id
            parts = [str(n)] if self.draw_ids else []
            if self.show_confidence:
                parts.append(f"{cell.confidence:.0%}")
            if self.show_dominance:
                parts.append(number(cell.metrics.relative_dominance))
            if not parts:
                continue
            point = transform.map(self.centers[n])
            if not pane.contains(point):
                continue
            text = " · ".join(parts)
            color = "#034a55"
            if n in self.excluded:
                text = "× " + text
                color = "#9c3025"
            width = max(21, painter.fontMetrics().horizontalAdvance(text) + 10)
            rect = QRectF(0, 0, width, 21)
            point.setX(max(pane.left()+width/2+2, min(point.x(), pane.right()-width/2-2)))
            point.setY(max(13, min(pane.bottom()-13, point.y())))
            rect.moveCenter(point)
            selected = n == self.selected
            painter.setPen(QPen(QColor("#fff4d1" if selected else "#d7f0ef"), 1.5))
            painter.setBrush(QColor("#ffbc39" if selected else color))
            painter.drawRoundedRect(rect, 9, 9)
            painter.setPen(QColor("#432800" if selected else "white"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            self.tags.append((rect, n))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#e6ecee"))
        self.tags.clear()
        if self.image.isNull():
            painter.end()
            return
        painter.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        panes = self.panes()
        for index, pane in enumerate(panes):
            painter.save()
            painter.setClipRect(pane)
            transform = self.transform(pane)
            plain = not self.result or self.peek or self.mode == "original" or (len(panes) == 2 and not index)
            painter.drawImage(transform.mapRect(QRectF(self.image.rect())), self.image if plain else self._texture())
            if not plain:
                self._draw_masks(painter, transform)
                self._draw_tags(painter, transform, pane)
            if len(panes) == 2:
                rect = QRectF(pane.x()+9, pane.y()+9, 108, 25)
                painter.fillRect(rect, QColor("#e01b3540"))
                painter.setPen(QColor("white"))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Оригинал" if plain else "Анализ")
            painter.restore()
        painter.end()
