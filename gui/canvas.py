"""Paint aligned images, a before/after divider, and synchronized crops."""

from math import ceil, floor

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from algorithms.color import to_uint8
from .style import ACCENT, BORDER, MUTED, PANEL, SECONDARY, TEXT, WELL


def qimage(pixels: np.ndarray) -> QImage:
    pixels = to_uint8(pixels) if pixels.dtype != np.uint8 else np.ascontiguousarray(pixels)
    height, width = pixels.shape[:2]
    layout = QImage.Format_Grayscale8 if pixels.ndim == 2 else QImage.Format_RGB888
    return QImage(pixels.tobytes(), width, height, pixels.strides[0], layout).copy()


class ImageCanvas(QWidget):
    crop_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 265)
        self.setMouseTracking(True)
        self._panels: list[tuple[str, QImage]] = []
        self._split = False
        self._split_at = 0.5
        self._crop = QRectF(0, 0, 1, 1)
        self._bounds: list[QRectF] = []
        self._divider_position: float | None = None
        self._dragging_divider = False
        self._origin: QPointF | None = None
        self._selection = QRectF()
        self._active_bounds = QRectF()
        self._empty_text = "拖入图像或文件夹"

    def sizeHint(self):
        return QSize(740, 425)

    def set_content(self, panels: list[tuple[str, QImage]], *, split: bool = False, empty: str = ""):
        self._panels = panels
        self._split = split and len(panels) == 2
        self._empty_text = empty
        self._origin = None
        self._selection = QRectF()
        self.update()

    def reset_crop(self):
        self._crop = QRectF(0, 0, 1, 1)
        self.crop_changed.emit(False)
        self.update()

    def selected_region(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        crop = self._crop
        if crop == QRectF(0, 0, 1, 1):
            return None
        return (max(0, floor(crop.left() * width)), max(0, floor(crop.top() * height)),
                min(width, ceil(crop.right() * width)), min(height, ceil(crop.bottom() * height)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(WELL))
        self._bounds = []
        self._divider_position = None
        if not self._panels:
            self._paint_empty(painter)
        elif self._split:
            self._paint_split(painter)
        else:
            self._paint_panels(painter)
        if not self._selection.isEmpty():
            painter.setPen(QPen(QColor(ACCENT), 1, Qt.DashLine))
            painter.setBrush(QColor(255, 190, 121, 40))
            painter.drawRect(self._selection)

    def _paint_empty(self, painter):
        cx, cy = self.width() / 2, self.height() / 2
        painter.setPen(QPen(QColor(BORDER), 1.5))
        painter.setBrush(QColor(PANEL))
        painter.drawRoundedRect(QRectF(cx - 26, cy - 52, 52, 48), 9, 9)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(MUTED), 1.5, cap=Qt.RoundCap, join=Qt.RoundJoin))
        painter.drawEllipse(QPointF(cx + 8, cy - 36), 3, 3)
        painter.drawLine(QPointF(cx - 15, cy - 18), QPointF(cx - 5, cy - 30))
        painter.drawLine(QPointF(cx - 5, cy - 30), QPointF(cx + 5, cy - 20))
        painter.drawLine(QPointF(cx + 5, cy - 20), QPointF(cx + 10, cy - 25))
        painter.drawLine(QPointF(cx + 10, cy - 25), QPointF(cx + 16, cy - 18))
        font = QFont(self.font())
        font.setPointSize(font.pointSize() + 2)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(SECONDARY))
        painter.drawText(QRectF(8, cy + 10, self.width() - 16, 36), Qt.AlignCenter, self._empty_text)

    def _image_regions(self, image: QImage, box: QRectF) -> tuple[QRectF, QRectF]:
        roi = QRectF(self._crop.x() * image.width(), self._crop.y() * image.height(),
                     self._crop.width() * image.width(), self._crop.height() * image.height())
        scale = min(box.width() / roi.width(), box.height() / roi.height())
        width, height = roi.width() * scale, roi.height() * scale
        destination = QRectF(box.center().x() - width / 2, box.center().y() - height / 2, width, height)
        return destination, roi

    def _paint_panels(self, painter):
        count = len(self._panels)
        cols = count
        if count == 4:
            first_image = self._panels[0][1]
            # Four comparison panels use a grid when it shows larger images.
            two_columns_fit_better = self.width() * first_image.height() < 2 * self.height() * first_image.width()
            if self.width() / 4 < 160 or two_columns_fit_better:
                cols = 2
        rows = ceil(count / cols)
        cell_w, cell_h = self.width() / cols, self.height() / rows
        for i, (label, image) in enumerate(self._panels):
            row, col = divmod(i, cols)
            x, y = col * cell_w, row * cell_h
            if col:
                painter.setPen(QColor(BORDER))
                painter.drawLine(QPointF(x, y + 10), QPointF(x, y + cell_h - 10))
            if row:
                painter.setPen(QColor(BORDER))
                painter.drawLine(QPointF(x + 10, y), QPointF(x + cell_w - 10, y))
            painter.setPen(QColor(SECONDARY))
            elided = self.fontMetrics().elidedText(label, Qt.ElideRight, int(cell_w - 24))
            painter.drawText(QRectF(x + 12, y + 7, cell_w - 24, 21), Qt.AlignVCenter, elided)
            dest, source = self._image_regions(image, QRectF(x + 8, y + 31, cell_w - 16, cell_h - 39))
            painter.drawImage(dest, image, source)
            self._bounds.append(dest)

    def _paint_split(self, painter):
        (left, original), (right, result) = self._panels
        painter.setPen(QColor(SECONDARY))
        painter.drawText(QRectF(12, 7, self.width() / 2 - 12, 21), Qt.AlignVCenter, left)
        painter.drawText(QRectF(self.width() / 2, 7, self.width() / 2 - 12, 21), Qt.AlignRight | Qt.AlignVCenter, right)
        destination, source = self._image_regions(original, QRectF(8, 31, self.width() - 16, self.height() - 39))
        _, result_source = self._image_regions(result, destination)
        painter.drawImage(destination, result, result_source)
        divider = destination.left() + self._split_at * destination.width()
        painter.save()
        painter.setClipRect(QRectF(destination.left(), destination.top(), divider - destination.left(), destination.height()))
        painter.drawImage(destination, original, source)
        painter.restore()
        painter.setPen(QPen(QColor(ACCENT), 1.5))
        painter.drawLine(QPointF(divider, destination.top()), QPointF(divider, destination.bottom()))
        center = destination.center().y()
        painter.setBrush(QColor(WELL))
        painter.drawRoundedRect(QRectF(divider - 12, center - 15, 24, 30), 7, 7)
        for offset in (-3, 3):
            painter.drawLine(QPointF(divider + offset, center - 5), QPointF(divider + offset, center + 5))
        self._bounds.append(destination)
        self._divider_position = divider

    def _near_divider(self, point: QPointF) -> bool:
        return (self._divider_position is not None and bool(self._bounds)
                and self._bounds[0].top() <= point.y() <= self._bounds[0].bottom()
                and abs(point.x() - self._divider_position) < 12)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        point = event.localPos()
        if self._near_divider(point):
            self._dragging_divider = True
            self.setCursor(Qt.SplitHCursor)
            return
        for bounds in self._bounds:
            if bounds.contains(point):
                self._origin = point
                self._active_bounds = bounds
                self.setCursor(Qt.CrossCursor)
                break

    def mouseMoveEvent(self, event):
        point = event.localPos()
        if self._dragging_divider and self._bounds:
            bounds = self._bounds[0]
            self._split_at = min(1, max(0, (point.x() - bounds.left()) / bounds.width()))
            self.update()
        elif self._origin is not None:
            last = QPointF(min(max(point.x(), self._active_bounds.left()), self._active_bounds.right()),
                           min(max(point.y(), self._active_bounds.top()), self._active_bounds.bottom()))
            self._selection = QRectF(self._origin, last).normalized()
            self.update()
        elif self._near_divider(point):
            self.setCursor(Qt.SplitHCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self._dragging_divider = False
        if self._origin is not None:
            bounds, selection, crop = self._active_bounds, self._selection, self._crop
            if selection.width() >= 8 and selection.height() >= 8:
                region = QRectF(
                    crop.x() + (selection.left() - bounds.left()) / bounds.width() * crop.width(),
                    crop.y() + (selection.top() - bounds.top()) / bounds.height() * crop.height(),
                    selection.width() / bounds.width() * crop.width(),
                    selection.height() / bounds.height() * crop.height(),
                )
                image = self._panels[0][1]
                if region.width() * image.width() >= 1 and region.height() * image.height() >= 1:
                    self._crop = region
                    self.crop_changed.emit(True)
        self._origin = None
        self._selection = QRectF()
        self.unsetCursor()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset_crop()
