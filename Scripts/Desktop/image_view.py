from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsLineItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView


class ImageView(QGraphicsView):
    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self.scene().addItem(self._item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(Qt.black)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.draw_tool = "平移"
        self._draw_start: QPointF | None = None
        self._drawing = None

    def set_draw_tool(self, tool: str) -> None:
        self.draw_tool = tool
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == "平移" else QGraphicsView.NoDrag)

    def delete_selected_annotations(self) -> int:
        selected = [item for item in self.scene().selectedItems() if item is not self._item]
        for item in selected:
            self.scene().removeItem(item)
        return len(selected)

    def show_pixmap(self, pixmap: QPixmap) -> None:
        self._item.setPixmap(pixmap)
        self.scene().setSceneRect(self._item.boundingRect())
        self.fit_image()

    def fit_image(self) -> None:
        if not self._item.pixmap().isNull():
            self.fitInView(self._item, Qt.KeepAspectRatio)

    def clear_image(self) -> None:
        for item in list(self.scene().items()):
            if item is not self._item:
                self.scene().removeItem(item)
        self._item.setPixmap(QPixmap())
        self.scene().setSceneRect(self._item.boundingRect())

    def wheelEvent(self, event) -> None:
        if self._item.pixmap().isNull():
            return
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.draw_tool in {"直线", "矩形", "圆形"} and not self._item.pixmap().isNull():
            self._draw_start = self.mapToScene(event.position().toPoint())
            pen = QPen(QColor("#ffd34d"), 2)
            pen.setCosmetic(True)
            if self.draw_tool == "直线":
                self._drawing = QGraphicsLineItem()
            elif self.draw_tool == "矩形":
                self._drawing = QGraphicsRectItem()
            else:
                self._drawing = QGraphicsEllipseItem()
            self._drawing.setPen(pen)
            self.scene().addItem(self._drawing)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drawing is not None and self._draw_start is not None:
            end = self.mapToScene(event.position().toPoint())
            if isinstance(self._drawing, QGraphicsLineItem):
                self._drawing.setLine(self._draw_start.x(), self._draw_start.y(), end.x(), end.y())
            else:
                from PySide6.QtCore import QRectF
                self._drawing.setRect(QRectF(self._draw_start, end).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drawing is not None:
            self._drawing.setFlag(self._drawing.GraphicsItemFlag.ItemIsMovable)
            self._drawing.setFlag(self._drawing.GraphicsItemFlag.ItemIsSelectable)
            self._drawing = None
            self._draw_start = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Delete and self.delete_selected_annotations():
            event.accept()
            return
        super().keyPressEvent(event)
