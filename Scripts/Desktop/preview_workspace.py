"""Movable, resizable previews of source images and persisted stage outputs."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import QFileDialog, QMenu, QMdiArea, QMdiSubWindow, QMessageBox

from .image_view import ImageView
from .preview import load_color_preview, load_preview


class PreviewWorkspace(QMdiArea):
    MAX_WINDOWS = 12

    def __init__(self) -> None:
        super().__init__()
        self.setViewMode(QMdiArea.SubWindowView)
        self.setActivationOrder(QMdiArea.ActivationHistoryOrder)
        self._windows: dict[str, QMdiSubWindow] = {}
        self._saved_paths: dict[ImageView, Path] = {}
        self._tool = "平移"

    def show_file(self, path: str | Path, title: str | None = None, key: str | None = None) -> ImageView:
        source = Path(path)
        image = load_color_preview(source) if title and "阶段结果" in title else load_preview(source)
        return self.show_image(image, source, title, key)

    def show_image(self, image: QImage, source: Path, title: str | None = None,
                   key: str | None = None) -> ImageView:
        key = key or str(source.resolve())
        if key in self._windows:
            window = self._windows[key]
            view = window.widget()
            view.show_pixmap(QPixmap.fromImage(image))
            window.showNormal()
            self.setActiveSubWindow(window)
            return view
        if len(self._windows) >= self.MAX_WINDOWS:
            oldest = next(iter(self._windows))
            self._windows.pop(oldest).close()
        view = ImageView()
        view.show_pixmap(QPixmap.fromImage(image))
        view.set_draw_tool(self._tool)
        view.setContextMenuPolicy(Qt.CustomContextMenu)
        view.customContextMenuRequested.connect(lambda point, v=view, s=source: self._context_menu(v, s, point))
        window = self.addSubWindow(view)
        window.setWindowTitle(title or source.name)
        window.setAttribute(Qt.WA_DeleteOnClose)
        window.destroyed.connect(lambda _obj=None, k=key, w=window: self._forget_window(k, w))
        view.destroyed.connect(lambda _obj=None, v=view: self._saved_paths.pop(v, None))
        self._windows[key] = window
        window.resize(420, 340)
        window.show()
        self.setActiveSubWindow(window)
        return view

    def _forget_window(self, key: str, window: QMdiSubWindow) -> None:
        if self._windows.get(key) is window:
            self._windows.pop(key)

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        for window in self.subWindowList():
            window.widget().set_draw_tool(tool)

    def has_file(self, path: Path) -> bool:
        return str(path.resolve()) in self._windows

    def close_file(self, path: Path) -> None:
        window = self._windows.pop(str(path.resolve()), None)
        if window is not None:
            window.close()

    def clear_views(self) -> None:
        windows = list(self._windows.values())
        self._windows.clear()
        self._saved_paths.clear()
        for window in windows:
            window.close()

    def fit_active(self) -> None:
        active = self.activeSubWindow()
        if active:
            active.widget().fit_image()

    def delete_selected_annotations(self) -> int:
        active = self.activeSubWindow()
        return active.widget().delete_selected_annotations() if active else 0

    def _context_menu(self, view: ImageView, source: Path, point) -> None:
        window = next((item for item in self.subWindowList() if item.widget() is view), None)
        if window is None:
            return
        menu = QMenu(view)
        remove = menu.addAction("从预览移除")
        delete_annotation = menu.addAction("删除选中标注")
        delete_annotation.setEnabled(bool(view.scene().selectedItems()))
        save = menu.addAction("保存预览 PNG")
        save_as = menu.addAction("另存预览为…")
        minimize = menu.addAction("最小化预览")
        folder = menu.addAction("打开所在文件夹")
        selected = menu.exec(view.mapToGlobal(point))
        if selected == remove:
            for key, item in list(self._windows.items()):
                if item is window:
                    self._windows.pop(key)
                    break
            window.close()
        elif selected == delete_annotation:
            view.delete_selected_annotations()
        elif selected in (save, save_as):
            default = source.with_name(source.stem + "_preview.png")
            target = str(self._saved_paths[view]) if selected == save and view in self._saved_paths else ""
            if not target:
                target, _ = QFileDialog.getSaveFileName(self, "保存预览 PNG", str(default), "PNG 图像 (*.png)")
            if target:
                from PySide6.QtCore import QRectF
                from PySide6.QtGui import QImage, QPainter
                image_rect = view._item.boundingRect()
                canvas = QImage(image_rect.size().toSize(), QImage.Format_ARGB32)
                canvas.fill(Qt.black)
                painter = QPainter(canvas)
                view.scene().render(painter, QRectF(canvas.rect()), image_rect)
                painter.end()
                if not canvas.save(target):
                    QMessageBox.warning(self, "保存失败", f"无法写入：{target}")
                else:
                    self._saved_paths[view] = Path(target)
        elif selected == minimize:
            window.showMinimized()
        elif selected == folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(source.parent)))
