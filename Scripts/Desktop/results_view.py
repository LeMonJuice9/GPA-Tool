"""Bounded HDF5 field preview for existing GPATool results.

The displayed sample is never used for scientific calculations. HDF5 access runs
outside the GUI thread; QPixmap creation remains in the GUI thread.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .image_view import ImageView

MAX_PREVIEW_EDGE = 1200


def _field_unit(name: str) -> str:
    if name.endswith(("_ux_nm", "_uy_nm")):
        return "nm"
    if "_epsilon_" in name:
        return "无量纲应变"
    if name.endswith("_rotation_xy"):
        return "rad"
    return "单位未标注"


def _label(name: str) -> str:
    return name.removeprefix("merge_")


def _scan_fields(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 文件不存在：{path}")
    with h5py.File(path, "r") as handle:
        fields = [
            key for key, obj in handle.items()
            if isinstance(obj, h5py.Dataset) and obj.ndim == 2
            and np.issubdtype(obj.dtype, np.number)
        ]
    if not fields:
        raise ValueError("文件中没有可显示的二维数值数据集。")
    return sorted(fields)


class _FieldLoader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, path: Path, dataset: str) -> None:
        super().__init__()
        self.path = path
        self.dataset = dataset

    def run(self) -> None:
        try:
            with h5py.File(self.path, "r") as handle:
                obj = handle[self.dataset]
                ny, nx = obj.shape
                sy = max(1, (ny + MAX_PREVIEW_EDGE - 1) // MAX_PREVIEW_EDGE)
                sx = max(1, (nx + MAX_PREVIEW_EDGE - 1) // MAX_PREVIEW_EDGE)
                # h5py selects only a bounded strided sample; source chunks stay on disk.
                sample = np.asarray(obj[::sy, ::sx], dtype=np.float32)
                dx = float(handle.attrs.get("dx_nm", obj.attrs.get("dx_nm", np.nan)))
                dy = float(handle.attrs.get("dy_nm", obj.attrs.get("dy_nm", np.nan)))
                extent = handle.attrs.get("extent_nm", obj.attrs.get("extent_nm"))
                if extent is not None:
                    extent = np.asarray(extent, dtype=float)
                    if extent.shape != (4,):
                        raise ValueError("extent_nm 必须包含 x_min、x_max、y_min、y_max 四个数值。")
                workflow = str(handle.attrs.get("workflow", "未标注"))
            self.loaded.emit((sample, (ny, nx), (sy, sx), dx, dy, extent, workflow))
        except Exception as exc:
            self.failed.emit(str(exc))


PALETTES = {
    "蓝白红": ((0, 0, 180), (255, 255, 255), (180, 0, 0)),
    "冷暖": ((59, 76, 192), (230, 230, 230), (180, 4, 38)),
    "灰度": ((0, 0, 0), (255, 255, 255)),
    "Viridis 风格": ((68, 1, 84), (33, 145, 140), (253, 231, 37)),
    "Plasma 风格": ((13, 8, 135), (204, 71, 120), (240, 249, 33)),
    "Turbo 风格": ((48, 18, 59), (50, 190, 230), (245, 210, 48), (180, 4, 38)),
}


def _rgb(sample: np.ndarray, diverging: bool, palette: str = "蓝白红",
         limits: tuple[float, float] | None = None) -> tuple[QImage, float, float]:
    finite = np.isfinite(sample)
    if not finite.any():
        raise ValueError("该数据集没有有限数值，无法生成预览。")
    low, high = (float(value) for value in np.percentile(sample[finite], [1, 99]))
    if diverging and limits is None:
        bound = max(abs(low), abs(high))
        low, high = -bound, bound
    if limits is not None:
        low, high = limits
        if not np.isfinite((low, high)).all() or high <= low:
            raise ValueError("色标上限必须大于下限，且均为有限数值。")
    if high <= low:
        high = low + 1
    t = np.clip((sample - low) / (high - low), 0, 1)
    stops = np.asarray(PALETTES[palette], dtype=float)
    xp = np.linspace(0, 1, len(stops))
    rgb = np.stack([np.interp(t, xp, stops[:, channel]) for channel in range(3)], axis=-1).astype(np.uint8)
    rgb[~finite] = (38, 38, 38)
    image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return image.copy(), low, high


class ResultsView(QWidget):
    """Select and inspect a final HDF5 field without loading its full array."""

    closed = Signal()
    open_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._path: Path | None = None
        self._loader: _FieldLoader | None = None
        self._generation = 0
        self._sample: np.ndarray | None = None
        self._payload: tuple | None = None
        self._field_name = ""
        self._auto_range = (0.0, 1.0)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("数值场"))
        self.field_box = QComboBox()
        self.field_box.setMinimumWidth(250)
        self.field_box.currentIndexChanged.connect(self._load_selected)
        row.addWidget(self.field_box, 1)
        self.open_button = QPushButton("导入 HDF5")
        self.open_button.clicked.connect(self.open_requested)
        row.addWidget(self.open_button)
        self.close_button = QPushButton("关闭 HDF5")
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.close_hdf5)
        row.addWidget(self.close_button)
        layout.addLayout(row)
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("配色"))
        self.palette_box = QComboBox()
        self.palette_box.addItems(PALETTES)
        color_row.addWidget(self.palette_box)
        self.auto_limits = QCheckBox("自动范围")
        self.auto_limits.setChecked(True)
        color_row.addWidget(self.auto_limits)
        for title in ("下限", "上限"):
            color_row.addWidget(QLabel(title))
            spin = QDoubleSpinBox()
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(8)
            spin.setSingleStep(0.001)
            spin.setEnabled(False)
            color_row.addWidget(spin)
            setattr(self, "limit_low" if title == "下限" else "limit_high", spin)
        layout.addLayout(color_row)
        self.palette_box.currentTextChanged.connect(self._recolor)
        self.auto_limits.toggled.connect(self._limits_toggled)
        self.limit_low.valueChanged.connect(self._recolor)
        self.limit_high.valueChanged.connect(self._recolor)
        self.view = ImageView()
        layout.addWidget(self.view, 1)
        self.colorbar = QLabel()
        self.colorbar.setFixedHeight(14)
        layout.addWidget(self.colorbar)
        self.scale_label = QLabel("色标：—")
        self.scale_label.setWordWrap(True)
        layout.addWidget(self.scale_label)
        self.info_label = QLabel("打开已有 HDF5 结果以查看二维数值场。")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

    def open_hdf5(self, path: str | Path) -> None:
        """Inspect a file and start loading its first field; raises on invalid input."""
        if self._loader is not None and self._loader.isRunning():
            raise RuntimeError("当前数值场仍在加载，请稍后再打开文件。")
        selected = Path(path)
        fields = _scan_fields(selected)
        self._generation += 1
        self._path = selected
        self.close_button.setEnabled(True)
        self.field_box.blockSignals(True)
        self.field_box.clear()
        for field in fields:
            self.field_box.addItem(_label(field), field)
        self.field_box.blockSignals(False)
        self._load_selected(0)

    def _load_selected(self, index: int) -> None:
        if self._path is None or index < 0:
            return
        if self._loader is not None and self._loader.isRunning():
            return
        dataset = self.field_box.itemData(index)
        self.field_box.setEnabled(False)
        self.info_label.setText(f"正在读取：{self._path.name} / {dataset} …")
        worker = _FieldLoader(self._path, dataset)
        generation = self._generation
        worker.loaded.connect(lambda payload, name=dataset, run=generation: self._show_field_if_current(run, name, payload))
        worker.failed.connect(lambda message, run=generation: self._show_error_if_current(run, message))
        worker.finished.connect(lambda run=generation: self._enable_field_if_current(run))
        self._loader = worker
        worker.start()

    def _show_field_if_current(self, generation: int, name: str, payload: tuple) -> None:
        if generation == self._generation and self._path is not None:
            self._show_field(name, payload)

    def _show_error_if_current(self, generation: int, message: str) -> None:
        if generation == self._generation and self._path is not None:
            self._show_error(message)

    def _enable_field_if_current(self, generation: int) -> None:
        if generation == self._generation and self._path is not None:
            self.field_box.setEnabled(True)

    def close_hdf5(self) -> None:
        """Release the current read-only result view without changing its file."""
        if self._path is None:
            return
        self._generation += 1
        self.shutdown()
        self._path = None
        self.field_box.blockSignals(True)
        self.field_box.clear()
        self.field_box.blockSignals(False)
        self.field_box.setEnabled(True)
        self.close_button.setEnabled(False)
        self.view.clear_image()
        self._sample = None
        self._payload = None
        self.scale_label.setText("色标：—")
        self.colorbar.setStyleSheet("")
        self.info_label.setText("未打开 HDF5 结果。")
        self.closed.emit()

    def _show_field(self, name: str, payload: tuple) -> None:
        sample, (ny, nx), (sy, sx), dx, dy, extent, workflow = payload
        self._sample, self._payload, self._field_name = sample, payload, name
        self._recolor()
        if np.isfinite(dx) and dx > 0 and np.isfinite(dy) and dy > 0:
            if extent is not None and len(extent) == 4:
                x0, x1, y0, y1 = (float(v) for v in extent)
            else:
                x0, x1, y0, y1 = 0.0, nx * dx, 0.0, ny * dy
            coords = f"x={x0:.5g}…{x1:.5g} nm，y={y0:.5g}…{y1:.5g} nm（向上为正）"
        else:
            coords = "缺少有效 dx_nm/dy_nm，物理坐标不可用"
        self.info_label.setText(
            f"{self._path.name} · {workflow} · {name} · 原始 {nx}×{ny} 像素 · "
            f"预览每 {sx} 列/{sy} 行采样 · {coords}。显示采样只供查看。"
        )

    def _limits_toggled(self, automatic: bool) -> None:
        self.limit_low.setEnabled(not automatic)
        self.limit_high.setEnabled(not automatic)
        if not automatic:
            from PySide6.QtCore import QSignalBlocker
            with QSignalBlocker(self.limit_low), QSignalBlocker(self.limit_high):
                self.limit_low.setValue(self._auto_range[0])
                self.limit_high.setValue(self._auto_range[1])
        self._recolor()

    def _recolor(self, *_args) -> None:
        if self._sample is None:
            return
        name = self._field_name
        sample = self._sample
        unit = _field_unit(name)
        try:
            limits = None if self.auto_limits.isChecked() else (self.limit_low.value(), self.limit_high.value())
            image, low, high = _rgb(sample, diverging=unit != "单位未标注",
                                    palette=self.palette_box.currentText(), limits=limits)
        except ValueError as exc:
            self.scale_label.setText(str(exc))
            return
        if self.auto_limits.isChecked():
            self._auto_range = (low, high)
        self.view.show_pixmap(QPixmap.fromImage(image))
        colors = PALETTES[self.palette_box.currentText()]
        stops = ", ".join(f"stop:{index / (len(colors) - 1):.3f} #{r:02x}{g:02x}{b:02x}"
                          for index, (r, g, b) in enumerate(colors))
        self.colorbar.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {stops});"
        )
        self.scale_label.setText(
            f"显示色标：{low:.5g} … {high:.5g} {unit}；"
            f"{self.palette_box.currentText()}；深灰为无效像素。"
            + ("按预览采样的 1%–99% 估计。" if self.auto_limits.isChecked() else "手动范围。")
        )

    def _show_error(self, message: str) -> None:
        self.view.show_pixmap(QPixmap())
        self.info_label.setText(f"读取失败：{message}")
        self.scale_label.setText("色标：—")
        self.colorbar.setStyleSheet("")

    def shutdown(self) -> None:
        """Wait for an in-flight HDF5 read before the owning window is destroyed."""
        if self._loader is not None and self._loader.isRunning():
            self._loader.wait()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
