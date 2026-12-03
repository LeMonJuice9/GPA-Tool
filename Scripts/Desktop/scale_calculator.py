"""Calculate calibrated nm/px from image dimensions and a known field of view."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox, QVBoxLayout


def image_dimensions(path: Path) -> tuple[int, int]:
    if path.suffix.lower() == ".npy":
        shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
        if len(shape) != 2:
            raise ValueError("标尺计算只支持二维灰度图。")
        return shape[1], shape[0]
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        with tifffile.TiffFile(path) as handle:
            shape = handle.series[0].shape
        if len(shape) != 2:
            raise ValueError("标尺计算只支持二维灰度图。")
        return shape[1], shape[0]
    with Image.open(path) as image:
        return image.size


def ome_field_of_view_nm(path: Path, nx: int, ny: int) -> tuple[float, float] | None:
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    import tifffile
    with tifffile.TiffFile(path) as handle:
        xml = handle.ome_metadata
    if not xml:
        return None
    pixels = next((node for node in ElementTree.fromstring(xml).iter()
                   if node.tag.rsplit("}", 1)[-1] == "Pixels"), None)
    if pixels is None:
        return None
    factors = {"nm": 1.0, "µm": 1_000.0, "um": 1_000.0,
               "mm": 1_000_000.0, "m": 1_000_000_000.0}
    x_unit, y_unit = pixels.get("PhysicalSizeXUnit"), pixels.get("PhysicalSizeYUnit")
    if x_unit not in factors or y_unit not in factors:
        return None
    x, y = pixels.get("PhysicalSizeX"), pixels.get("PhysicalSizeY")
    if x is None or y is None:
        return None
    return float(x) * factors[x_unit] * nx, float(y) * factors[y_unit] * ny


class ScaleCalculator(QDialog):
    def __init__(self, path: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"标尺计算器 · {path.name}")
        layout = QVBoxLayout(self)
        note = QLabel("像素数从文件读取。请填入该图真实视野的横宽和纵高（nm）；普通 PNG/JPEG/TIFF 的打印 DPI 不作为科学标尺。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        try:
            nx, ny = image_dimensions(path)
        except (OSError, ValueError):
            nx = ny = 0
        self.nx, self.ny = QSpinBox(), QSpinBox()
        for spin, value in ((self.nx, nx), (self.ny, ny)):
            spin.setRange(1, 2_000_000_000)
            spin.setValue(max(1, value))
            spin.setReadOnly(value > 0)
        self.width_nm, self.height_nm = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.width_nm, self.height_nm):
            spin.setRange(0, 1e12)
            spin.setDecimals(9)
            spin.setSpecialValueText("请输入")
        if nx and ny:
            try:
                fov = ome_field_of_view_nm(path, nx, ny)
            except (OSError, ValueError, ElementTree.ParseError):
                fov = None
            if fov is not None:
                self.width_nm.setValue(fov[0])
                self.height_nm.setValue(fov[1])
                note.setText("已从 OME-TIFF PhysicalSizeX/Y 元数据读取像素标尺并计算视野长度；请核对后应用。")
        form.addRow("横向像素数", self.nx)
        form.addRow("纵向像素数", self.ny)
        form.addRow("真实横宽 (nm)", self.width_nm)
        form.addRow("真实纵高 (nm)", self.height_nm)
        layout.addLayout(form)
        self.result = QLabel("dx/dy：请先输入真实视野长度")
        layout.addWidget(self.result)
        for widget in (self.nx, self.ny, self.width_nm, self.height_nm):
            widget.valueChanged.connect(self._update)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self._update()

    def _update(self) -> None:
        valid = self.width_nm.value() > 0 and self.height_nm.value() > 0
        self.ok_button.setEnabled(valid)
        if valid:
            self.result.setText(f"dx = {self.width_nm.value() / self.nx.value():.12g} nm/px；"
                                f"dy = {self.height_nm.value() / self.ny.value():.12g} nm/px")

    def scales(self) -> tuple[float, float]:
        return self.width_nm.value() / self.nx.value(), self.height_nm.value() / self.ny.value()
