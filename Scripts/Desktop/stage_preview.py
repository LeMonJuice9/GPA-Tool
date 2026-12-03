"""Read bounded persisted FFT data and draw the two Gaussian mask apertures."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


def fft_with_masks(path: Path, max_edge: int = 1000) -> QImage:
    with h5py.File(path, "r") as handle:
        power = handle["fft_log_power"]
        ny, nx = power.shape
        sy, sx = max(1, (ny + max_edge - 1) // max_edge), max(1, (nx + max_edge - 1) // max_edge)
        base = np.asarray(power[::sy, ::sx], dtype=np.float32)
        g1 = np.asarray(handle["fft_mask_g1"][::sy, ::sx], dtype=np.float32)
        g2 = np.asarray(handle["fft_mask_g2"][::sy, ::sx], dtype=np.float32)
    finite = np.isfinite(base)
    if not finite.any():
        raise ValueError("FFT 没有有限像素。")
    low, high = np.percentile(base[finite], [55, 99.95])
    gray = np.uint8(np.clip((base - low) * 255 / max(high - low, 1e-12), 0, 255))
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    # The half-height Gaussian contour makes the two mask positions and widths visible.
    for mask, color in ((g1, (255, 70, 70)), (g2, (65, 220, 255))):
        inside = mask >= 0.5
        edge = inside & (~np.roll(inside, 1, 0) | ~np.roll(inside, -1, 0)
                         | ~np.roll(inside, 1, 1) | ~np.roll(inside, -1, 1))
        rgb[edge] = color
    image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return image.copy()


class FFTPreviewLoader(QThread):
    loaded = Signal(object, object)
    failed = Signal(object)

    def __init__(self, path: Path, parent=None) -> None:
        super().__init__(parent)
        self.path = path

    def run(self) -> None:
        try:
            self.loaded.emit(self.path, fft_with_masks(self.path))
        except (OSError, KeyError, ValueError) as exc:
            self.failed.emit(self.path)
