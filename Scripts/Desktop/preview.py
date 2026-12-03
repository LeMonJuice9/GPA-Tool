from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtGui import QImage

MAX_FULL_DECODE_BYTES = 64 * 1024 * 1024
MAX_RASTER_PIXELS = 32_000_000


def _array(path: Path, max_edge: int) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        if data.ndim != 2:
            raise ValueError(f"预览只支持二维灰度图，当前形状为 {data.shape}。")
        step = max(1, int(np.ceil(max(data.shape) / max_edge)))
        return data[::step, ::step]
    if suffix in {".tif", ".tiff"}:
        import tifffile
        try:
            data = tifffile.memmap(path)
        except ValueError:
            with tifffile.TiffFile(path) as handle:
                series = handle.series[0]
                decoded_bytes = int(np.prod(series.shape)) * series.dtype.itemsize
            if decoded_bytes > MAX_FULL_DECODE_BYTES:
                raise ValueError("压缩 TIFF 解码后超过 64 MiB；MVP 暂不在界面中预览，请使用较小的检查图。")
            data = tifffile.imread(path)
        if data.ndim != 2:
            raise ValueError(f"预览只支持二维灰度图，当前形状为 {data.shape}。")
        step = max(1, int(np.ceil(max(data.shape) / max_edge)))
        return data[::step, ::step]
    if suffix == ".dm3":
        if path.stat().st_size > MAX_FULL_DECODE_BYTES:
            raise ValueError("DM3 文件超过 64 MiB；MVP 暂不在界面中预览，仍可导入项目。")
        try:
            try:
                from rsciio.digitalmicrograph import file_reader
            except ImportError:
                from rsciio.digitalmicrograph.api import file_reader
        except ImportError as exc:
            raise RuntimeError("DM3 预览需要安装可选依赖：pip install -e .[dm3]") from exc
        entries = file_reader(str(path))
        if not entries:
            raise ValueError("DM3 文件没有可预览的图像。")
        data = np.asarray(max(entries, key=lambda item: np.asarray(item.get("data")).size)["data"])
        if data.nbytes > MAX_FULL_DECODE_BYTES:
            raise ValueError("DM3 图像解码后超过 64 MiB；MVP 暂不显示预览。")
        return data
    with Image.open(path) as image:
        if image.format != "JPEG" and image.width * image.height > MAX_RASTER_PIXELS:
            raise ValueError("图像超过 3200 万像素；MVP 暂不在界面中预览，请使用较小的检查图。")
        if image.mode in {"I;16", "I", "F"}:
            # Preserve scientific PNG intensity before display normalization.
            data = np.asarray(image)
            step = max(1, int(np.ceil(max(data.shape) / max_edge)))
            return data[::step, ::step]
        image.draft("L", (max_edge, max_edge))
        image.thumbnail((max_edge, max_edge))
        return np.asarray(image.convert("L"))


def load_preview(path: str | Path, max_edge: int = 2048) -> QImage:
    if max_edge <= 0:
        raise ValueError("max_edge 必须为正整数。")
    data = _array(Path(path), max_edge)
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"预览只支持二维灰度图，当前形状为 {data.shape}。")
    step = max(1, int(np.ceil(max(data.shape) / max_edge)))
    sample = np.asarray(data[::step, ::step], dtype=np.float32)
    finite = np.isfinite(sample)
    if not finite.any():
        raise ValueError("图像没有有限数值像素。")
    low, high = np.percentile(sample[finite], [1, 99])
    if high <= low:
        pixels = np.zeros(sample.shape, dtype=np.uint8)
    else:
        pixels = np.uint8(np.clip((sample - low) * 255 / (high - low), 0, 255))
    pixels[~finite] = 0
    image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format_Grayscale8)
    return image.copy()


def load_color_preview(path: str | Path, max_edge: int = 2048) -> QImage:
    """Read a bounded rendered PNG/JPEG preview without discarding its colormap."""
    with Image.open(path) as source:
        if source.mode in {"I;16", "I", "F"} or source.format == "TIFF":
            return load_preview(path, max_edge)
        source.thumbnail((max_edge, max_edge))
        rgb = source.convert("RGB")
        data = np.asarray(rgb)
    image = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], QImage.Format_RGB888)
    return image.copy()
