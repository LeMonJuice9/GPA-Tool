from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .exceptions import DM3ReadError, MetadataError
from .models import ImageData, ImageMetadata

IMAGE_SUFFIXES = {".dm3", ".png", ".jpg", ".jpeg", ".npy", ".tif", ".tiff"}


def scan_images(folder: str | Path, recursive: bool = False) -> list[Path]:
    root = Path(folder)
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def read_image(path: str | Path, dx_nm: float | None = None, dy_nm: float | None = None) -> ImageData:
    """Load a 2-D image into the same calibrated ImageData used by DM3 GPA."""
    path = Path(path)
    if path.suffix.lower() == ".dm3":
        return read_dm3(path)
    if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
        raise FileNotFoundError(f"unsupported or missing image: {path}")
    if dx_nm is None or dy_nm is None or dx_nm <= 0 or dy_nm <= 0:
        raise MetadataError(f"{path.name} requires positive dx_nm and dy_nm in project configuration")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False)
    elif suffix in {".tif", ".tiff"}:
        import tifffile
        data = tifffile.imread(path)
    else:
        from PIL import Image
        with Image.open(path) as image:
            data = np.asarray(image)
        if data.ndim == 3 and data.shape[2] in (3, 4):
            if not all(np.array_equal(data[..., 0], data[..., channel]) for channel in range(1, 3)):
                raise MetadataError(f"RGB channels differ; convert to a single grayscale image first: {path.name}")
            data = data[..., 0]
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.number):
        raise MetadataError(f"expected a 2-D grayscale numeric image: {path.name}, shape={data.shape}")
    if not np.all(np.isfinite(data)):
        raise MetadataError(f"image contains non-finite pixels: {path.name}")
    ny, nx = data.shape
    meta = ImageMetadata(source_path=str(path), filename=path.name, reader_backend=suffix.lstrip("."),
                         nx=nx, ny=ny, dx_nm=dx_nm, dy_nm=dy_nm, original_unit="nm",
                         original_metadata={}, manual_scale=True)
    return ImageData(image=np.asarray(data, dtype=np.float32), metadata=meta)


_UNIT_TO_NM = {
    "nm": 1.0,
    "nanometer": 1.0,
    "nanometers": 1.0,
    "µm": 1000.0,
    "um": 1000.0,
    "micrometer": 1000.0,
    "pm": 0.001,
    "picometer": 0.001,
    "Å": 0.1,
    "A": 0.1,
    "angstrom": 0.1,
    "m": 1e9,
}


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def scan_dm3(folder: str | Path, pattern: str = "*.dm3", recursive: bool = False) -> list[Path]:
    root = Path(folder)
    iterator = root.rglob(pattern) if recursive else root.glob(pattern)
    return sorted(p for p in iterator if p.is_file())


def _scale_to_nm(scale: float | None, unit: str | None) -> float:
    if scale is None or scale <= 0:
        raise MetadataError("missing positive pixel scale; provide dx_nm/dy_nm manually")
    if unit is None:
        raise MetadataError("missing pixel scale unit; unit must be convertible to nm")
    normalized = str(unit).strip()
    if normalized not in _UNIT_TO_NM:
        normalized = normalized.lower()
    if normalized not in _UNIT_TO_NM:
        raise MetadataError(f"unsupported pixel scale unit: {unit!r}")
    return float(scale) * _UNIT_TO_NM[normalized]


def _metadata_from_axes(path: Path, data: np.ndarray, axes: list[dict[str, Any]], backend: str, raw_metadata: dict[str, Any]) -> ImageMetadata:
    if data.ndim != 2:
        raise MetadataError(f"DM3 image must be 2D, got shape {data.shape}")
    ny, nx = data.shape
    if len(axes) < 2:
        raise MetadataError("reader did not provide two calibrated axes")
    # RosettaSciIO axes are normally y, x for a 2D array.
    y_axis, x_axis = axes[-2], axes[-1]
    dx_nm = _scale_to_nm(x_axis.get("scale"), x_axis.get("units") or x_axis.get("unit"))
    dy_nm = _scale_to_nm(y_axis.get("scale"), y_axis.get("units") or y_axis.get("unit"))
    return ImageMetadata(
        source_path=str(path),
        filename=path.name,
        reader_backend=backend,
        nx=nx,
        ny=ny,
        dx_nm=dx_nm,
        dy_nm=dy_nm,
        original_unit=str(x_axis.get("units") or x_axis.get("unit")),
        original_metadata=raw_metadata,
    )


def _read_with_rsciio(path: Path) -> ImageData:
    try:
        try:
            from rsciio.digitalmicrograph import file_reader
        except Exception:
            from rsciio.digitalmicrograph import api as dm_api

            file_reader = dm_api.file_reader
    except Exception as exc:
        raise DM3ReadError(f"RosettaSciIO is not available: {exc}") from exc
    entries = file_reader(str(path))
    if not entries:
        raise DM3ReadError("RosettaSciIO returned no image entries")
    entry = max(entries, key=lambda item: np.asarray(item.get("data")).size)
    data = np.asarray(entry.get("data"))
    axes = entry.get("axes") or []
    metadata = entry.get("metadata") or {}
    original = entry.get("original_metadata") or {}
    raw_metadata = {"metadata": metadata, "original_metadata": original}
    meta = _metadata_from_axes(path, data, axes, "RosettaSciIO", raw_metadata)
    return ImageData(image=data, metadata=meta)


def _read_with_ncempy(path: Path) -> ImageData:
    try:
        from ncempy.io import dm
    except Exception as exc:
        raise DM3ReadError(f"ncempy is not available: {exc}") from exc
    try:
        dm_file = dm.dmReader(str(path))
    except Exception as exc:
        raise DM3ReadError(f"ncempy failed to read {path.name}: {exc}") from exc
    data = np.asarray(dm_file.get("data"))
    pixel = dm_file.get("pixelSize") or dm_file.get("pixel_size")
    units = dm_file.get("pixelUnit") or dm_file.get("pixel_unit")
    if pixel is None:
        raise MetadataError("ncempy did not provide pixel size")
    if np.isscalar(pixel):
        dy = dx = float(pixel)
    else:
        dy, dx = float(pixel[0]), float(pixel[1])
    if isinstance(units, (list, tuple)):
        uy, ux = units[0], units[1]
    else:
        uy = ux = units
    ny, nx = data.shape
    meta = ImageMetadata(
        source_path=str(path),
        filename=path.name,
        reader_backend="ncempy",
        nx=nx,
        ny=ny,
        dx_nm=_scale_to_nm(dx, ux),
        dy_nm=_scale_to_nm(dy, uy),
        original_unit=str(ux),
        original_metadata={k: v for k, v in dm_file.items() if k != "data"},
    )
    return ImageData(image=data, metadata=meta)


def read_dm3(path: str | Path, manual_dx_nm: float | None = None, manual_dy_nm: float | None = None) -> ImageData:
    path = Path(path)
    if not path.exists():
        raise DM3ReadError(f"file does not exist: {path}")
    errors: list[str] = []
    for reader in (_read_with_rsciio, _read_with_ncempy):
        try:
            image = reader(path)
            return image
        except Exception as exc:
            errors.append(str(exc))
    if manual_dx_nm is not None and manual_dy_nm is not None:
        # Last-resort data loading is intentionally not faked. Manual scale only
        # helps metadata when a real DM3 reader returned image data.
        raise DM3ReadError("DM3 readers failed before image data could be recovered; manual scale cannot fabricate parsing")
    raise DM3ReadError("failed to read DM3 with RosettaSciIO and ncempy: " + " | ".join(errors))


def synthetic_image_data(image: np.ndarray, dx_nm: float, dy_nm: float, name: str = "synthetic") -> ImageData:
    ny, nx = image.shape
    meta = ImageMetadata(
        source_path=name,
        filename=name,
        reader_backend="synthetic",
        nx=nx,
        ny=ny,
        dx_nm=dx_nm,
        dy_nm=dy_nm,
        original_unit="nm",
        original_metadata={},
    )
    return ImageData(image=np.asarray(image, dtype=float), metadata=meta)
