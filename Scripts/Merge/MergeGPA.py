"""Merge per-image GPA numerical fields; called only after the GPA stage."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "GPA"))
from core.export import save_heatmap_png, write_json
from core.io_dm import read_image

FIELDS = {"ux_nm", "uy_nm", "epsilon_xx", "epsilon_yy", "epsilon_xy", "rotation_xy"}
SOURCES = {"raw", "system_corrected", "self_corrected", "relative_detrended"}


def _load(folder: Path, source: str, field: str, numerical_root: Path | None) -> np.ndarray:
    category = source if source != "raw" else "raw"
    filename = (numerical_root / folder.name if numerical_root else folder) / category / "data.h5"
    names = ([f"strain_{source}_{field}"] if source != "raw" else
             [f"strain_raw_{field}", f"strain_{field}"])
    with h5py.File(filename, "r") as handle:
        name = next((name for name in names if name in handle), None)
        if name is None:
            raise KeyError(f"{filename}: none of {names}")
        return np.asarray(handle[name], dtype=np.float32)


def _boundary(mask: np.ndarray, axis: str) -> int:
    profile = mask.mean(axis=1 if axis == "x" else 0)
    smooth = gaussian_filter1d(profile.astype(float), max(1, len(profile) / 300))
    gradient = np.abs(np.diff(smooth))
    margin = max(2, round(len(profile) * 0.02))
    gradient[:margin] = 0
    gradient[-margin:] = 0
    if float(gradient.max()) < 0.005:
        raise ValueError("validMask has no clear transition; choose alignment: auto")
    return int(np.argmax(gradient))


def _placement(shape: tuple[int, int], axis: str, boundary: int, target: int) -> tuple[int, int]:
    return (target - boundary, 0) if axis == "x" else (0, target - boundary)


def _save_direct_tem(metadata: list[dict], offsets: list[tuple[int, int]],
                     shape: tuple[int, int], folder: Path) -> Path:
    """Place raw images at the GPA merge offsets without overlap registration."""
    bounds = []
    for item in metadata:
        image = read_image(item["source_path"], float(item["dx_nm"]), float(item["dy_nm"])).image
        bounds.append(np.percentile(image, (0.5, 99.5)))
        del image
    low = min(float(pair[0]) for pair in bounds)
    high = max(float(pair[1]) for pair in bounds)
    scale = 255.0 / (high - low) if high > low else 0.0
    mosaic = Image.new("L", (shape[1], shape[0]))
    for item, (y, x) in zip(metadata, offsets):
        image = read_image(item["source_path"], float(item["dx_nm"]), float(item["dy_nm"])).image
        if image.shape != (int(item["ny"]), int(item["nx"])):
            raise ValueError(f"TEM shape changed since GPA: {item['source_path']}")
        pixels = np.clip((image - low) * scale, 0, 255).astype(np.uint8)
        mosaic.paste(Image.fromarray(pixels), (x, y))
        del image, pixels
    output = folder / "merged_tem_direct.png"
    mosaic.save(output)
    return output


def merge_gpa(folders: list[Path], settings: dict, png_folder: Path, h5_path: Path,
              *, overwrite: bool = False, workflow: str = "GPA1st",
              numerical_root: Path | None = None) -> Path:
    if not folders:
        raise ValueError("no per-image GPA results")
    axis = settings.get("axis", "x")
    alignment = settings.get("alignment", "mask")
    if axis not in {"x", "y"} or alignment not in {"mask", "auto"}:
        raise ValueError("merge_gpa axis must be x/y and alignment mask/auto")
    sources = list(settings.get("sources", ["raw"]))
    fields = list(settings.get("fields", ["epsilon_xx", "epsilon_yy", "epsilon_xy", "rotation_xy"]))
    if not sources or not fields or set(sources) - SOURCES or set(fields) - FIELDS:
        raise ValueError("invalid or empty merge_gpa sources/fields")
    if h5_path.exists() and not overwrite:
        raise FileExistsError(f"HDF5 exists; set output.overwrite_hdf5: true to replace: {h5_path}")
    metadata = [json.loads((folder / "metadata.json").read_text(encoding="utf-8")) for folder in folders]
    scales = [(float(item["dx_nm"]), float(item["dy_nm"])) for item in metadata]
    if any(not np.allclose(value, scales[0], rtol=1e-4) for value in scales[1:]):
        raise ValueError("pixel scales differ; automatic resampling is disabled")
    dx, dy = scales[0]
    shapes = [(int(item["ny"]), int(item["nx"])) for item in metadata]
    if alignment == "mask":
        boundaries = []
        for folder in folders:
            raw_file = (numerical_root / folder.name if numerical_root else folder) / "raw" / "data.h5"
            with h5py.File(raw_file, "r") as handle:
                boundaries.append(_boundary(np.asarray(handle["raw_valid_combined"]), axis))
        target = round(float(np.mean(boundaries)))
    else:
        boundaries = [0] * len(folders)
        target = 0
    offsets = [_placement(shape, axis, boundary, target) for shape, boundary in zip(shapes, boundaries)]
    min_cross = min(offset[0 if axis == "x" else 1] for offset in offsets)
    offsets = [(y - min_cross, x) if axis == "x" else (y, x - min_cross) for y, x in offsets]
    if axis == "x":
        positions = np.cumsum([0] + [width for _height, width in shapes[:-1]])
        offsets = [(y, int(x + position)) for (y, x), position in zip(offsets, positions)]
    else:
        positions = np.cumsum([0] + [height for height, _width in shapes[:-1]])
        offsets = [(int(y + position), x) for (y, x), position in zip(offsets, positions)]
    height = max(y + h for (y, _x), (h, _w) in zip(offsets, shapes))
    width = max(x + w for (_y, x), (_h, w) in zip(offsets, shapes))
    png_folder.mkdir(parents=True, exist_ok=True)
    tem_png = (_save_direct_tem(metadata, offsets, (height, width), png_folder)
               if workflow == "GPA1st" else None)
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as handle:
        handle.attrs.update({"dx_nm": dx, "dy_nm": dy,
                             "extent_nm": [0.0, width * dx, 0.0, height * dy],
                             "workflow": workflow, "alignment": alignment,
                             "merge_axis": axis})
        if alignment == "mask" and axis == "x":
            handle.attrs["interface_y_nm"] = (height - 1 - (target - min_cross)) * dy
        for source in sources:
            for field in fields:
                canvas = np.full((height, width), np.nan, dtype=np.float32)
                for folder, (y, x), (h, w) in zip(folders, offsets, shapes):
                    canvas[y:y+h, x:x+w] = _load(folder, source, field, numerical_root)
                name = f"merge_{source}_{field}"
                handle.create_dataset(name, data=canvas, compression="gzip", compression_opts=1,
                                      shuffle=True, chunks=(min(256, height), min(1024, width)))
                if settings.get("export_png", True):
                    save_heatmap_png(png_folder / f"{name}.png", canvas, title=name,
                                     cmap="coolwarm", vmin=float(settings.get("strain_vmin", -0.015)) if "epsilon" in field else None,
                                     vmax=float(settings.get("strain_vmax", 0.015)) if "epsilon" in field else None,
                                     max_pixels=4_000_000,
                                     extent=(0, width * dx, 0, height * dy),
                                     xlabel="x (nm)", ylabel="y (nm)")
    write_json(png_folder / "merge_metadata.json", {"axis": axis, "alignment": alignment,
        "images": [folder.name for folder in folders], "boundaries_px": boundaries,
        "offsets_yx_px": offsets, "shape": [height, width], "hdf5": str(h5_path),
        "sources": sources, "fields": fields,
        "direct_tem_png": str(tem_png) if tem_png else None})
    return h5_path
