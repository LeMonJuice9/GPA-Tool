from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from .export import _resolve_range, downsample_for_preview, write_json


MERGE_TARGETS: dict[str, tuple[str, str, str, tuple[float, float]]] = {
    "merge_input_image": ("input_fft/input_image", "Merged atom image", "gray", (0.2, 99.8)),
    "merge_raw_epsilon_xx": ("raw/strain_raw_epsilon_xx", "Merged raw epsilon_xx", "coolwarm", (1.0, 99.0)),
    "merge_raw_epsilon_yy": ("raw/strain_raw_epsilon_yy", "Merged raw epsilon_yy", "coolwarm", (1.0, 99.0)),
    "merge_raw_epsilon_xy": ("raw/strain_raw_epsilon_xy", "Merged raw epsilon_xy", "coolwarm", (1.0, 99.0)),
    "merge_system_corrected_epsilon_xx": (
        "system_corrected/strain_system_corrected_epsilon_xx",
        "Merged system-corrected epsilon_xx",
        "coolwarm",
        (1.0, 99.0),
    ),
    "merge_system_corrected_epsilon_yy": (
        "system_corrected/strain_system_corrected_epsilon_yy",
        "Merged system-corrected epsilon_yy",
        "coolwarm",
        (1.0, 99.0),
    ),
    "merge_system_corrected_epsilon_xy": (
        "system_corrected/strain_system_corrected_epsilon_xy",
        "Merged system-corrected epsilon_xy",
        "coolwarm",
        (1.0, 99.0),
    ),
}


@dataclass
class MergeResult:
    folder: Path
    written: list[str]
    ordered_images: list[str]
    warnings: list[str]


def image_sort_key(path: Path) -> tuple[int, Any]:
    match = re.search(r"(\d{1,2})(?!.*\d)", path.name)
    if match:
        return 0, int(match.group(1))
    return 1, [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _read_metadata(folder: Path) -> dict[str, Any]:
    path = folder / "metadata.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _candidate_paths(image_folder: Path, relative_stem: str) -> tuple[Path, Path]:
    categorized = image_folder / relative_stem
    legacy = image_folder / Path(relative_stem).name
    return categorized, legacy


def _load_npy_or_png(image_folder: Path, relative_stem: str, *, require_npy: bool) -> np.ndarray:
    categorized, legacy = _candidate_paths(image_folder, relative_stem)
    for stem in (categorized, legacy):
        npy_path = stem.with_suffix(".npy")
        if npy_path.exists():
            return np.asarray(np.load(npy_path), dtype=np.float32)
    if require_npy:
        raise FileNotFoundError(f"missing numerical array for merge: {relative_stem}. Run with --export both or save the corresponding NPY first.")
    for stem in (categorized, legacy):
        png_path = stem.with_suffix(".png")
        if png_path.exists():
            arr = np.asarray(mpimg.imread(png_path), dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., :3].mean(axis=2)
            return arr
    raise FileNotFoundError(f"missing merge input: {relative_stem}")


def _fill_missing_nearest(canvas: np.ndarray) -> np.ndarray:
    mask = np.isfinite(canvas)
    if mask.all() or not mask.any():
        return canvas
    try:
        from scipy import ndimage

        indices = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        return canvas[tuple(indices)].astype(np.float32, copy=False)
    except Exception:
        return canvas


def _bottom_aligned_concat(arrays: list[np.ndarray], *, fill_missing: str) -> np.ndarray:
    heights = [arr.shape[0] for arr in arrays]
    widths = [arr.shape[1] for arr in arrays]
    out = np.full((max(heights), sum(widths)), np.nan, dtype=np.float32)
    x0 = 0
    for arr, height, width in zip(arrays, heights, widths):
        y0 = out.shape[0] - height
        out[y0:, x0 : x0 + width] = arr.astype(np.float32, copy=False)
        x0 += width
    if fill_missing == "nearest":
        out = _fill_missing_nearest(out)
    return out


def _save_merge_mapping_png(
    path: Path,
    array: np.ndarray,
    *,
    title: str,
    cmap: str,
    extent: tuple[float, float, float, float],
    percentile: tuple[float, float],
    max_pixels: int,
    dpi: int = 600,
) -> tuple[Path, float, float]:
    arr = np.asarray(array, dtype=np.float32)
    arr = downsample_for_preview(arr, max_pixels=max_pixels).astype(float, copy=False)
    vmin, vmax = _resolve_range(arr, None, None, percentile)
    width_px = max(1, arr.shape[1])
    height_px = max(1, arr.shape[0])
    width_in = max(4.0, min(20.0, width_px / dpi))
    height_in = max(1.5, min(8.0, height_px / dpi))
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"]})
    fig, ax = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)
    ax.imshow(arr, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path, float(vmin), float(vmax)


def _save_merge_colorbar_png(
    path: Path,
    *,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    dpi: int = 600,
) -> Path:
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"]})
    fig, ax = plt.subplots(figsize=(4.8, 0.75), constrained_layout=True)
    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cbar.set_label(title)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _axis_from_metadata(image_folders: list[Path], merged: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], list[str]]:
    warnings: list[str] = []
    metas = [_read_metadata(folder) for folder in image_folders]
    dx_values = [float(meta.get("dx_nm", np.nan)) for meta in metas]
    dy_values = [float(meta.get("dy_nm", np.nan)) for meta in metas]
    dx = next((value for value in dx_values if np.isfinite(value) and value > 0), 1.0)
    dy = next((value for value in dy_values if np.isfinite(value) and value > 0), 1.0)
    if any(np.isfinite(value) and abs(value - dx) > max(dx, 1.0) * 1e-6 for value in dx_values):
        warnings.append("merge input dx_nm values differ; rough pixel concatenation used with first valid dx_nm")
    if any(np.isfinite(value) and abs(value - dy) > max(dy, 1.0) * 1e-6 for value in dy_values):
        warnings.append("merge input dy_nm values differ; bottom alignment used with first valid dy_nm")
    x_nm = np.arange(merged.shape[1], dtype=np.float32) * dx
    y_nm = (merged.shape[0] - 1 - np.arange(merged.shape[0], dtype=np.float32)) * dy
    extent = (0.0, float(merged.shape[1] * dx), 0.0, float(merged.shape[0] * dy))
    return x_nm, y_nm, extent, warnings


def merge_sample_results(
    output_root: str | Path,
    sample_id: str,
    *,
    save_png: bool = True,
    save_npy: bool = False,
    png_max_pixels: int = 4_000_000,
    fill_missing: str = "nearest",
) -> MergeResult:
    sample_folder = Path(output_root) / sample_id
    if not sample_folder.exists():
        raise FileNotFoundError(f"sample result folder not found: {sample_folder}")
    image_folders = sorted([p for p in sample_folder.iterdir() if p.is_dir() and p.name != "Merge"], key=image_sort_key)
    if not image_folders:
        raise FileNotFoundError(f"no image result folders found under {sample_folder}")

    merge_folder = sample_folder / "Merge"
    merge_folder.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    warnings: list[str] = []
    axis_payload: dict[str, Any] = {}

    for output_name, (relative_stem, title, cmap, percentile) in MERGE_TARGETS.items():
        arrays = []
        for folder in image_folders:
            arrays.append(_load_npy_or_png(folder, relative_stem, require_npy=not relative_stem.endswith("input_image")))
        merged = _bottom_aligned_concat(arrays, fill_missing=fill_missing)
        x_nm, y_nm, extent, axis_warnings = _axis_from_metadata(image_folders, merged)
        warnings.extend(axis_warnings)
        if save_npy:
            np.save(merge_folder / f"{output_name}.npy", merged)
            written.append(str(merge_folder / f"{output_name}.npy"))
        if save_png:
            path, vmin, vmax = _save_merge_mapping_png(
                merge_folder / f"{output_name}.png",
                merged,
                title=title,
                cmap=cmap,
                max_pixels=png_max_pixels,
                percentile=percentile,
                extent=extent,
            )
            written.append(str(path))
            colorbar_path = _save_merge_colorbar_png(
                merge_folder / f"{output_name}_colorbar.png",
                title=title,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            written.append(str(colorbar_path))
        if output_name == "merge_input_image":
            axis_payload = {
                "extent_nm": list(extent),
                "nx": int(merged.shape[1]),
                "ny": int(merged.shape[0]),
                "x_min_nm": float(x_nm[0]) if x_nm.size else 0.0,
                "x_max_nm": float(x_nm[-1]) if x_nm.size else 0.0,
                "y_min_nm": float(np.nanmin(y_nm)) if y_nm.size else 0.0,
                "y_max_nm": float(np.nanmax(y_nm)) if y_nm.size else 0.0,
            }
            if save_npy:
                np.save(merge_folder / "merge_x_nm.npy", x_nm)
                np.save(merge_folder / "merge_y_nm.npy", y_nm)
                written.extend([str(merge_folder / "merge_x_nm.npy"), str(merge_folder / "merge_y_nm.npy")])

    write_json(
        merge_folder / "merge_metadata.json",
        {
            "sample_id": sample_id,
            "ordered_images": [folder.name for folder in image_folders],
            "fill_missing": fill_missing,
            "axis": axis_payload,
            "targets": list(MERGE_TARGETS),
            "warnings": sorted(set(warnings)),
        },
    )
    written.append(str(merge_folder / "merge_metadata.json"))
    return MergeResult(merge_folder, written, [folder.name for folder in image_folders], sorted(set(warnings)))
