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
from .storage import H5_FILENAME, read_h5_array, write_h5_values
from .strain import compute_strain_from_displacement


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
    "merge_self_corrected_epsilon_xx": ("self_corrected/strain_self_corrected_epsilon_xx", "Merged self-corrected epsilon_xx", "coolwarm", (1.0, 99.0)),
    "merge_self_corrected_epsilon_yy": ("self_corrected/strain_self_corrected_epsilon_yy", "Merged self-corrected epsilon_yy", "coolwarm", (1.0, 99.0)),
    "merge_self_corrected_epsilon_xy": ("self_corrected/strain_self_corrected_epsilon_xy", "Merged self-corrected epsilon_xy", "coolwarm", (1.0, 99.0)),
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
        h5_path = stem.parent / H5_FILENAME
        if h5_path.exists():
            try:
                return read_h5_array(h5_path, stem.name, dtype=np.float32)
            except KeyError:
                pass
        npy_path = stem.with_suffix(".npy")
        if npy_path.exists():
            return np.asarray(np.load(npy_path, mmap_mode="r"), dtype=np.float32)
    if require_npy:
        raise FileNotFoundError(f"missing numerical array for merge: {relative_stem}. Run with --export both to create the category data.h5 first.")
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


def _read_interface(folder: Path) -> dict[str, Any]:
    path = folder / "raw" / "interface.json"
    if not path.exists():
        raise FileNotFoundError(f"missing interface metadata: {path}; re-run raw/full processing or use --merge-alignment bottom")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _trim_seam_edges(
    arrays: list[np.ndarray],
    image_folders: list[Path],
    trim_nm: float,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    if trim_nm <= 0 or len(arrays) <= 1:
        return arrays, {"enabled": False, "trim_nm_each_side": 0.0, "views": []}
    trimmed: list[np.ndarray] = []
    views: list[dict[str, Any]] = []
    last = len(arrays) - 1
    for index, (array, folder) in enumerate(zip(arrays, image_folders)):
        metadata = _read_metadata(folder)
        dx_nm = float(metadata.get("dx_nm", 0.0))
        if not np.isfinite(dx_nm) or dx_nm <= 0:
            raise ValueError(f"invalid dx_nm for seam trimming: {folder}")
        trim_px = max(1, int(round(trim_nm / dx_nm)))
        left_px = 0 if index == 0 else trim_px
        right_px = 0 if index == last else trim_px
        stop = array.shape[1] - right_px if right_px else array.shape[1]
        if left_px >= stop:
            raise ValueError(f"seam trim {trim_nm} nm removes the entire view: {folder.name}")
        trimmed.append(array[:, left_px:stop])
        views.append(
            {
                "image": folder.name,
                "left_px": left_px,
                "right_px": right_px,
                "left_nm": left_px * dx_nm,
                "right_nm": right_px * dx_nm,
                "retained_width_px": stop - left_px,
            }
        )
    return trimmed, {"enabled": True, "trim_nm_each_side": trim_nm, "views": views}


def _interface_aligned_concat(
    arrays: list[np.ndarray],
    image_folders: list[Path],
    *,
    fill_missing: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    interfaces = [_read_interface(folder) for folder in image_folders]
    rows = np.asarray([float(item["row_px"]) for item in interfaces], dtype=float)
    y_values = np.asarray([float(item["y_nm"]) for item in interfaces], dtype=float)
    common_row = int(np.ceil(np.max(rows)))
    row_offsets = [int(round(common_row - row)) for row in rows]
    height = max(offset + array.shape[0] for offset, array in zip(row_offsets, arrays))
    width = sum(array.shape[1] for array in arrays)
    output = np.full((height, width), np.nan, dtype=np.float32)
    x_offset = 0
    for array, row_offset in zip(arrays, row_offsets):
        output[row_offset : row_offset + array.shape[0], x_offset : x_offset + array.shape[1]] = array.astype(np.float32, copy=False)
        x_offset += array.shape[1]
    if fill_missing == "nearest":
        output = _fill_missing_nearest(output)
    return output, {
        "mode": "amorphous_crystal_interface",
        "target_interface_y_nm": float(np.mean(y_values)),
        "common_interface_row_px": common_row,
        "source_interface_y_nm": y_values.tolist(),
        "source_interface_row_px": rows.tolist(),
        "row_offsets_px": row_offsets,
    }


def _save_merge_mapping_png(
    path: Path,
    array: np.ndarray,
    *,
    title: str,
    cmap: str,
    extent: tuple[float, float, float, float],
    percentile: tuple[float, float],
    max_pixels: int,
    vmin: float | None = None,
    vmax: float | None = None,
    mask_above_row: float | None = None,
    dpi: int = 600,
) -> tuple[Path, float, float]:
    arr = np.asarray(array, dtype=np.float32)
    source_height = arr.shape[0]
    arr = downsample_for_preview(arr, max_pixels=max_pixels).astype(float, copy=False)
    if mask_above_row is not None:
        display_row = int(np.ceil(float(mask_above_row) * arr.shape[0] / source_height))
        arr = np.array(arr, copy=True)
        arr[: max(0, min(display_row, arr.shape[0])), :] = np.nan
    vmin, vmax = _resolve_range(arr, vmin, vmax, percentile)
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


def _axis_from_metadata(image_folders: list[Path], merged: np.ndarray, alignment: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], list[str]]:
    warnings: list[str] = []
    metas = [_read_metadata(folder) for folder in image_folders]
    dx_values = [float(meta.get("dx_nm", np.nan)) for meta in metas]
    dy_values = [float(meta.get("dy_nm", np.nan)) for meta in metas]
    dx = next((value for value in dx_values if np.isfinite(value) and value > 0), 1.0)
    dy = next((value for value in dy_values if np.isfinite(value) and value > 0), 1.0)
    if any(np.isfinite(value) and abs(value - dx) > max(dx, 1.0) * 1e-6 for value in dx_values):
        warnings.append("merge input dx_nm values differ; rough pixel concatenation used with first valid dx_nm")
    if any(np.isfinite(value) and abs(value - dy) > max(dy, 1.0) * 1e-6 for value in dy_values):
        warnings.append("merge input dy_nm values differ; alignment used with first valid dy_nm")
    x_nm = np.arange(merged.shape[1], dtype=np.float32) * dx
    if alignment and alignment.get("mode") == "amorphous_crystal_interface":
        common_row = float(alignment["common_interface_row_px"])
        target_y = float(alignment["target_interface_y_nm"])
        y_nm = target_y + (common_row - np.arange(merged.shape[0], dtype=np.float32)) * dy
        extent = (0.0, float(merged.shape[1] * dx), float(y_nm[-1] - 0.5 * dy), float(y_nm[0] + 0.5 * dy))
    else:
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
    alignment_mode: str = "interface",
    strain_vmin: float = -0.015,
    strain_vmax: float = 0.015,
    remove_amorphous_png: bool = False,
    seam_trim_nm: float = 0.0,
    strain_only: bool = False,
) -> MergeResult:
    sample_folder = Path(output_root) / sample_id
    if not sample_folder.exists():
        raise FileNotFoundError(f"sample result folder not found: {sample_folder}")
    image_folders = sorted([p for p in sample_folder.iterdir() if p.is_dir() and not p.name.startswith("Merge")], key=image_sort_key)
    if not image_folders:
        raise FileNotFoundError(f"no image result folders found under {sample_folder}")

    merge_folder = sample_folder / "Merge"
    merge_folder.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    warnings: list[str] = []
    axis_payload: dict[str, Any] = {}
    alignment_payload: dict[str, Any] = {"mode": "bottom"}
    final_data_path = merge_folder / "merged_strain.h5"
    if save_npy:
        final_data_path.unlink(missing_ok=True)
    selected_targets = {
        name: spec for name, spec in MERGE_TARGETS.items() if not strain_only or "epsilon_" in name
    }

    for output_name, (relative_stem, title, cmap, percentile) in selected_targets.items():
        arrays = []
        try:
            for folder in image_folders:
                arrays.append(_load_npy_or_png(folder, relative_stem, require_npy=not relative_stem.endswith("input_image")))
        except FileNotFoundError as exc:
            if output_name.startswith("merge_self_corrected_"):
                warnings.append(f"optional self-corrected merge skipped: {exc}")
                continue
            raise
        arrays, seam_payload = _trim_seam_edges(arrays, image_folders, seam_trim_nm)
        if alignment_mode == "interface":
            merged, alignment_payload = _interface_aligned_concat(arrays, image_folders, fill_missing=fill_missing)
        elif alignment_mode == "bottom":
            merged = _bottom_aligned_concat(arrays, fill_missing=fill_missing)
            alignment_payload = {"mode": "bottom"}
        else:
            raise ValueError(f"unsupported merge alignment mode: {alignment_mode}")
        alignment_payload["seam_trim"] = seam_payload
        if remove_amorphous_png and alignment_payload.get("mode") != "amorphous_crystal_interface":
            raise ValueError("--merge-remove-amorphous requires interface alignment")
        x_nm, y_nm, extent, axis_warnings = _axis_from_metadata(image_folders, merged, alignment_payload)
        warnings.extend(axis_warnings)
        if save_npy and "epsilon_" in output_name:
            write_h5_values(final_data_path, {output_name: merged})
            if str(final_data_path) not in written:
                written.append(str(final_data_path))
        if save_png:
            path, vmin, vmax = _save_merge_mapping_png(
                merge_folder / f"{output_name}.png",
                merged,
                title=title,
                cmap=cmap,
                max_pixels=png_max_pixels,
                percentile=percentile,
                extent=extent,
                vmin=strain_vmin if "epsilon_" in output_name else None,
                vmax=strain_vmax if "epsilon_" in output_name else None,
                mask_above_row=alignment_payload.get("common_interface_row_px") if remove_amorphous_png else None,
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
        if not axis_payload:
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
        write_h5_values(
            final_data_path,
            {
                "sample_id": sample_id,
                "dx_nm": float(x_nm[1] - x_nm[0]) if x_nm.size > 1 else 0.0,
                "dy_nm": float(abs(y_nm[1] - y_nm[0])) if y_nm.size > 1 else 0.0,
                "extent_nm": list(extent),
                "strain_range": [strain_vmin, strain_vmax],
                "interface_y_nm": (
                    float(alignment_payload["target_interface_y_nm"])
                    if alignment_payload.get("mode") == "amorphous_crystal_interface"
                    else np.nan
                ),
            },
        )

    write_json(
        merge_folder / "merge_metadata.json",
        {
            "sample_id": sample_id,
            "ordered_images": [folder.name for folder in image_folders],
            "fill_missing": fill_missing,
            "axis": axis_payload,
            "alignment": alignment_payload,
            "strain_range": [strain_vmin, strain_vmax],
            "remove_amorphous_png": remove_amorphous_png,
            "targets": list(selected_targets),
            "numerical_output": str(final_data_path) if save_npy else None,
            "strain_only": strain_only,
            "warnings": sorted(set(warnings)),
        },
    )
    written.append(str(merge_folder / "merge_metadata.json"))
    return MergeResult(merge_folder, written, [folder.name for folder in image_folders], sorted(set(warnings)))


DISPLACEMENT_PATHS = {
    "raw": ("raw/strain_raw_ux_nm", "raw/strain_raw_uy_nm"),
    "system_corrected": ("system_corrected/strain_system_corrected_ux_nm", "system_corrected/strain_system_corrected_uy_nm"),
    "self_corrected": ("self_corrected/strain_self_corrected_ux_nm", "self_corrected/strain_self_corrected_uy_nm"),
    "relative_detrended": ("relative_detrended/strain_relative_detrended_ux_nm", "relative_detrended/strain_relative_detrended_uy_nm"),
}


def merge_displacement_then_strain(
    output_root: str | Path,
    sample_id: str,
    *,
    source: str = "system_corrected",
    save_png: bool = True,
    save_npy: bool = False,
    png_max_pixels: int = 4_000_000,
    fill_missing: str = "nearest",
    alignment_mode: str = "interface",
    strain_vmin: float = -0.015,
    strain_vmax: float = 0.015,
    remove_amorphous_png: bool = False,
    seam_trim_nm: float = 0.0,
    strain_only: bool = True,
) -> MergeResult:
    if source not in DISPLACEMENT_PATHS:
        raise ValueError(f"unsupported displacement merge source: {source}")
    sample_folder = Path(output_root) / sample_id
    if not sample_folder.exists():
        raise FileNotFoundError(f"sample result folder not found: {sample_folder}")
    image_folders = sorted([path for path in sample_folder.iterdir() if path.is_dir() and not path.name.startswith("Merge")], key=image_sort_key)
    if not image_folders:
        raise FileNotFoundError(f"no image result folders found under {sample_folder}")
    ux_stem, uy_stem = DISPLACEMENT_PATHS[source]
    folder = sample_folder / "MergeDisplacement" / source
    folder.mkdir(parents=True, exist_ok=True)

    def merge_component(relative_stem: str) -> tuple[np.ndarray, dict[str, Any]]:
        arrays = [_load_npy_or_png(image_folder, relative_stem, require_npy=True) for image_folder in image_folders]
        arrays, seam_payload = _trim_seam_edges(arrays, image_folders, seam_trim_nm)
        if alignment_mode == "interface":
            merged, alignment = _interface_aligned_concat(arrays, image_folders, fill_missing=fill_missing)
        elif alignment_mode == "bottom":
            merged = _bottom_aligned_concat(arrays, fill_missing=fill_missing)
            alignment = {"mode": "bottom"}
        else:
            raise ValueError(f"unsupported merge alignment mode: {alignment_mode}")
        alignment["seam_trim"] = seam_payload
        return merged, alignment

    ux_array, alignment = merge_component(ux_stem)
    ux_path = folder / ".tmp_merged_ux_nm.npy"
    np.save(ux_path, ux_array)
    del ux_array
    ux = np.load(ux_path, mmap_mode="r")
    uy_array, uy_alignment = merge_component(uy_stem)
    uy_path = folder / ".tmp_merged_uy_nm.npy"
    np.save(uy_path, uy_array)
    del uy_array
    uy = np.load(uy_path, mmap_mode="r")
    warnings: list[str] = []
    if remove_amorphous_png and alignment.get("mode") != "amorphous_crystal_interface":
        raise ValueError("--merge-remove-amorphous requires interface alignment")
    if uy_alignment != alignment:
        warnings.append("ux and uy alignment metadata differ")

    metadata = [_read_metadata(image_folder) for image_folder in image_folders]
    dx_nm = next(float(item["dx_nm"]) for item in metadata if float(item.get("dx_nm", 0)) > 0)
    dy_nm = next(float(item["dy_nm"]) for item in metadata if float(item.get("dy_nm", 0)) > 0)
    strain_names = ["merged_epsilon_xx", "merged_epsilon_yy", "merged_epsilon_xy", "merged_rotation_xy"]
    strain_paths = [folder / f".tmp_{name}.npy" for name in strain_names]
    if ux.size <= 20_000_000:
        for path, values in zip(strain_paths, compute_strain_from_displacement(ux, uy, dx_nm, dy_nm)):
            np.save(path, values)
    else:
        outputs = [np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=ux.shape) for path in strain_paths]
        chunk_width = 1024
        for start in range(0, ux.shape[1], chunk_width):
            end = min(start + chunk_width, ux.shape[1])
            halo_start = max(0, start - 1)
            halo_end = min(ux.shape[1], end + 1)
            chunks = compute_strain_from_displacement(ux[:, halo_start:halo_end], uy[:, halo_start:halo_end], dx_nm, dy_nm)
            local_start = start - halo_start
            local_end = local_start + end - start
            for output, chunk in zip(outputs, chunks):
                output[:, start:end] = chunk[:, local_start:local_end]
        for output in outputs:
            output.flush()
        del outputs
    exx, eyy, exy, rotation = [np.load(path, mmap_mode="r") for path in strain_paths]
    x_nm, y_nm, extent, axis_warnings = _axis_from_metadata(image_folders, ux, alignment)
    warnings.extend(axis_warnings)
    values = {
        "merged_ux_nm": (ux, "Merged ux displacement (nm)"),
        "merged_uy_nm": (uy, "Merged uy displacement (nm)"),
        "merged_epsilon_xx": (exx, "Strain from merged displacement: epsilon_xx"),
        "merged_epsilon_yy": (eyy, "Strain from merged displacement: epsilon_yy"),
        "merged_epsilon_xy": (exy, "Strain from merged displacement: epsilon_xy"),
        "merged_rotation_xy": (rotation, "Rotation from merged displacement"),
    }
    written: list[str] = []
    final_data_path = folder / "merged_strain.h5"
    if save_npy:
        final_data_path.unlink(missing_ok=True)
    for name, (array, title) in values.items():
        if save_npy and "epsilon_" in name:
            write_h5_values(final_data_path, {name: array})
            if str(final_data_path) not in written:
                written.append(str(final_data_path))
        if save_png:
            path, vmin, vmax = _save_merge_mapping_png(
                folder / f"{name}.png",
                array,
                title=title,
                cmap="coolwarm",
                extent=extent,
                percentile=(1.0, 99.0),
                max_pixels=png_max_pixels,
                vmin=strain_vmin if "epsilon_" in name else None,
                vmax=strain_vmax if "epsilon_" in name else None,
                mask_above_row=alignment.get("common_interface_row_px") if remove_amorphous_png else None,
            )
            written.append(str(path))
            colorbar = _save_merge_colorbar_png(folder / f"{name}_colorbar.png", title=title, cmap="coolwarm", vmin=vmin, vmax=vmax)
            written.append(str(colorbar))
    metadata_path = folder / "merge_metadata.json"
    if save_npy:
        write_h5_values(
            final_data_path,
            {
                "sample_id": sample_id,
                "source": source,
                "dx_nm": dx_nm,
                "dy_nm": dy_nm,
                "extent_nm": list(extent),
                "strain_range": [strain_vmin, strain_vmax],
                "interface_y_nm": (
                    float(alignment["target_interface_y_nm"])
                    if alignment.get("mode") == "amorphous_crystal_interface"
                    else np.nan
                ),
            },
        )
    write_json(
        metadata_path,
        {
            "sample_id": sample_id,
            "source": source,
            "method": "merge_displacement_then_differentiate",
            "ordered_images": [image_folder.name for image_folder in image_folders],
            "alignment": alignment,
            "fill_missing": fill_missing,
            "strain_range": [strain_vmin, strain_vmax],
            "remove_amorphous_png": remove_amorphous_png,
            "strain_only": True,
            "numerical_output": str(final_data_path) if save_npy else None,
            "warnings": sorted(set(warnings)),
        },
    )
    written.append(str(metadata_path))
    for array in (ux, uy, exx, eyy, exy, rotation):
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
    del values, ux, uy, exx, eyy, exy, rotation
    for path in [ux_path, uy_path, *strain_paths]:
        path.unlink(missing_ok=True)
    return MergeResult(folder, written, [image_folder.name for image_folder in image_folders], sorted(set(warnings)))
