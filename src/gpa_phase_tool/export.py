from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import h5py
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .io_dm import sha256_file
from .models import GPAConfig, ImageMetadata, StageName, StageState


def result_folder(root: str | Path, source_path: str | Path) -> Path:
    stem = Path(source_path).stem
    return Path(root) / stem


def ensure_result_tree(root: str | Path, source_path: str | Path, layout: str = "nested") -> Path:
    folder = result_folder(root, source_path)
    if layout == "flat":
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    for name in ["00_input", "01_fft", "02_raw_phase", "03_system_corrected", "04_relative_detrended", "05_displacement_strain", "06_qc"]:
        (folder / name).mkdir(parents=True, exist_ok=True)
    return folder


def write_json(path: str | Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)


def save_metadata(folder: Path, metadata: ImageMetadata) -> None:
    payload = metadata.model_dump()
    source = Path(metadata.source_path)
    if source.exists() and source.is_file():
        payload["input_sha256"] = sha256_file(source)
    payload["software"] = {"python": platform.python_version(), "platform": platform.platform()}
    write_json(folder / "metadata.json", payload)


def save_config(folder: Path, config: GPAConfig) -> None:
    with open(folder / "config_used.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(config.model_dump_json()), handle, sort_keys=False, allow_unicode=True)


def save_stage_state(folder: Path, states: dict[StageName | str, StageState]) -> None:
    payload = {str(k.value if isinstance(k, StageName) else k): v.model_dump() for k, v in states.items()}
    write_json(folder / "stage_state.json", payload)


def save_h5(folder: Path, groups: dict[str, dict[str, Any]]) -> None:
    with h5py.File(folder / "results.h5", "w") as h5:
        for group_name, values in groups.items():
            group = h5.require_group(group_name)
            for key, value in values.items():
                if value is None:
                    continue
                if isinstance(value, (str, int, float, bool)):
                    group.attrs[key] = value
                else:
                    arr = np.asarray(value)
                    if arr.dtype.kind in {"U", "O"}:
                        group.attrs[key] = str(value)
                    else:
                        group.create_dataset(key, data=arr, compression="gzip")


def save_npy_tree(folder: Path, groups: dict[str, dict[str, Any]]) -> list[str]:
    written: list[str] = []
    for group_name, values in groups.items():
        group_folder = folder / group_name
        group_folder.mkdir(exist_ok=True)
        for key, value in values.items():
            if value is None or isinstance(value, (str, int, float, bool, list, dict)):
                continue
            path = group_folder / f"{key}.npy"
            np.save(path, np.asarray(value))
            written.append(str(path))
    return written


def _finite_range(arr: np.ndarray, percentile: tuple[float, float] = (1.0, 99.0)) -> tuple[float, float]:
    finite = np.asarray(arr, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.nanpercentile(finite, percentile)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        center = float(np.nanmean(finite)) if finite.size else 0.0
        return center - 0.5, center + 0.5
    return float(lo), float(hi)


def _resolve_range(arr: np.ndarray, vmin: float | None, vmax: float | None, percentile: tuple[float, float]) -> tuple[float, float]:
    auto_min, auto_max = _finite_range(arr, percentile=percentile)
    return (auto_min if vmin is None else vmin, auto_max if vmax is None else vmax)


def downsample_for_preview(array: np.ndarray, max_pixels: int = 1_000_000) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 2 or max_pixels <= 0 or arr.size <= max_pixels:
        return arr
    stride = int(np.ceil(np.sqrt(arr.size / max_pixels)))
    return arr[::stride, ::stride]


def save_heatmap_png(
    path: str | Path,
    array: np.ndarray,
    *,
    title: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    extent: tuple[float, float, float, float] | None = None,
    dpi: int = 180,
    max_pixels: int = 4_000_000,
    origin: str = "upper",
    percentile: tuple[float, float] = (1.0, 99.0),
) -> Path:
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"PNG heatmap expects a 2D array, got shape {arr.shape}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    arr = arr.astype(float, copy=False)
    arr = downsample_for_preview(arr, max_pixels=max_pixels)
    vmin, vmax = _resolve_range(arr, vmin, vmax, percentile)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    image = ax.imshow(arr, origin=origin, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, shrink=0.86)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def save_png_previews(
    folder: Path,
    groups: dict[str, dict[str, Any]],
    max_pixels: int = 4_000_000,
    extent: tuple[float, float, float, float] | None = None,
    reciprocal_extent: tuple[float, float, float, float] | None = None,
    strain_vmin: float = -0.015,
    strain_vmax: float = 0.015,
) -> list[str]:
    specs: dict[str, dict[str, tuple[str, str, float | None, float | None, tuple[float, float]]]] = {
        "00_input": {
            "image": ("DM3 atom image", "gray", None, None, (0.2, 99.8)),
        },
        "01_fft": {
            "log_power": ("FFT log power", "gray", None, None, (55.0, 99.95)),
            "mask_g1": ("g1 Gaussian mask", "gray", 0.0, 1.0, (0.0, 100.0)),
            "mask_g2": ("g2 Gaussian mask", "gray", 0.0, 1.0, (0.0, 100.0)),
        },
        "02_raw_phase": {
            "g1_amplitude": ("g1 amplitude", "gray", None, None, (0.5, 99.5)),
            "g2_amplitude": ("g2 amplitude", "gray", None, None, (0.5, 99.5)),
            "g1_wrapped": ("g1 wrapped phase [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
            "g2_wrapped": ("g2 wrapped phase [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
            "g1_unwrapped": ("g1 unwrapped phase", "hsv", None, None, (1.0, 99.0)),
            "g2_unwrapped": ("g2 unwrapped phase", "hsv", None, None, (1.0, 99.0)),
            "valid_combined": ("valid combined mask", "gray", 0.0, 1.0, (0.0, 100.0)),
            "phase_valid_mask": ("mask applied to unwrapped phase", "gray", 0.0, 1.0, (0.0, 100.0)),
        },
        "03_system_corrected": {
            "phi1_system": ("g1 system background", "hsv", None, None, (1.0, 99.0)),
            "phi2_system": ("g2 system background", "hsv", None, None, (1.0, 99.0)),
            "phi1_system_corrected": ("g1 system-corrected phase", "hsv", None, None, (1.0, 99.0)),
            "phi2_system_corrected": ("g2 system-corrected phase", "hsv", None, None, (1.0, 99.0)),
            "phi1_system_corrected_wrapped": ("g1 system-corrected wrapped [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
            "phi2_system_corrected_wrapped": ("g2 system-corrected wrapped [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
        },
        "04_relative_detrended": {
            "phi1_relative_detrended": ("g1 relative detrended phase", "hsv", None, None, (1.0, 99.0)),
            "phi2_relative_detrended": ("g2 relative detrended phase", "hsv", None, None, (1.0, 99.0)),
            "phi1_background": ("g1 detrend background", "hsv", None, None, (1.0, 99.0)),
            "phi2_background": ("g2 detrend background", "hsv", None, None, (1.0, 99.0)),
        },
        "05_displacement_strain": {
            "ux_nm": ("ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "uy_nm": ("uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "epsilon_xx": ("epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
            "epsilon_yy": ("epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
            "epsilon_xy": ("epsilon_xy shear strain", "coolwarm", None, None, (1.0, 99.0)),
            "rotation_xy": ("rotation omega_xy (rad)", "coolwarm", None, None, (1.0, 99.0)),
            "raw_ux_nm": ("raw phase ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "raw_uy_nm": ("raw phase uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "raw_epsilon_xx": ("raw phase epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
            "raw_epsilon_yy": ("raw phase epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
            "raw_epsilon_xy": ("raw phase epsilon_xy shear strain", "coolwarm", None, None, (1.0, 99.0)),
            "raw_rotation_xy": ("raw phase rotation omega_xy (rad)", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_ux_nm": ("system-corrected ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_uy_nm": ("system-corrected uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_epsilon_xx": ("system-corrected epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_epsilon_yy": ("system-corrected epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_epsilon_xy": ("system-corrected epsilon_xy shear strain", "coolwarm", None, None, (1.0, 99.0)),
            "system_corrected_rotation_xy": ("system-corrected rotation omega_xy (rad)", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_ux_nm": ("system background ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_uy_nm": ("system background uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_epsilon_xx": ("system background epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_epsilon_yy": ("system background epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_epsilon_xy": ("system background epsilon_xy shear strain", "coolwarm", None, None, (1.0, 99.0)),
            "system_background_rotation_xy": ("system background rotation omega_xy (rad)", "coolwarm", None, None, (1.0, 99.0)),
        },
    }
    written: list[str] = []
    for group_name, values in groups.items():
        for key, spec in specs.get(group_name, {}).items():
            if key not in values:
                continue
            value = values[key]
            if value is None or isinstance(value, (str, int, float, bool, list, dict)):
                continue
            title, cmap, vmin, vmax, percentile = spec
            if "epsilon_" in key:
                vmin = strain_vmin
                vmax = strain_vmax
            path = folder / group_name / "png" / f"{key}.png"
            if group_name == "01_fft" and reciprocal_extent is not None:
                plot_extent = reciprocal_extent
                xlabel = "qx (1/nm)"
                ylabel = "qy (1/nm)"
            else:
                plot_extent = extent
                xlabel = "x (nm)" if extent is not None else None
                ylabel = "y (nm)" if extent is not None else None
            save_heatmap_png(
                path,
                np.asarray(value),
                title=title,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                max_pixels=max_pixels,
                origin="upper",
                percentile=percentile,
                extent=plot_extent,
                xlabel=xlabel,
                ylabel=ylabel,
            )
            written.append(str(path))
    return written


def append_log(folder: Path, message: str) -> None:
    with open(folder / "processing.log", "a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")
