"""独立的 HDF5 应变场分析核心。

本模块只依赖 HDF5 中的应变数据和物理坐标元数据，不导入 GPA 主项目。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from scipy.optimize import curve_fit

# 避免独立运行环境无法写入用户级 Matplotlib 缓存目录。
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


Direction = Literal["x", "y"]
SOURCE_ALIASES = {
    "systemcorrected": "system_corrected",
    "system-corrected": "system_corrected",
    "system_corrected": "system_corrected",
    "raw": "raw",
    "selfcorrected": "self_corrected",
    "self_corrected": "self_corrected",
    "relative": "relative_detrended",
    "relative_detrended": "relative_detrended",
}


@dataclass(frozen=True)
class FieldInfo:
    dataset: str
    source: str
    component: str
    shape: tuple[int, int]
    dx_nm: float
    dy_nm: float
    extent_nm: tuple[float, float, float, float]
    interface_y_nm: float | None


@dataclass(frozen=True)
class Region:
    values: np.ndarray
    x_nm: np.ndarray
    y_nm: np.ndarray


def _normal(x: np.ndarray, amplitude: float, mean: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


class H5StrainReader:
    """按物理 nm 坐标从 HDF5 中仅读取所需矩形区域。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"HDF5 文件不存在: {self.path}")

    def available_fields(self) -> list[str]:
        with h5py.File(self.path, "r") as handle:
            return sorted(
                name for name, obj in handle.items()
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and "epsilon_" in name
            )

    def field_info(self, source: str = "system_corrected", component: str = "epsilon_xx") -> FieldInfo:
        normalized = SOURCE_ALIASES.get(source.lower().replace(" ", ""), source.lower())
        component = component.lower()
        with h5py.File(self.path, "r") as handle:
            fields = self.available_fields()
            exact = [
                f"merge_{normalized}_{component}",
                f"strain_{normalized}_{component}",
                f"merged_{component}" if normalized == "system_corrected" else "",
            ]
            dataset = next((name for name in exact if name and name in handle), None)
            if dataset is None:
                matches = [name for name in fields if normalized in name and name.endswith(component)]
                if len(matches) != 1:
                    raise KeyError(
                        f"无法唯一确定应变场 source={source!r}, component={component!r}; "
                        f"可用数据集: {fields}"
                    )
                dataset = matches[0]
            obj = handle[dataset]
            ny, nx = obj.shape
            dx = float(handle.attrs.get("dx_nm", obj.attrs.get("dx_nm", np.nan)))
            dy = float(handle.attrs.get("dy_nm", obj.attrs.get("dy_nm", np.nan)))
            if not np.isfinite(dx) or dx <= 0 or not np.isfinite(dy) or dy <= 0:
                raise ValueError("HDF5 缺少有效的 dx_nm/dy_nm 属性")
            raw_extent = handle.attrs.get("extent_nm", obj.attrs.get("extent_nm"))
            if raw_extent is None:
                extent = (0.0, nx * dx, 0.0, ny * dy)
            else:
                extent = tuple(float(value) for value in raw_extent)
                if len(extent) != 4:
                    raise ValueError("extent_nm 必须为 [x_min, x_max, y_min, y_max]")
            interface = handle.attrs.get(
                "interface_y_nm", handle.attrs.get("amorphous_crystal_interface_y_nm", None)
            )
            interface_y = float(interface) if interface is not None else None
            return FieldInfo(dataset, normalized, component, (ny, nx), dx, dy, extent, interface_y)

    @staticmethod
    def _axes(info: FieldInfo) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = info.shape
        x0, _x1, _y0, y1 = info.extent_nm
        # 与 GPA 合并代码一致：x 从 0 递增，数组 row 向下而物理 y 向上。
        x = x0 + np.arange(nx, dtype=np.float64) * info.dx_nm
        y = y1 - 0.5 * info.dy_nm - np.arange(ny, dtype=np.float64) * info.dy_nm
        return x, y

    def coordinate_bounds(
        self,
        source: str = "system_corrected",
        component: str = "epsilon_xx",
    ) -> tuple[float, float, float, float]:
        """返回数据像素中心的 (x_min, x_max, y_min, y_max)，单位 nm。"""
        info = self.field_info(source, component)
        x, y = self._axes(info)
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())

    def read_region(
        self,
        *,
        source: str = "system_corrected",
        component: str = "epsilon_xx",
        x1_nm: float,
        x2_nm: float,
        y1_nm: float,
        y2_nm: float,
    ) -> tuple[FieldInfo, Region]:
        info = self.field_info(source, component)
        if x1_nm > x2_nm or y1_nm > y2_nm:
            raise ValueError("区域边界必须满足 x1 <= x2 且 y1 <= y2")
        x, y = self._axes(info)
        x_idx = np.flatnonzero((x >= x1_nm) & (x <= x2_nm))
        y_idx = np.flatnonzero((y >= y1_nm) & (y <= y2_nm))
        if x_idx.size == 0 or y_idx.size == 0:
            raise ValueError(
                f"请求区域不含像素；数据范围 x=[{x.min():.6g}, {x.max():.6g}] nm, "
                f"y=[{y.min():.6g}, {y.max():.6g}] nm"
            )
        row_slice = slice(int(y_idx[0]), int(y_idx[-1]) + 1)
        col_slice = slice(int(x_idx[0]), int(x_idx[-1]) + 1)
        with h5py.File(self.path, "r") as handle:
            values = np.asarray(handle[info.dataset][row_slice, col_slice], dtype=np.float64)
        return info, Region(values, x[col_slice], y[row_slice])


def _output_folder(root: str | Path, sample_name: str) -> Path:
    folder = Path(root) / sample_name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _save_profile(path: Path, coordinate: np.ndarray, strain: np.ndarray) -> None:
    data = np.column_stack((coordinate, strain))
    np.savetxt(path, data, fmt="%.10g", delimiter="\t", header="coordinate_nm\tstrain")


def _plot_profile(path: Path, coordinate: np.ndarray, strain: np.ndarray, axis_name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.plot(coordinate, strain, linewidth=1.3)
    ax.set(xlabel=f"{axis_name} (nm)", ylabel="Strain", title=title)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def line_scan(
    reader: H5StrainReader,
    output_root: str | Path,
    sample_name: str,
    *,
    source: str = "system_corrected",
    component: str = "epsilon_xx",
    x1_nm: float,
    x2_nm: float,
    y1_nm: float,
    y2_nm: float,
    average_direction: Direction = "y",
) -> list[Path]:
    info, region = reader.read_region(
        source=source, component=component, x1_nm=x1_nm, x2_nm=x2_nm, y1_nm=y1_nm, y2_nm=y2_nm
    )
    if average_direction == "y":
        coordinate, strain, axis_name = region.x_nm, np.nanmean(region.values, axis=0), "x"
    elif average_direction == "x":
        coordinate, strain, axis_name = region.y_nm, np.nanmean(region.values, axis=1), "y"
    else:
        raise ValueError("average_direction 只能是 x 或 y")
    prefix = f"LineScan_{info.source}_{info.component}_avg-{average_direction}"
    folder = _output_folder(output_root, sample_name)
    txt, png = folder / f"{prefix}.txt", folder / f"{prefix}.png"
    _save_profile(txt, coordinate, strain)
    _plot_profile(png, coordinate, strain, axis_name, prefix)
    return [txt, png]


def surface_avg(
    reader: H5StrainReader,
    output_root: str | Path,
    sample_name: str,
    *,
    source: str = "system_corrected",
    component: str = "epsilon_xx",
    x1_nm: float,
    x2_nm: float,
    thickness_nm: float,
) -> list[Path]:
    if not np.isfinite(thickness_nm) or thickness_nm <= 0:
        raise ValueError("SurfaceAvg 的 thickness_nm 必须为正数")
    info = reader.field_info(source, component)
    if info.interface_y_nm is None:
        raise ValueError("HDF5 中缺少 interface_y_nm，无法执行 SurfaceAvg")
    y1_nm = info.interface_y_nm - thickness_nm
    _, region = reader.read_region(
        source=source,
        component=component,
        x1_nm=x1_nm,
        x2_nm=x2_nm,
        y1_nm=y1_nm,
        y2_nm=info.interface_y_nm,
    )
    strain = np.nanmean(region.values, axis=0)
    prefix = f"SurfaceAvg_{info.source}_{info.component}_t-{thickness_nm:g}nm"
    folder = _output_folder(output_root, sample_name)
    txt, png = folder / f"{prefix}.txt", folder / f"{prefix}.png"
    _save_profile(txt, region.x_nm, strain)
    _plot_profile(
        png,
        region.x_nm,
        strain,
        "x",
        f"{prefix} (interface={info.interface_y_nm:.6g} nm)",
    )
    return [txt, png]


def _gaussian_histogram_fit(values: np.ndarray, nbin: int) -> tuple[float, float]:
    finite = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if finite.size < 3:
        return np.nan, np.nan
    initial_mean = float(np.mean(finite))
    initial_std = float(np.std(finite, ddof=0))
    if initial_std <= np.finfo(float).eps:
        return initial_mean, 0.0
    counts, edges = np.histogram(finite, bins=nbin)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    try:
        params, _ = curve_fit(
            _normal,
            centers[keep],
            counts[keep].astype(float),
            p0=(float(counts.max()), initial_mean, initial_std),
            bounds=([0.0, float(finite.min()), np.finfo(float).eps], [np.inf, float(finite.max()), np.inf]),
            maxfev=20_000,
        )
        return float(params[1]), abs(float(params[2]))
    except (RuntimeError, ValueError, FloatingPointError):
        return initial_mean, initial_std


def region_statistic(
    reader: H5StrainReader,
    output_root: str | Path,
    sample_name: str,
    *,
    source: str = "system_corrected",
    component: str = "epsilon_xx",
    x1_nm: float,
    x2_nm: float,
    y1_nm: float | None = None,
    thickness_nm: float | None = None,
    direction: Direction = "x",
    k: int = 100,
    nbin: int = 800,
) -> list[Path]:
    if k < 1 or nbin < 2:
        raise ValueError("k 必须 >= 1，nbin 必须 >= 2")
    info = reader.field_info(source, component)
    if info.interface_y_nm is None:
        raise ValueError("HDF5 中缺少 interface_y_nm，无法执行 RegionStatistic")
    if y1_nm is not None and thickness_nm is not None:
        raise ValueError("RegionStatistic 的 y1_nm 和 thickness_nm 只能指定一个")
    if thickness_nm is not None:
        if not np.isfinite(thickness_nm) or thickness_nm <= 0:
            raise ValueError("RegionStatistic 的 thickness_nm 必须为正数")
        y1_nm = info.interface_y_nm - thickness_nm
        selection_label = f"t-{thickness_nm:g}nm"
    elif y1_nm is not None:
        selection_label = f"y1-{y1_nm:g}nm"
    else:
        raise ValueError("RegionStatistic 必须指定 y1_nm 或 thickness_nm")
    _, region = reader.read_region(
        source=source, component=component, x1_nm=x1_nm, x2_nm=x2_nm,
        y1_nm=y1_nm, y2_nm=info.interface_y_nm,
    )
    axis_values = region.x_nm if direction == "x" else region.y_nm if direction == "y" else None
    split_axis = 1 if direction == "x" else 0 if direction == "y" else None
    if axis_values is None or split_axis is None:
        raise ValueError("direction 只能是 x 或 y")
    if k > axis_values.size:
        raise ValueError(f"k={k} 超过所选方向的像素数 {axis_values.size}")
    index_groups = np.array_split(np.arange(axis_values.size), k)
    coordinates = np.empty(k, dtype=float)
    arithmetic = np.empty(k, dtype=float)
    gaussian_mean = np.empty(k, dtype=float)
    gaussian_std = np.empty(k, dtype=float)
    for index, indices in enumerate(index_groups):
        subset = region.values[:, indices] if split_axis == 1 else region.values[indices, :]
        finite = subset[np.isfinite(subset)]
        coordinates[index] = float(np.mean(axis_values[indices]))
        arithmetic[index] = float(np.mean(finite)) if finite.size else np.nan
        gaussian_mean[index], gaussian_std[index] = _gaussian_histogram_fit(finite, nbin)

    prefix = f"RegionStatistic_{info.source}_{info.component}_{selection_label}_{direction}-k{k}"
    folder = _output_folder(output_root, sample_name)
    avg_txt = folder / f"{prefix}_average.txt"
    gauss_txt = folder / f"{prefix}_gaussian.txt"
    np.savetxt(avg_txt, np.column_stack((coordinates, arithmetic)), fmt="%.10g", delimiter="\t", header="coordinate_nm\tstrain_average")
    np.savetxt(gauss_txt, np.column_stack((coordinates, gaussian_mean, gaussian_std)), fmt="%.10g", delimiter="\t", header="coordinate_nm\tgaussian_mean_strain\tgaussian_std_strain")
    avg_png = folder / f"{prefix}_average.png"
    gauss_png = folder / f"{prefix}_gaussian.png"
    error_png = folder / f"{prefix}_gaussian_errorbar.png"
    _plot_profile(avg_png, coordinates, arithmetic, direction, f"{prefix}: arithmetic mean")
    _plot_profile(gauss_png, coordinates, gaussian_mean, direction, f"{prefix}: Gaussian mean")
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.errorbar(coordinates, gaussian_mean, yerr=gaussian_std, fmt="o-", markersize=2.5, linewidth=1, capsize=2)
    ax.set(xlabel=f"{direction} (nm)", ylabel="Strain", title=f"{prefix}: Gaussian mean ± std")
    ax.grid(alpha=0.25)
    fig.savefig(error_png, dpi=300)
    plt.close(fig)
    return [avg_txt, gauss_txt, avg_png, gauss_png, error_png]
