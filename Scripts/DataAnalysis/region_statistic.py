"""Split an interface band into k nonoverlapping groups and summarize strain.

Pass reader/output_root/sample_name, source/component, x bounds and band
thickness or y1 in nm, direction, k, nbin; return two TXT and three PNG paths.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .reader import H5StrainReader
from .common import Direction, _output_folder, _plot_profile, plt
from .distribution import _gaussian_histogram_fit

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
