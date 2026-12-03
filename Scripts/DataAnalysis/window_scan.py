"""Slide fixed-width nm windows through an interface band and summarize each.

Pass reader/output_root/sample_name, source/component, x bounds, band thickness
or y1 in nm, scan direction, window_width_nm, step_nm, nbin and sigma criterion.
Return initial/residual/criteria CSV and four diagnostic PNG paths.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .reader import H5StrainReader
from .common import Direction, _output_folder, _write_csv, plt
from .distribution import _distribution_statistics

def _plot_window_scan_results(folder: Path, prefix: str, initial: list[dict[str, float | str]], residual: list[dict[str, float | str]], axis_name: str) -> list[Path]:
    position = np.asarray([float(row["Position_nm"]) for row in initial])
    strain_limits = (-0.015, 0.015)
    written: list[Path] = []

    profile_path = folder / f"{prefix}_representative_profile.png"
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for name, color, alpha, width in (("TrimmedMean", "tab:blue", 1.0, 1.8), ("GaussianMu", "tab:orange", 0.65, 1.0), ("Median", "tab:green", 0.65, 1.0), ("Mode", "tab:purple", 0.65, 1.0)):
        ax.plot(position, [float(row[name]) for row in initial], "o-", color=color, alpha=alpha, linewidth=width, markersize=2.8, label=name)
    ax.set(xlabel=f"{axis_name} (nm)", ylabel="Strain", title=f"{prefix}: representative profile", ylim=strain_limits)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(profile_path, dpi=300)
    plt.close(fig)
    written.append(profile_path)

    dispersion_path = folder / f"{prefix}_dispersion_and_residual_noise.png"
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for name, rows, color in (("Std", initial, "tab:blue"), ("GaussianSigma", initial, "tab:orange"), ("ResidualStd", residual, "tab:green")):
        ax.plot(position, [float(row[name]) for row in rows], "o-", color=color, linewidth=1.2, markersize=2.8, label=name)
    ax.set(xlabel=f"{axis_name} (nm)", ylabel="Strain", title=f"{prefix}: dispersion and residual noise", ylim=strain_limits)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(dispersion_path, dpi=300)
    plt.close(fig)
    written.append(dispersion_path)

    shape_path = folder / f"{prefix}_distribution_shape_and_quality.png"
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    quality = np.asarray([str(row["GaussianQuality"]) for row in initial])
    for axis, name in zip(axes, ("GaussianR2", "Skewness", "ExcessKurtosis")):
        values = np.asarray([float(row[name]) for row in initial])
        axis.plot(position, values, color="0.7", linewidth=0.9, zorder=1)
        for grade, color, filled in (("A", "tab:blue", True), ("B", "tab:green", True), ("C", "0.25", False)):
            mask = quality == grade
            axis.scatter(position[mask], values[mask], s=18, facecolors=color if filled else "none", edgecolors=color, label=grade, zorder=2)
        axis.set_ylabel(name)
        axis.grid(alpha=0.25)
    axes[0].legend(title="GaussianQuality", ncol=3)
    axes[-1].set_xlabel(f"{axis_name} (nm)")
    fig.savefig(shape_path, dpi=300)
    plt.close(fig)
    written.append(shape_path)

    trend_path = folder / f"{prefix}_spatial_trend.png"
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
    for axis, name, color in zip(axes, ("TrendX", "TrendY"), ("tab:red", "tab:cyan")):
        axis.plot(position, [float(row[name]) for row in residual], "o-", color=color, linewidth=1.2, markersize=2.8)
        axis.set_ylabel(f"{name} (1/nm)")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel(f"{axis_name} (nm)")
    fig.savefig(trend_path, dpi=300)
    plt.close(fig)
    written.append(trend_path)
    return written


def window_scan(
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
    window_width_nm: float = 5.0,
    step_nm: float = 2.0,
    nbin: int = 800,
    criteria_gaussian_sigma_max: float = 0.01,
) -> list[Path]:
    """在选区内用固定物理宽度窗口滑动并计算应变及 Gaussian 统计。"""
    if window_width_nm <= 0 or step_nm <= 0 or nbin < 2:
        raise ValueError("window_width_nm、step_nm 必须为正数，nbin 必须 >= 2")
    info = reader.field_info(source, component)
    if info.interface_y_nm is None:
        raise ValueError("HDF5 中缺少 interface_y_nm，无法执行 WindowScan")
    if y1_nm is not None and thickness_nm is not None:
        raise ValueError("WindowScan 的 y1_nm 和 thickness_nm 只能指定一个")
    if thickness_nm is not None:
        if not np.isfinite(thickness_nm) or thickness_nm <= 0:
            raise ValueError("WindowScan 的 thickness_nm 必须为正数")
        y1_nm = info.interface_y_nm - thickness_nm
        selection_label = f"t-{thickness_nm:g}nm"
    elif y1_nm is not None:
        selection_label = f"y1-{y1_nm:g}nm"
    else:
        raise ValueError("WindowScan 必须指定 y1_nm 或 thickness_nm")

    _, region = reader.read_region(
        source=source,
        component=component,
        x1_nm=x1_nm,
        x2_nm=x2_nm,
        y1_nm=y1_nm,
        y2_nm=info.interface_y_nm,
    )
    if direction == "x":
        axis_values, split_axis = region.x_nm, 1
    elif direction == "y":
        axis_values, split_axis = region.y_nm, 0
    else:
        raise ValueError("direction 只能是 x 或 y")

    axis_min = float(np.min(axis_values))
    axis_max = float(np.max(axis_values))
    span = axis_max - axis_min
    if window_width_nm > span:
        raise ValueError(
            f"窗口宽度 {window_width_nm:g} nm 超过所选 {direction} 方向范围 {span:g} nm"
        )
    last_start = axis_max - window_width_nm
    starts = list(np.arange(axis_min, last_start + step_nm * 1e-9, step_nm, dtype=float))
    if not starts or last_start - starts[-1] > step_nm * 1e-9:
        starts.append(last_start)

    region_finite = region.values[np.isfinite(region.values)]
    if region_finite.size == 0:
        raise ValueError("WindowScan 选区没有有效应变数据")
    global_span = float(np.max(region_finite) - np.min(region_finite))
    bin_width = global_span / nbin if global_span > np.finfo(float).eps else max(abs(float(np.mean(region_finite))) * 1e-6, 1e-12)
    initial_rows: list[dict[str, float | str]] = []
    residual_rows: list[dict[str, float | str]] = []
    for index, start in enumerate(starts):
        end = start + window_width_nm
        indices = np.flatnonzero((axis_values >= start) & (axis_values <= end))
        subset = region.values[:, indices] if split_axis == 1 else region.values[indices, :]
        valid = np.isfinite(subset)
        finite = subset[valid]
        position = start + 0.5 * window_width_nm
        initial = {"Position_nm": position, "N_valid": int(finite.size), "ValidRatio": float(finite.size / subset.size)}
        initial.update(_distribution_statistics(finite, bin_width))
        initial_rows.append(initial)

        x_values = region.x_nm[indices] if split_axis == 1 else region.x_nm
        y_values = region.y_nm if split_axis == 1 else region.y_nm[indices]
        xx, yy = np.meshgrid(x_values, y_values)
        if finite.size >= 3:
            design = np.column_stack((np.ones(finite.size), xx[valid], yy[valid]))
            coefficients, *_ = np.linalg.lstsq(design, finite, rcond=None)
            residual_values = finite - design @ coefficients
            residual = {"Position_nm": position, "TrendIntercept": float(coefficients[0]), "TrendX": float(coefficients[1]), "TrendY": float(coefficients[2])}
            residual_stats = _distribution_statistics(residual_values, bin_width)
        else:
            residual = {"Position_nm": position, "TrendIntercept": np.nan, "TrendX": np.nan, "TrendY": np.nan}
            residual_stats = _distribution_statistics(np.asarray([], dtype=float), bin_width)
        residual.update({f"Residual{name}": value for name, value in residual_stats.items()})
        residual_rows.append(residual)

    prefix = (
        f"WindowScan_{info.source}_{info.component}_{selection_label}_{direction}"
        f"-width{window_width_nm:g}nm-step{step_nm:g}nm"
    )
    folder = _output_folder(output_root, sample_name)
    initial_csv = folder / f"{prefix}_initial_result.csv"
    residual_csv = folder / f"{prefix}_residual_result.csv"
    criteria_csv = folder / f"{prefix}_criteria.csv"
    initial_columns = ["Position_nm", "N_valid", "ValidRatio", "Mean", "Median", "TrimmedMean", "Mode", "GaussianMu", "Std", "GaussianSigma", "GaussianFWHM", "Skewness", "ExcessKurtosis", "GaussianR2", "GaussianQuality"]
    residual_columns = ["Position_nm", "TrendIntercept", "TrendX", "TrendY", "ResidualMean", "ResidualMedian", "ResidualMode", "ResidualStd", "ResidualGaussianMu", "ResidualGaussianSigma", "ResidualGaussianFWHM", "ResidualGaussianR2", "ResidualSkewness", "ResidualExcessKurtosis", "ResidualGaussianQuality"]
    criteria_columns = ["Position_nm", "Mean", "Median", "TrimmedMean", "Mode", "GaussianMu", "Std", "GaussianSigma"]
    _write_csv(initial_csv, initial_columns, initial_rows)
    _write_csv(residual_csv, residual_columns, residual_rows)
    criteria_rows = [row for row in initial_rows if np.isfinite(float(row["GaussianSigma"])) and float(row["GaussianSigma"]) < criteria_gaussian_sigma_max]
    _write_csv(criteria_csv, criteria_columns, criteria_rows)
    plots = _plot_window_scan_results(folder, prefix, initial_rows, residual_rows, direction)
    return [initial_csv, residual_csv, criteria_csv, *plots]
