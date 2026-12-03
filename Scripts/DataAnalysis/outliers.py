"""Audit WindowScan-like tables without changing the source.

flag_gaussian_outliers(frame, ...) requires x, central value, Gaussian sigma
and pixel Std columns; column names, valid x range, seam coordinates and
local-spike rule are configurable. All length coordinates use the input x unit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def flag_gaussian_outliers(
    frame: pd.DataFrame, *, x_range_nm: tuple[float, float] | None = None,
    local_window: int = 11, sigma_factor: float = 2.0, std_factor: float = 5.0,
    x_column: str = "Position_nm", y_column: str = "GaussianMu",
    sigma_column: str = "GaussianSigma", std_column: str = "Std",
    seam_positions_nm: list[float] | None = None, seam_half_width_nm: float = 0.0,
    mu_spike_factor: float | None = None, mu_spike_floor: float = 0.002,
) -> pd.DataFrame:
    """Return every input row with Keep and auditable OutlierReason.

    Q3+3*IQR is calculated inside x_range_nm on finite rows. The local sigma
    rule requires both sample and rolling-median exceedance. A seam flag
    requires explicit seam coordinates; it is never inferred from a CSV.
    """
    if local_window < 3 or sigma_factor <= 0 or std_factor <= 0:
        raise ValueError("local_window >= 3 and positive factors are required")
    if seam_half_width_nm < 0 or mu_spike_floor < 0:
        raise ValueError("seam_half_width_nm and mu_spike_floor must be nonnegative")
    required = {x_column, y_column, sigma_column, std_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"WindowScan missing columns: {sorted(missing)}")
    result = frame.copy()
    x = pd.to_numeric(result[x_column], errors="coerce").to_numpy(float)
    mu = pd.to_numeric(result[y_column], errors="coerce").to_numpy(float)
    sigma = pd.to_numeric(result[sigma_column], errors="coerce").to_numpy(float)
    std = pd.to_numeric(result[std_column], errors="coerce").to_numpy(float)
    if x_range_nm is not None and x_range_nm[0] > x_range_nm[1]:
        raise ValueError("x_range_nm lower bound exceeds upper bound")
    core = np.ones(len(result), dtype=bool) if x_range_nm is None else (x >= x_range_nm[0]) & (x <= x_range_nm[1])
    valid = core & np.isfinite(sigma) & np.isfinite(std) & np.isfinite(mu)
    if not np.any(valid):
        raise ValueError("no finite WindowScan windows in selected range")
    def upper(values: np.ndarray) -> float:
        q1, q3 = np.quantile(values[valid], [0.25, 0.75])
        return float(q3 + 3 * (q3 - q1))
    sigma_limit, std_limit = upper(sigma), upper(std)
    local = pd.Series(sigma).rolling(local_window, center=True, min_periods=4).median().to_numpy()
    median_sigma = float(np.median(sigma[valid]))
    sigma_flag = core & ((sigma > sigma_limit) | ((sigma > sigma_factor * median_sigma) & (sigma > sigma_factor * local)))
    std_flag = core & (std > std_limit) & (std > std_factor * sigma)
    seams = np.asarray(seam_positions_nm if seam_positions_nm is not None else [], dtype=float)
    if not np.all(np.isfinite(seams)):
        raise ValueError("seam positions must be finite")
    seam_flag = core & np.any(np.abs(x[:, None] - seams[None, :]) <= seam_half_width_nm, axis=1) if seams.size else np.zeros(len(x), dtype=bool)
    mu_flag = np.zeros(len(x), dtype=bool)
    if mu_spike_factor is not None:
        if mu_spike_factor <= 0:
            raise ValueError("mu_spike_factor must be positive")
        local_mu = pd.Series(mu).rolling(local_window, center=True, min_periods=4).median().to_numpy()
        delta = mu - local_mu
        finite_delta = delta[core & np.isfinite(delta)]
        if finite_delta.size:
            mad = 1.4826 * np.median(np.abs(finite_delta - np.median(finite_delta)))
            mu_flag = core & (np.abs(delta) > max(mu_spike_factor * mad, mu_spike_floor))
    invalid = ~np.isfinite(x) | ~np.isfinite(mu) | ~np.isfinite(sigma) | ~np.isfinite(std)
    reasons = []
    for index in range(len(result)):
        flags = []
        if not core[index]: flags.append("outside_range")
        if sigma_flag[index]: flags.append("sigma")
        if std_flag[index]: flags.append("std_vs_sigma")
        if seam_flag[index]: flags.append("image_seam")
        if mu_flag[index]: flags.append("mu_spike")
        if invalid[index]: flags.append("invalid")
        reasons.append("+".join(flags) if flags else "keep")
    result["OutlierReason"] = reasons
    result["Keep"] = np.array(reasons) == "keep"
    return result


def clean_window_scan_csv(path: str | Path, *, x_range_nm: tuple[float, float] | None = None,
                          **kwargs) -> tuple[Path, Path]:
    source = Path(path)
    flagged = flag_gaussian_outliers(pd.read_csv(source), x_range_nm=x_range_nm, **kwargs)
    audit = source.with_name(source.stem + "_outlier_audit.csv")
    clean = source.with_name(source.stem + "_cleaned.csv")
    flagged.to_csv(audit, index=False)
    flagged.loc[flagged["Keep"]].to_csv(clean, index=False)
    return audit, clean
