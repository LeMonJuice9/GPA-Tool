from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PeakFitResult:
    center: np.ndarray
    success: bool
    snr: float
    width_x: float
    width_y: float
    ellipticity: float
    residual: float
    warning: str | None = None


def _nearest_index(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(axis - value)))


def refine_peak_centroid(
    power: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
    expected_g: np.ndarray,
    search_radius_inv_nm: float,
) -> PeakFitResult:
    expected_g = np.asarray(expected_g, dtype=float)
    xmask = np.abs(qx - expected_g[0]) <= search_radius_inv_nm
    ymask = np.abs(qy - expected_g[1]) <= search_radius_inv_nm
    if not np.any(xmask) or not np.any(ymask):
        return PeakFitResult(expected_g, False, 0.0, np.nan, np.nan, np.nan, np.nan, "search window is outside FFT grid")
    ys = np.flatnonzero(ymask)
    xs = np.flatnonzero(xmask)
    patch = np.asarray(power[np.ix_(ys, xs)], dtype=float)
    if patch.size < 9:
        return PeakFitResult(expected_g, False, 0.0, np.nan, np.nan, np.nan, np.nan, "search window is too small")
    local_max = np.unravel_index(int(np.nanargmax(patch)), patch.shape)
    cy0 = ys[local_max[0]]
    cx0 = xs[local_max[1]]

    half = 2
    y0, y1 = max(0, cy0 - half), min(power.shape[0], cy0 + half + 1)
    x0, x1 = max(0, cx0 - half), min(power.shape[1], cx0 + half + 1)
    fit = np.asarray(power[y0:y1, x0:x1], dtype=float)
    fit = fit - np.nanmin(fit)
    if not np.isfinite(fit).all() or float(fit.sum()) <= 0:
        return PeakFitResult(expected_g, False, 0.0, np.nan, np.nan, np.nan, np.nan, "peak patch has no positive contrast")
    xgrid, ygrid = np.meshgrid(qx[x0:x1], qy[y0:y1])
    weight = fit / fit.sum()
    center_x = float(np.sum(weight * xgrid))
    center_y = float(np.sum(weight * ygrid))
    var_x = float(np.sum(weight * (xgrid - center_x) ** 2))
    var_y = float(np.sum(weight * (ygrid - center_y) ** 2))
    width_x = float(np.sqrt(max(var_x, 0.0)))
    width_y = float(np.sqrt(max(var_y, 0.0)))
    ellipticity = float(max(width_x, width_y) / max(min(width_x, width_y), np.finfo(float).eps))
    background = np.median(patch)
    noise = np.std(patch[patch <= np.percentile(patch, 80)]) + np.finfo(float).eps
    snr = float((np.max(patch) - background) / noise)
    model_value = np.average(fit)
    residual = float(np.sqrt(np.mean((fit - model_value) ** 2)))
    return PeakFitResult(np.array([center_x, center_y]), True, snr, width_x, width_y, ellipticity, residual)


def refine_two_peaks(power: np.ndarray, qx: np.ndarray, qy: np.ndarray, g1: np.ndarray, g2: np.ndarray, radius: float) -> tuple[PeakFitResult, PeakFitResult]:
    return refine_peak_centroid(power, qx, qy, g1, radius), refine_peak_centroid(power, qx, qy, g2, radius)
