"""Compute per-region strain-distribution summaries and Gaussian fit metrics.

Inputs are finite-capable strain arrays and a histogram bin width (strain units);
outputs include Gaussian mu/sigma/R2 and moment-based diagnostics.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde, kurtosis, skew, trim_mean

def _normal(x: np.ndarray, amplitude: float, mean: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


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


def _histogram_edges(values: np.ndarray, bin_width: float) -> np.ndarray:
    start = np.floor(float(np.min(values)) / bin_width) * bin_width
    end = np.ceil(float(np.max(values)) / bin_width) * bin_width
    if end <= start:
        end = start + bin_width
    return np.arange(start, end + 0.5 * bin_width, bin_width)


def _mode_from_kde(values: np.ndarray, bin_width: float) -> float:
    """优先以加权 KDE 峰值估计众数；失败时使用统一 bin width 直方图。"""
    edges = _histogram_edges(values, bin_width)
    counts, _ = np.histogram(values, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    occupied = counts > 0
    if np.count_nonzero(occupied) >= 2:
        try:
            kde_centers = centers[occupied]
            kde_weights = counts[occupied]
            if kde_centers.size > 128:
                keep = np.linspace(0, kde_centers.size - 1, 128, dtype=int)
                kde_centers = kde_centers[keep]
                kde_weights = kde_weights[keep]
            kde = gaussian_kde(kde_centers, weights=kde_weights)
            grid = np.linspace(float(kde_centers[0]), float(kde_centers[-1]), 128)
            return float(grid[np.argmax(kde(grid))])
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
    return float(centers[np.argmax(counts)])


def _gaussian_fit_metrics(values: np.ndarray, bin_width: float) -> tuple[float, float, float]:
    """返回 GaussianMu、GaussianSigma、GaussianR2；拟合失败时保留矩估计。"""
    if values.size < 3:
        return np.nan, np.nan, np.nan
    initial_mean = float(np.mean(values))
    initial_std = float(np.std(values, ddof=0))
    if initial_std <= np.finfo(float).eps:
        return initial_mean, 0.0, np.nan
    edges = _histogram_edges(values, bin_width)
    counts, _ = np.histogram(values, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    occupied = counts > 0
    if np.count_nonzero(occupied) < 3:
        return initial_mean, initial_std, np.nan
    try:
        params, _ = curve_fit(
            _normal,
            centers[occupied],
            counts[occupied].astype(float),
            p0=(float(np.max(counts)), initial_mean, initial_std),
            bounds=([0.0, float(np.min(values)), np.finfo(float).eps], [np.inf, float(np.max(values)), np.inf]),
            maxfev=2_000,
        )
        fitted = _normal(centers, *params)
        total = float(np.sum((counts - np.mean(counts)) ** 2))
        r2 = np.nan if total <= np.finfo(float).eps else float(1.0 - np.sum((counts - fitted) ** 2) / total)
        return float(params[1]), abs(float(params[2])), r2
    except (RuntimeError, ValueError, FloatingPointError):
        return initial_mean, initial_std, np.nan


def _gaussian_quality(mu: float, median: float, sigma: float, r2: float, skewness: float, excess_kurtosis: float) -> str:
    if not all(np.isfinite(value) for value in (mu, median, sigma, r2, skewness, excess_kurtosis)):
        return "C"
    if r2 >= 0.95 and abs(skewness) < 0.3 and abs(excess_kurtosis) < 0.5:
        return "A"
    if r2 >= 0.90 and abs(skewness) < 0.5 and abs(excess_kurtosis) < 1.0 and abs(mu - median) <= 0.25 * sigma:
        return "B"
    return "C"


def _distribution_statistics(values: np.ndarray, bin_width: float) -> dict[str, float | str]:
    finite = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if finite.size == 0:
        return {"Mean": np.nan, "Median": np.nan, "TrimmedMean": np.nan, "Mode": np.nan, "Std": np.nan, "GaussianMu": np.nan, "GaussianSigma": np.nan, "GaussianFWHM": np.nan, "GaussianR2": np.nan, "Skewness": np.nan, "ExcessKurtosis": np.nan, "GaussianQuality": "C"}
    median = float(np.median(finite))
    gaussian_mu, gaussian_sigma, gaussian_r2 = _gaussian_fit_metrics(finite, bin_width)
    skewness = float(skew(finite, bias=False)) if finite.size >= 3 else np.nan
    excess_kurtosis = float(kurtosis(finite, fisher=True, bias=False)) if finite.size >= 4 else np.nan
    return {
        "Mean": float(np.mean(finite)), "Median": median, "TrimmedMean": float(trim_mean(finite, 0.05)), "Mode": _mode_from_kde(finite, bin_width), "Std": float(np.std(finite, ddof=0)),
        "GaussianMu": gaussian_mu, "GaussianSigma": gaussian_sigma,
        "GaussianFWHM": float(2.0 * np.sqrt(2.0 * np.log(2.0)) * gaussian_sigma) if np.isfinite(gaussian_sigma) else np.nan,
        "GaussianR2": gaussian_r2, "Skewness": skewness, "ExcessKurtosis": excess_kurtosis,
        "GaussianQuality": _gaussian_quality(gaussian_mu, median, gaussian_sigma, gaussian_r2, skewness, excess_kurtosis),
    }
