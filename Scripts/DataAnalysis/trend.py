"""Fit descriptive left/right exponential and broad spline trends to any x/y table.

fit_trends(frame, x_column, y_column, split_x, knot_spacing) needs numeric
x and y columns. x and knot_spacing share the CSV coordinate unit; y is kept
in its original unit. The models describe observed trends, not stress physics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import least_squares


def signed_exp(distance: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """c + A*exp(-d/tau), allowing A to be positive or negative."""
    c, amplitude, tau = parameters
    return c + amplitude * np.exp(-distance / tau)


def _fit_side(x: np.ndarray, y: np.ndarray, origin: float, right: bool) -> dict:
    distance = origin - x if right else x - origin
    order = np.argsort(distance)
    d, values = distance[order], y[order]
    length = float(np.ptp(d))
    if len(d) < 5 or length <= 0:
        raise ValueError("each side needs at least five distinct x positions")
    span = max(float(np.ptp(values)), float(np.max(np.abs(values))) * 1e-3, 1e-12)
    nedge = max(2, len(values) // 10)
    edge, center = float(np.median(values[:nedge])), float(np.median(values[-nedge:]))
    min_tau = max(float(np.min(np.diff(np.unique(d)))) / 2, length * 1e-5)
    max_tau = max(2 * length, 1.1 * min_tau)
    lower = [float(values.min() - span), -3 * span, min_tau]
    upper = [float(values.max() + span), 3 * span, max_tau]
    differences = np.diff(values)
    noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
    f_scale = max(float(noise), 0.02 * span)
    best = None
    for fraction in (0.08, 0.2, 0.5, 1.0, 1.8):
        initial = np.array([center, edge - center, max(min_tau * 1.01, fraction * length)])
        initial = np.clip(initial, np.asarray(lower) + 1e-12, np.asarray(upper) - 1e-12)
        solution = least_squares(lambda p: signed_exp(d, p) - values, initial,
                                 bounds=(lower, upper), loss="soft_l1",
                                 f_scale=f_scale, max_nfev=8000)
        objective = float(np.sum(2 * f_scale**2 * (np.sqrt(1 + (solution.fun / f_scale)**2) - 1)))
        if best is None or objective < best[0]:
            best = objective, solution.x
    parameters = best[1]
    residual = values - signed_exp(d, parameters)
    sse = float(np.sum(residual**2))
    total = float(np.sum((values - np.mean(values))**2))
    return {
        "c": float(parameters[0]), "a": float(parameters[1]),
        "tau": float(parameters[2]), "r2": float(1 - sse / total) if total > 0 else np.nan,
        "rmse": float(np.sqrt(sse / len(values))), "edge_median": edge,
        "center_median": center, "n": len(values), "f_scale": f_scale,
        "tau_at_bound": bool(parameters[2] <= 1.02 * min_tau or parameters[2] >= 0.98 * max_tau),
    }


def fit_trends(frame: pd.DataFrame, *, x_column: str = "Position_nm",
               y_column: str = "GaussianMu", split_x: float | None = None,
               knot_spacing: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Return original rows plus fit columns, and fit statistics.

    Duplicate x coordinates are reduced to their median y for fitting only;
    predictions are evaluated at each original coordinate. No extrapolation.
    """
    for name in (x_column, y_column):
        if name not in frame:
            raise ValueError(f"missing column: {name}")
    result = frame.copy()
    x_all = pd.to_numeric(result[x_column], errors="coerce").to_numpy(float)
    y_all = pd.to_numeric(result[y_column], errors="coerce").to_numpy(float)
    finite = np.isfinite(x_all) & np.isfinite(y_all)
    if np.count_nonzero(finite) < 12:
        raise ValueError("fitting requires at least 12 finite x/y rows")
    grouped = pd.DataFrame({"x": x_all[finite], "y": y_all[finite]}).groupby("x", as_index=False).median()
    x, y = grouped.x.to_numpy(float), grouped.y.to_numpy(float)
    if len(x) < 12:
        raise ValueError("fitting requires at least 12 distinct x coordinates")
    middle = float((x[0] + x[-1]) / 2 if split_x is None else split_x)
    if not x[0] < middle < x[-1]:
        raise ValueError("split_x must be inside the retained x range")
    left_mask, right_mask = x <= middle, x > middle
    left = _fit_side(x[left_mask], y[left_mask], float(x[0]), False)
    right = _fit_side(x[right_mask], y[right_mask], float(x[-1]), True)

    # The spline is descriptive and intentionally broad; IRLS downweights
    # isolated y spikes that survived cleaning without classifying them.
    length = float(x[-1] - x[0])
    spacing = length / 8 if knot_spacing is None else float(knot_spacing)
    if spacing <= 0:
        raise ValueError("knot_spacing must be positive")
    spans = min(max(3, int(round(length / spacing))), max(3, len(x) // 5))
    # Quantile knots keep enough observations in each interval when x spacing
    # is irregular (common after edge or seam removal).
    knots = np.quantile(x, np.linspace(0, 1, spans + 1)[1:-1])
    weights = np.ones(len(x))
    for _ in range(5):
        spline = LSQUnivariateSpline(x, y, knots, w=weights, k=3)
        error = y - spline(x)
        scale = max(float(1.4826 * np.median(np.abs(error - np.median(error)))), 0.02 * max(float(np.ptp(y)), 1e-12))
        weights = 1 / np.sqrt(1 + (error / (2 * scale))**2)
    total = float(np.sum((y - np.mean(y))**2))
    smooth_r2 = float(1 - np.sum((y - spline(x))**2) / total) if total > 0 else np.nan

    pred_left = np.full(len(result), np.nan)
    pred_right = np.full(len(result), np.nan)
    pred_smooth = np.full(len(result), np.nan)
    lmask = np.isfinite(x_all) & (x_all >= x[0]) & (x_all <= middle)
    rmask = np.isfinite(x_all) & (x_all > middle) & (x_all <= x[-1])
    interior = lmask | rmask
    pred_left[lmask] = signed_exp(x_all[lmask] - x[0], np.array([left["c"], left["a"], left["tau"]]))
    pred_right[rmask] = signed_exp(x[-1] - x_all[rmask], np.array([right["c"], right["a"], right["tau"]]))
    pred_smooth[interior] = spline(x_all[interior])
    result["LeftExpFit"] = pred_left
    result["RightExpFit"] = pred_right
    result["SmoothTrend"] = pred_smooth
    return result, {"left": left, "right": right, "smooth_r2": smooth_r2,
                    "split_x": middle, "x_min": float(x[0]), "x_max": float(x[-1]),
                    "n_fit": len(x), "knot_spacing": spacing, "_spline": spline}


def predict_trends(x_values: np.ndarray, info: dict) -> dict[str, np.ndarray]:
    """Evaluate fitted curves on any x coordinates inside retained bounds."""
    x = np.asarray(x_values, dtype=float)
    left = np.full(x.shape, np.nan)
    right = np.full(x.shape, np.nan)
    smooth = np.full(x.shape, np.nan)
    lmask = np.isfinite(x) & (x >= info["x_min"]) & (x <= info["split_x"])
    rmask = np.isfinite(x) & (x > info["split_x"]) & (x <= info["x_max"])
    left_params = np.array([info["left"][key] for key in ("c", "a", "tau")])
    right_params = np.array([info["right"][key] for key in ("c", "a", "tau")])
    left[lmask] = signed_exp(x[lmask] - info["x_min"], left_params)
    right[rmask] = signed_exp(info["x_max"] - x[rmask], right_params)
    inside = lmask | rmask
    smooth[inside] = info["_spline"](x[inside])
    return {"LeftExpFit": left, "RightExpFit": right, "SmoothTrend": smooth}
