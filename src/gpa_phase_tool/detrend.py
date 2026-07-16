from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .coordinates import real_space_mesh
from .phase import phase_from_displacement, wrap_phase


@dataclass
class DetrendResult:
    phi1_relative: np.ndarray
    phi2_relative: np.ndarray
    phi1_bg: np.ndarray
    phi2_bg: np.ndarray
    ux_bg: np.ndarray
    uy_bg: np.ndarray
    coeff: np.ndarray
    rms: float
    mode: str


def _basis(x: np.ndarray, y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "constant_only":
        return np.vstack([np.ones_like(x)]).T
    if mode == "joint_affine_displacement":
        return np.vstack([np.ones_like(x), x, y]).T
    if mode == "joint_quadratic_displacement":
        return np.vstack([np.ones_like(x), x, y, x * x, x * y, y * y]).T
    raise ValueError(f"unsupported detrend mode: {mode}")


def _sample_valid_indices(mask: np.ndarray, max_points: int = 300_000) -> np.ndarray:
    flat = np.flatnonzero(mask.ravel())
    if flat.size <= max_points:
        return flat
    step = int(np.ceil(flat.size / max_points))
    return flat[::step]


def joint_displacement_detrend(
    phi1: np.ndarray,
    phi2: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    dx_nm: float,
    dy_nm: float,
    valid: np.ndarray,
    roi: np.ndarray | None = None,
    mode: str = "joint_affine_displacement",
    robust_loss: str = "huber",
) -> DetrendResult:
    if mode == "none":
        zeros = np.zeros_like(phi1, dtype=float)
        return DetrendResult(phi1.copy(), phi2.copy(), zeros, zeros, zeros, zeros, np.zeros(0), 0.0, mode)
    valid_fit = np.asarray(valid, dtype=bool) & np.isfinite(phi1) & np.isfinite(phi2)
    if roi is not None:
        valid_fit &= np.asarray(roi, dtype=bool)
    if int(valid_fit.sum()) < 8:
        raise ValueError("not enough valid ROI pixels for joint displacement detrend")
    xg, yg = real_space_mesh(phi1.shape[1], phi1.shape[0], dx_nm, dy_nm)
    sample_idx = _sample_valid_indices(valid_fit)
    x_flat = xg.ravel()
    y_flat = yg.ravel()
    phi1_flat = phi1.ravel()
    phi2_flat = phi2.ravel()
    b = _basis(x_flat[sample_idx], y_flat[sample_idx], mode)
    n_terms = b.shape[1]

    def residual(coeff: np.ndarray) -> np.ndarray:
        ux = b @ coeff[:n_terms]
        uy = b @ coeff[n_terms:]
        pred1 = -2.0 * np.pi * (g1[0] * ux + g1[1] * uy)
        pred2 = -2.0 * np.pi * (g2[0] * ux + g2[1] * uy)
        return np.concatenate([pred1 - phi1_flat[sample_idx], pred2 - phi2_flat[sample_idx]])

    initial = np.zeros(n_terms * 2, dtype=float)
    loss = "linear" if robust_loss == "none" else "huber"
    result = least_squares(residual, initial, loss=loss, f_scale=max(np.nanstd(phi1_flat[sample_idx]), 1e-9))
    ux_flat = np.empty(x_flat.shape, dtype=float)
    uy_flat = np.empty(y_flat.shape, dtype=float)
    chunk = 500_000
    for start in range(0, x_flat.size, chunk):
        end = min(start + chunk, x_flat.size)
        full_basis = _basis(x_flat[start:end], y_flat[start:end], mode)
        ux_flat[start:end] = full_basis @ result.x[:n_terms]
        uy_flat[start:end] = full_basis @ result.x[n_terms:]
    ux_bg = ux_flat.reshape(phi1.shape)
    uy_bg = uy_flat.reshape(phi1.shape)
    phi1_bg = phase_from_displacement(g1, ux_bg, uy_bg)
    phi2_bg = phase_from_displacement(g2, ux_bg, uy_bg)
    rel1 = phi1 - phi1_bg
    rel2 = phi2 - phi2_bg
    rms = float(np.sqrt(np.mean(residual(result.x) ** 2)))
    return DetrendResult(rel1, rel2, phi1_bg, phi2_bg, ux_bg, uy_bg, result.x, rms, mode)
