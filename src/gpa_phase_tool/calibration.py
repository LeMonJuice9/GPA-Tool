from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .coordinates import real_space_mesh
from .exceptions import ExtrapolationError
from .phase import displacement_from_two_phases, phase_from_displacement, unwrap_valid_phase, wrap_phase


@dataclass
class SystemModel:
    order: int
    coeff_ux: np.ndarray
    coeff_uy: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    rms_ux: float
    rms_uy: float


def polynomial_terms(x: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    terms = []
    for total in range(order + 1):
        for px in range(total + 1):
            py = total - px
            terms.append((x**px) * (y**py))
    return np.vstack([t.ravel() for t in terms]).T


def _sample_fit_points(x: np.ndarray, y: np.ndarray, values: np.ndarray, max_points: int = 300_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    values = np.asarray(values).ravel()
    if values.size <= max_points:
        return x, y, values
    step = int(np.ceil(values.size / max_points))
    return x[::step], y[::step], values[::step]


def _robust_polyfit(x: np.ndarray, y: np.ndarray, values: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    x, y, values = _sample_fit_points(x, y, values)
    design = polynomial_terms(x, y, order)
    initial, *_ = np.linalg.lstsq(design, values.ravel(), rcond=None)

    def residual(coeff: np.ndarray) -> np.ndarray:
        return design @ coeff - values.ravel()

    result = least_squares(residual, initial, loss="huber", f_scale=max(np.nanstd(values), 1e-9))
    rms = float(np.sqrt(np.mean(residual(result.x) ** 2)))
    return result.x, rms


def build_system_model(
    phi1_reference: np.ndarray,
    phi2_reference: np.ndarray,
    valid_reference: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    dx_nm: float,
    dy_nm: float,
    order: int = 3,
    already_unwrapped: bool = True,
) -> SystemModel:
    valid = np.asarray(valid_reference, dtype=bool) & np.isfinite(phi1_reference) & np.isfinite(phi2_reference)
    if not already_unwrapped:
        phi1_reference = unwrap_valid_phase(phi1_reference, valid)[0]
        phi2_reference = unwrap_valid_phase(phi2_reference, valid)[0]
    phi1 = np.asarray(phi1_reference, dtype=float).copy()
    phi2 = np.asarray(phi2_reference, dtype=float).copy()
    phi1[valid] -= np.nanmedian(phi1[valid])
    phi2[valid] -= np.nanmedian(phi2[valid])
    ux, uy = displacement_from_two_phases(phi1, phi2, g1, g2)
    xg, yg = real_space_mesh(phi1.shape[1], phi1.shape[0], dx_nm, dy_nm)
    coeff_ux, rms_ux = _robust_polyfit(xg[valid], yg[valid], ux[valid], order)
    coeff_uy, rms_uy = _robust_polyfit(xg[valid], yg[valid], uy[valid], order)
    return SystemModel(
        order=order,
        coeff_ux=coeff_ux,
        coeff_uy=coeff_uy,
        x_range=(float(np.nanmin(xg[valid])), float(np.nanmax(xg[valid]))),
        y_range=(float(np.nanmin(yg[valid])), float(np.nanmax(yg[valid]))),
        rms_ux=rms_ux,
        rms_uy=rms_uy,
    )


def evaluate_system_displacement(
    model: SystemModel,
    shape: tuple[int, int],
    dx_nm: float,
    dy_nm: float,
    extrapolation: str = "forbid",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xg, yg = real_space_mesh(shape[1], shape[0], dx_nm, dy_nm)
    warnings: list[str] = []
    outside = (xg < model.x_range[0]) | (xg > model.x_range[1]) | (yg < model.y_range[0]) | (yg > model.y_range[1])
    if np.any(outside):
        msg = "target grid extends outside reference valid physical domain"
        if extrapolation == "forbid":
            raise ExtrapolationError(msg)
        warnings.append(msg)
    x_flat = xg.ravel()
    y_flat = yg.ravel()
    ux_flat = np.empty_like(x_flat, dtype=float)
    uy_flat = np.empty_like(y_flat, dtype=float)
    chunk = 500_000
    for start in range(0, x_flat.size, chunk):
        end = min(start + chunk, x_flat.size)
        design = polynomial_terms(x_flat[start:end], y_flat[start:end], model.order)
        ux_flat[start:end] = design @ model.coeff_ux
        uy_flat[start:end] = design @ model.coeff_uy
    ux = ux_flat.reshape(shape)
    uy = uy_flat.reshape(shape)
    return ux, uy, warnings


def apply_system_correction(
    phi1_raw: np.ndarray,
    phi2_raw: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    model: SystemModel,
    dx_nm: float,
    dy_nm: float,
    extrapolation: str = "forbid",
) -> dict[str, np.ndarray | list[str]]:
    ux, uy, warnings = evaluate_system_displacement(model, phi1_raw.shape, dx_nm, dy_nm, extrapolation=extrapolation)
    phi1_sys = phase_from_displacement(g1, ux, uy)
    phi2_sys = phase_from_displacement(g2, ux, uy)
    phi1_corr = phi1_raw - phi1_sys
    phi2_corr = phi2_raw - phi2_sys
    return {
        "u_sys_x": ux,
        "u_sys_y": uy,
        "phi1_system": phi1_sys,
        "phi2_system": phi2_sys,
        "phi1_system_corrected": phi1_corr,
        "phi2_system_corrected": phi2_corr,
        "phi1_system_corrected_wrapped": wrap_phase(phi1_corr),
        "phi2_system_corrected_wrapped": wrap_phase(phi2_corr),
        "warnings": warnings,
    }
