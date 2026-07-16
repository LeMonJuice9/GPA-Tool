from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phase import displacement_from_two_phases


@dataclass
class DisplacementStrainResult:
    ux_nm: np.ndarray
    uy_nm: np.ndarray
    epsilon_xx: np.ndarray
    epsilon_yy: np.ndarray
    epsilon_xy: np.ndarray
    rotation_xy: np.ndarray
    valid: np.ndarray
    source: str


def _physical_gradients(field: np.ndarray, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    d_drow = np.gradient(field, dy_nm, axis=0, edge_order=1)
    d_dx = np.gradient(field, dx_nm, axis=1, edge_order=1)
    d_dy = -d_drow
    return d_dx.astype(np.float32, copy=False), d_dy.astype(np.float32, copy=False)


def compute_displacement_strain(
    phi1: np.ndarray,
    phi2: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    dx_nm: float,
    dy_nm: float,
    valid: np.ndarray | None = None,
    source: str = "unknown",
) -> DisplacementStrainResult:
    phi1 = np.asarray(phi1, dtype=np.float32)
    phi2 = np.asarray(phi2, dtype=np.float32)
    if valid is None:
        valid_mask = np.isfinite(phi1) & np.isfinite(phi2)
    else:
        valid_mask = np.asarray(valid, dtype=bool) & np.isfinite(phi1) & np.isfinite(phi2)

    phi1_work = np.where(valid_mask, phi1, np.nan)
    phi2_work = np.where(valid_mask, phi2, np.nan)
    ux, uy = displacement_from_two_phases(phi1_work, phi2_work, np.asarray(g1, dtype=float), np.asarray(g2, dtype=float))
    ux = ux.astype(np.float32, copy=False)
    uy = uy.astype(np.float32, copy=False)

    epsilon_xx, epsilon_yy, epsilon_xy, rotation_xy = compute_strain_from_displacement(ux, uy, dx_nm, dy_nm)

    for arr in (ux, uy, epsilon_xx, epsilon_yy, epsilon_xy, rotation_xy):
        arr[~valid_mask] = np.nan

    return DisplacementStrainResult(
        ux_nm=ux,
        uy_nm=uy,
        epsilon_xx=epsilon_xx,
        epsilon_yy=epsilon_yy,
        epsilon_xy=epsilon_xy,
        rotation_xy=rotation_xy,
        valid=valid_mask,
        source=source,
    )


def compute_strain_from_displacement(
    ux_nm: np.ndarray,
    uy_nm: np.ndarray,
    dx_nm: float,
    dy_nm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate an already assembled physical displacement field."""
    ux = np.asarray(ux_nm, dtype=np.float32)
    uy = np.asarray(uy_nm, dtype=np.float32)
    if ux.shape != uy.shape or ux.ndim != 2:
        raise ValueError("ux_nm and uy_nm must be same-shape 2D arrays")
    dux_dx, dux_dy = _physical_gradients(ux, dx_nm, dy_nm)
    duy_dx, duy_dy = _physical_gradients(uy, dx_nm, dy_nm)
    epsilon_xx = dux_dx
    epsilon_yy = duy_dy
    epsilon_xy = (0.5 * (dux_dy + duy_dx)).astype(np.float32, copy=False)
    rotation_xy = (0.5 * (duy_dx - dux_dy)).astype(np.float32, copy=False)
    return epsilon_xx, epsilon_yy, epsilon_xy, rotation_xy
