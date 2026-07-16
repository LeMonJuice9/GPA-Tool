from __future__ import annotations

import numpy as np

from .coordinates import real_space_mesh
from .io_dm import synthetic_image_data
from .phase import phase_from_displacement


def lattice_image(
    nx: int = 128,
    ny: int = 128,
    dx_nm: float = 0.05,
    dy_nm: float = 0.05,
    g1: tuple[float, float] = (5.0, 0.0),
    g2: tuple[float, float] = (0.0, 3.5),
    ux: np.ndarray | None = None,
    uy: np.ndarray | None = None,
    noise: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xg, yg = real_space_mesh(nx, ny, dx_nm, dy_nm)
    if ux is None:
        ux = np.zeros_like(xg)
    if uy is None:
        uy = np.zeros_like(yg)
    g1a = np.asarray(g1, dtype=float)
    g2a = np.asarray(g2, dtype=float)
    p1 = 2.0 * np.pi * (g1a[0] * xg + g1a[1] * yg) + phase_from_displacement(g1a, ux, uy)
    p2 = 2.0 * np.pi * (g2a[0] * xg + g2a[1] * yg) + phase_from_displacement(g2a, ux, uy)
    image = 1.0 + np.cos(p1) + 0.8 * np.cos(p2)
    if noise > 0:
        rng = np.random.default_rng(42)
        image = image + rng.normal(0, noise, image.shape)
    return image.astype(float), ux, uy


def affine_displacement(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    xg, yg = real_space_mesh(nx, ny, dx_nm, dy_nm)
    ux = 0.002 * xg - 0.001 * yg + 0.01
    uy = -0.0015 * xg + 0.001 * yg - 0.004
    return ux, uy


def gaussian_displacement(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    xg, yg = real_space_mesh(nx, ny, dx_nm, dy_nm)
    cx, cy = np.nanmean(xg), np.nanmean(yg)
    r2 = (xg - cx) ** 2 + (yg - cy) ** 2
    ux = 0.03 * np.exp(-r2 / (2 * (0.8**2)))
    uy = -0.02 * np.exp(-r2 / (2 * (1.0**2)))
    return ux, uy


def synthetic_image_data_lattice(**kwargs):
    image, _, _ = lattice_image(**kwargs)
    return synthetic_image_data(image, kwargs.get("dx_nm", 0.05), kwargs.get("dy_nm", 0.05), "synthetic_lattice")
