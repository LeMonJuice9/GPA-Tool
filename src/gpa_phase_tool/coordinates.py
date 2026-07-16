from __future__ import annotations

import numpy as np

from .exceptions import CoordinateError


def real_space_axes(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    if nx <= 0 or ny <= 0 or dx_nm <= 0 or dy_nm <= 0:
        raise CoordinateError("nx, ny, dx_nm and dy_nm must be positive")
    x = np.arange(nx, dtype=float) * dx_nm
    y = (ny - 1 - np.arange(ny, dtype=float)) * dy_nm
    return x, y


def real_space_mesh(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = real_space_axes(nx, ny, dx_nm, dy_nm)
    return np.meshgrid(x, y)


def reciprocal_axes(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    if nx <= 0 or ny <= 0 or dx_nm <= 0 or dy_nm <= 0:
        raise CoordinateError("nx, ny, dx_nm and dy_nm must be positive")
    qx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx_nm))
    # Rows increase downward. Physical y increases upward, therefore the
    # physical qy associated with each FFT row is the negative row frequency.
    qy = -np.fft.fftshift(np.fft.fftfreq(ny, d=dy_nm))
    return qx, qy


def reciprocal_mesh(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[np.ndarray, np.ndarray]:
    qx, qy = reciprocal_axes(nx, ny, dx_nm, dy_nm)
    return np.meshgrid(qx, qy)


def dq(nx: int, ny: int, dx_nm: float, dy_nm: float) -> tuple[float, float]:
    return 1.0 / (nx * dx_nm), 1.0 / (ny * dy_nm)


def nyquist(dx_nm: float, dy_nm: float) -> tuple[float, float]:
    return 1.0 / (2.0 * dx_nm), 1.0 / (2.0 * dy_nm)


def inside_nyquist(g: np.ndarray, dx_nm: float, dy_nm: float) -> bool:
    nxq, nyq = nyquist(dx_nm, dy_nm)
    return abs(float(g[0])) < nxq and abs(float(g[1])) < nyq
