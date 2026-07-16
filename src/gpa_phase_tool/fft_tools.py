from __future__ import annotations

import numpy as np
from scipy import fft
from scipy import signal

from .coordinates import reciprocal_axes


def optional_tukey_window(image: np.ndarray, alpha: float | None = None) -> np.ndarray:
    if alpha is None or alpha <= 0:
        return np.asarray(image, dtype=np.float32)
    wy = signal.windows.tukey(image.shape[0], alpha=alpha)
    wx = signal.windows.tukey(image.shape[1], alpha=alpha)
    return (np.asarray(image, dtype=np.float32) * np.outer(wy, wx).astype(np.float32)).astype(np.float32, copy=False)


def fft2_shifted(image: np.ndarray, tukey_alpha: float | None = None) -> np.ndarray:
    work = optional_tukey_window(np.asarray(image, dtype=np.float32), tukey_alpha)
    return fft.fftshift(fft.fft2(work, workers=-1)).astype(np.complex64, copy=False)


def log_power(fft_shifted: np.ndarray) -> np.ndarray:
    power = np.abs(fft_shifted).astype(np.float32, copy=False)
    return np.log1p(power * power).astype(np.float32, copy=False)


def compute_fft_bundle(image: np.ndarray, dx_nm: float, dy_nm: float, tukey_alpha: float | None = None) -> dict[str, np.ndarray]:
    ny, nx = image.shape
    f = fft2_shifted(image, tukey_alpha=tukey_alpha)
    qx, qy = reciprocal_axes(nx, ny, dx_nm, dy_nm)
    return {"fft": f, "log_power": log_power(f), "qx": qx, "qy": qy}
