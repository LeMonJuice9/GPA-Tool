from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.restoration import unwrap_phase as skimage_unwrap_phase

from .coordinates import real_space_mesh

PHASE_CONVENTION_SIGN = -1


def demodulation_factor(shape: tuple[int, int], dx_nm: float, dy_nm: float, g_reference: np.ndarray) -> np.ndarray:
    ny, nx = shape
    xg, yg = real_space_mesh(nx, ny, dx_nm, dy_nm)
    phase = -2.0j * np.pi * (g_reference[0] * xg + g_reference[1] * yg)
    return np.exp(phase).astype(np.complex64, copy=False)


def bragg_field_from_masked_fft(
    fft_shifted: np.ndarray,
    mask: np.ndarray,
    dx_nm: float,
    dy_nm: float,
    g_reference: np.ndarray,
) -> dict[str, np.ndarray]:
    from scipy import fft

    masked = fft_shifted * mask.astype(np.float32, copy=False)
    field = fft.ifft2(fft.ifftshift(masked), workers=-1).astype(np.complex64, copy=False)
    field *= demodulation_factor(field.shape, dx_nm, dy_nm, g_reference)
    amplitude = np.abs(field).astype(np.float32, copy=False)
    wrapped = np.angle(field).astype(np.float32, copy=False)
    return {"field": field, "amplitude": amplitude, "wrapped": wrapped}


def unwrap_valid_phase(wrapped: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    wrapped = np.asarray(wrapped, dtype=float)
    if valid is None:
        valid = np.isfinite(wrapped)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(wrapped)
    out = np.full(wrapped.shape, np.nan, dtype=np.float32)
    labels, count = ndimage.label(valid)
    if count == 0:
        return out, valid
    for label in range(1, count + 1):
        region = labels == label
        if int(region.sum()) < 4:
            continue
        region_values = np.zeros_like(wrapped)
        region_values[region] = wrapped[region]
        unwrapped = skimage_unwrap_phase(np.ma.array(region_values, mask=~region))
        out[region] = np.asarray(unwrapped, dtype=np.float32)[region]
    return out, valid


def wrap_phase(phase: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * phase))


def phase_from_displacement(g: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return -2.0 * np.pi * (g[0] * ux + g[1] * uy)


def displacement_from_two_phases(phi1: np.ndarray, phi2: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrix = -2.0 * np.pi * np.vstack([g1, g2])
    inv = np.linalg.inv(matrix)
    stacked = np.stack([phi1, phi2], axis=0).reshape(2, -1)
    disp = inv @ stacked
    return disp[0].reshape(phi1.shape), disp[1].reshape(phi1.shape)
