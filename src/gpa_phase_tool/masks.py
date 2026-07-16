from __future__ import annotations

import math

import numpy as np

from .models import MaskConfig


def sigma_q_from_fwhm(spatial_resolution_fwhm_nm: float) -> float:
    if spatial_resolution_fwhm_nm <= 0:
        raise ValueError("spatial resolution FWHM must be positive")
    return math.sqrt(2.0 * math.log(2.0)) / (math.pi * spatial_resolution_fwhm_nm)


def gaussian_reciprocal_mask(
    qx: np.ndarray,
    qy: np.ndarray,
    center_g: np.ndarray,
    config: MaskConfig,
) -> tuple[np.ndarray, float]:
    sigma_q = sigma_q_from_fwhm(config.spatial_resolution_fwhm_nm)
    qxg, qyg = np.meshgrid(qx, qy)
    r2 = (qxg - center_g[0]) ** 2 + (qyg - center_g[1]) ** 2
    mask = np.exp(-r2 / (2.0 * sigma_q**2))
    mask[r2 > (config.truncate_sigma * sigma_q) ** 2] = 0.0
    return mask.astype(float), sigma_q


def mask_overlap_warnings(center_g: np.ndarray, sigma_q: float, truncate_sigma: float, other_g: np.ndarray | None = None) -> list[str]:
    warnings: list[str] = []
    radius = sigma_q * truncate_sigma
    if np.linalg.norm(center_g) <= radius:
        warnings.append("mask overlaps zero frequency")
    if other_g is not None and np.linalg.norm(np.asarray(center_g) - np.asarray(other_g)) <= 2 * radius:
        warnings.append("mask may overlap neighboring reflection")
    return warnings


def sensitivity_masks(qx: np.ndarray, qy: np.ndarray, center_g: np.ndarray, config: MaskConfig) -> dict[str, np.ndarray]:
    out = {}
    for factor in (0.8, 1.0, 1.2):
        cfg = MaskConfig(spatial_resolution_fwhm_nm=config.spatial_resolution_fwhm_nm * factor, truncate_sigma=config.truncate_sigma)
        out[f"{factor:.1f}x"] = gaussian_reciprocal_mask(qx, qy, center_g, cfg)[0]
    return out
