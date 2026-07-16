from __future__ import annotations

import numpy as np


def amplitude_mask(amplitude: np.ndarray, relative_threshold: float = 0.15) -> np.ndarray:
    amp = np.asarray(amplitude, dtype=float)
    finite = np.isfinite(amp)
    if not np.any(finite):
        return np.zeros_like(amp, dtype=bool)
    ref = np.nanpercentile(amp[finite], 99)
    return finite & (amp >= relative_threshold * ref)


def border_mask(shape: tuple[int, int], border_px: int = 0) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    if border_px <= 0:
        return mask
    border_px = min(border_px, shape[0] // 2, shape[1] // 2)
    mask[:border_px, :] = False
    mask[-border_px:, :] = False
    mask[:, :border_px] = False
    mask[:, -border_px:] = False
    return mask


def combine_valid_masks(*masks: np.ndarray | None) -> np.ndarray:
    present = [np.asarray(m, dtype=bool) for m in masks if m is not None]
    if not present:
        raise ValueError("at least one mask is required")
    out = present[0].copy()
    for mask in present[1:]:
        out &= mask
    return out


def default_valid_mask(amplitude: np.ndarray, relative_threshold: float, border_px: int = 0, user_mask: np.ndarray | None = None) -> np.ndarray:
    return combine_valid_masks(amplitude_mask(amplitude, relative_threshold), border_mask(amplitude.shape, border_px), user_mask)
