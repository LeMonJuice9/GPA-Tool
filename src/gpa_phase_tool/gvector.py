from __future__ import annotations

import math

import numpy as np

from .exceptions import GVectorError
from .models import GVectorConfig


def expected_gvectors(config: GVectorConfig) -> tuple[np.ndarray, np.ndarray]:
    theta = math.radians(config.theta_deg)
    gamma = math.radians(config.gamma_deg)
    g1 = config.a_inv_nm * np.array([math.cos(theta), math.sin(theta)], dtype=float)
    g2 = config.b_inv_nm * np.array([math.cos(theta + gamma), math.sin(theta + gamma)], dtype=float)
    validate_gvectors(g1, g2)
    return g1, g2


def validate_gvectors(g1: np.ndarray, g2: np.ndarray, max_condition: float = 1e4) -> None:
    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    if g1.shape != (2,) or g2.shape != (2,):
        raise GVectorError("g vectors must be length-2 arrays")
    if np.linalg.norm(g1) <= 0 or np.linalg.norm(g2) <= 0:
        raise GVectorError("g vectors must be non-zero")
    matrix = np.vstack([g1, g2])
    cond = np.linalg.cond(matrix)
    if not np.isfinite(cond) or cond > max_condition:
        raise GVectorError(f"g1/g2 are collinear or ill-conditioned: condition={cond:.3g}")


def resolve_gvectors(config: GVectorConfig) -> dict[str, np.ndarray]:
    g1_expected, g2_expected = expected_gvectors(config)
    g1_peak = np.asarray(config.g1_peak if config.g1_peak is not None else g1_expected, dtype=float)
    g2_peak = np.asarray(config.g2_peak if config.g2_peak is not None else g2_expected, dtype=float)
    g1_manual = np.asarray(config.g1_manual if config.g1_manual is not None else g1_peak, dtype=float)
    g2_manual = np.asarray(config.g2_manual if config.g2_manual is not None else g2_peak, dtype=float)

    if config.mask_center_mode == "expected":
        g1_mask, g2_mask = g1_expected, g2_expected
    elif config.mask_center_mode == "manual":
        g1_mask, g2_mask = g1_manual, g2_manual
    else:
        g1_mask, g2_mask = g1_peak, g2_peak

    if config.reference_mode == "peak":
        g1_ref, g2_ref = g1_peak, g2_peak
    elif config.reference_mode == "manual":
        g1_ref, g2_ref = g1_manual, g2_manual
    else:
        g1_ref, g2_ref = g1_expected, g2_expected

    return {
        "g1_expected": g1_expected,
        "g2_expected": g2_expected,
        "g1_peak": g1_peak,
        "g2_peak": g2_peak,
        "g1_mask": g1_mask,
        "g2_mask": g2_mask,
        "g1_reference": g1_ref,
        "g2_reference": g2_ref,
    }


def g_delta_summary(expected: np.ndarray, peak: np.ndarray) -> dict[str, float]:
    expected = np.asarray(expected, dtype=float)
    peak = np.asarray(peak, dtype=float)
    delta = peak - expected
    rel_norm = np.linalg.norm(delta) / max(np.linalg.norm(expected), np.finfo(float).eps)
    angle = math.degrees(math.atan2(peak[1], peak[0]) - math.atan2(expected[1], expected[0]))
    return {
        "delta_x_inv_nm": float(delta[0]),
        "delta_y_inv_nm": float(delta[1]),
        "relative_norm": float(rel_norm),
        "angle_delta_deg": float((angle + 180) % 360 - 180),
    }
