from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .coordinates import real_space_axes
from .phase import wrap_phase


@dataclass(frozen=True)
class SelfReference:
    phi1: np.ndarray
    phi2: np.ndarray
    valid: np.ndarray
    dx_nm: float
    dy_nm: float
    source_image: str
    phase_source: str


def _resample_full_phase(
    phase: np.ndarray,
    src_dx_nm: float,
    src_dy_nm: float,
    target_shape: tuple[int, int],
    target_dx_nm: float,
    target_dy_nm: float,
) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(phase, dtype=np.float64)
    src_x, src_y_desc = real_space_axes(source.shape[1], source.shape[0], src_dx_nm, src_dy_nm)
    target_x, target_y_desc = real_space_axes(target_shape[1], target_shape[0], target_dx_nm, target_dy_nm)
    # Preserve the complete target field. Linear extrapolation is restricted to
    # the target pixels outside the recorded physical overlap and is reported by
    # apply_self_correction rather than silently turning those pixels into NaN.
    interpolator = RegularGridInterpolator((src_y_desc[::-1], src_x), source[::-1], bounds_error=False, fill_value=None)
    x_grid, y_grid = np.meshgrid(target_x, target_y_desc)
    points = np.column_stack([y_grid.ravel(), x_grid.ravel()])
    output = interpolator(points).reshape(target_shape).astype(np.float32)
    inside = (
        (x_grid >= float(src_x.min()))
        & (x_grid <= float(src_x.max()))
        & (y_grid >= float(src_y_desc.min()))
        & (y_grid <= float(src_y_desc.max()))
    )
    return output, inside


def apply_self_correction(
    phi1_target: np.ndarray,
    phi2_target: np.ndarray,
    valid_target: np.ndarray,
    target_dx_nm: float,
    target_dy_nm: float,
    reference: SelfReference,
    *,
    extrapolation: str = "warn",
) -> dict[str, np.ndarray | float | str | list[str]]:
    """Subtract one shared unwrapped phase reference without masking target output."""
    shape = np.asarray(phi1_target).shape
    warnings: list[str] = []
    same_grid = (
        reference.phi1.shape == shape
        and np.isclose(reference.dx_nm, target_dx_nm)
        and np.isclose(reference.dy_nm, target_dy_nm)
    )
    if same_grid:
        ref1 = np.asarray(reference.phi1, dtype=np.float32).copy()
        ref2 = np.asarray(reference.phi2, dtype=np.float32).copy()
        ref_valid = np.asarray(reference.valid, dtype=bool).copy()
        inside = np.isfinite(ref1) & np.isfinite(ref2)
    else:
        ref1, inside1 = _resample_full_phase(reference.phi1, reference.dx_nm, reference.dy_nm, shape, target_dx_nm, target_dy_nm)
        ref2, inside2 = _resample_full_phase(reference.phi2, reference.dx_nm, reference.dy_nm, shape, target_dx_nm, target_dy_nm)
        ref_valid_float, _ = _resample_full_phase(reference.valid.astype(np.float32), reference.dx_nm, reference.dy_nm, shape, target_dx_nm, target_dy_nm)
        ref_valid = ref_valid_float > 0.5
        inside = inside1 & inside2
    if not inside.all():
        message = "target grid extends outside the self-reference physical domain"
        if extrapolation == "forbid":
            raise ValueError(message)
        warnings.append(message)

    target1 = np.asarray(phi1_target, dtype=np.float32)
    target2 = np.asarray(phi2_target, dtype=np.float32)
    fit_valid = np.asarray(valid_target, dtype=bool) & ref_valid & inside & np.isfinite(target1) & np.isfinite(target2)
    if int(fit_valid.sum()) < 8:
        fit_valid = inside & np.isfinite(target1) & np.isfinite(target2)
        warnings.append("self-correction phase offset used all finite overlap because valid-mask overlap was too small")
    if int(fit_valid.sum()) < 1:
        raise ValueError("self reference and target have no finite physical overlap")
    offset1 = float(np.nanmedian(target1[fit_valid] - ref1[fit_valid]))
    offset2 = float(np.nanmedian(target2[fit_valid] - ref2[fit_valid]))
    background1 = ref1 + offset1
    background2 = ref2 + offset2
    corrected1 = target1 - background1
    corrected2 = target2 - background2
    return {
        "phi1_self_background": background1,
        "phi2_self_background": background2,
        "phi1_self_corrected": corrected1,
        "phi2_self_corrected": corrected2,
        "phi1_self_corrected_wrapped": wrap_phase(corrected1),
        "phi2_self_corrected_wrapped": wrap_phase(corrected2),
        "reference_overlap": inside,
        "phase_offset_g1_rad": offset1,
        "phase_offset_g2_rad": offset2,
        "reference_image": reference.source_image,
        "phase_source": reference.phase_source,
        "warnings": warnings,
    }
