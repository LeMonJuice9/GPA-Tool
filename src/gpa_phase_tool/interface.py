from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class HorizontalInterface:
    y_nm: float
    row_px: float
    x_min_nm: float
    x_max_nm: float
    n_columns: int
    crystal_side: str
    confidence: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def fit_horizontal_interface(
    valid_combined: np.ndarray,
    dx_nm: float,
    dy_nm: float,
    *,
    x_min_nm: float = 20.0,
    x_max_nm: float = 40.0,
    min_column_valid_fraction: float = 0.1,
) -> HorizontalInterface:
    """Fit the dominant amorphous/crystal transition with a physical y=const line."""
    valid = np.asarray(valid_combined, dtype=bool)
    if valid.ndim != 2:
        raise ValueError("valid_combined must be a 2D array")
    ny, nx = valid.shape
    x_nm = np.arange(nx, dtype=float) * dx_nm
    selected = (x_nm >= x_min_nm) & (x_nm <= x_max_nm)
    if int(selected.sum()) < 3:
        raise ValueError(f"interface fit band [{x_min_nm}, {x_max_nm}] nm contains fewer than 3 columns")

    band = valid[:, selected]
    row_fraction = band.mean(axis=1)
    smooth = ndimage.gaussian_filter1d(row_fraction.astype(float), max(1.0, ny / 300.0), mode="nearest")
    gradient = np.diff(smooth)
    margin = max(2, int(round(0.02 * ny)))
    candidates = np.arange(gradient.size)
    usable = (candidates >= margin) & (candidates < gradient.size - margin)
    strength = np.where(usable, np.abs(gradient), -np.inf)
    dominant = int(np.argmax(strength))
    if not np.isfinite(strength[dominant]) or strength[dominant] <= 0:
        raise ValueError("no valid-mask transition found in interface fit band")

    transition_rows: list[float] = []
    radius = max(4, int(round(0.08 * ny)))
    lower = max(0, dominant - radius)
    upper = min(ny - 1, dominant + radius)
    for column in band.T:
        transitions = np.flatnonzero(column[1:] != column[:-1])
        transitions = transitions[(transitions >= lower) & (transitions <= upper)]
        if transitions.size:
            transition_rows.append(float(transitions[np.argmin(np.abs(transitions - dominant))]) + 0.5)
    minimum = max(3, int(np.ceil(selected.sum() * min_column_valid_fraction)))
    if len(transition_rows) < minimum:
        raise ValueError(f"only {len(transition_rows)} interface columns found; need at least {minimum}")

    rows = np.asarray(transition_rows, dtype=float)
    median = float(np.median(rows))
    mad = float(np.median(np.abs(rows - median)))
    keep = np.abs(rows - median) <= max(2.0, 3.0 * 1.4826 * mad)
    fitted_row = float(np.median(rows[keep]))
    y_nm = float((ny - 1 - fitted_row) * dy_nm)
    top_valid = float(np.mean(band[: max(1, int(fitted_row)), :]))
    bottom_valid = float(np.mean(band[min(ny - 1, int(np.ceil(fitted_row))) :, :]))
    crystal_side = "above" if top_valid > bottom_valid else "below"
    confidence = abs(top_valid - bottom_valid) * float(np.mean(keep) * len(rows) / selected.sum())
    return HorizontalInterface(y_nm, fitted_row, x_min_nm, x_max_nm, len(transition_rows), crystal_side, confidence)
