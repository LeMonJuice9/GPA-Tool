import numpy as np

from gpa_phase_tool.calibration import apply_system_correction, build_system_model
from gpa_phase_tool.coordinates import real_space_mesh
from gpa_phase_tool.phase import phase_from_displacement


def test_system_correction_different_grid_reduces_low_frequency_residual():
    g1 = np.array([5.0, 0.0])
    g2 = np.array([0.0, 3.5])
    xr, yr = real_space_mesh(80, 80, 0.04, 0.04)
    uxr = 0.01 + 0.002 * xr - 0.001 * yr + 0.0002 * xr * yr
    uyr = -0.005 + 0.001 * xr + 0.0015 * yr
    p1r = phase_from_displacement(g1, uxr, uyr)
    p2r = phase_from_displacement(g2, uxr, uyr)
    model = build_system_model(p1r, p2r, np.ones_like(p1r, bool), g1, g2, 0.04, 0.04, order=2)

    xt, yt = real_space_mesh(64, 64, 0.05, 0.05)
    uxt = 0.01 + 0.002 * xt - 0.001 * yt + 0.0002 * xt * yt
    uyt = -0.005 + 0.001 * xt + 0.0015 * yt
    local = 0.1 * np.exp(-((xt - 1.5) ** 2 + (yt - 1.5) ** 2))
    p1t = phase_from_displacement(g1, uxt, uyt) + local
    p2t = phase_from_displacement(g2, uxt, uyt)
    out = apply_system_correction(p1t, p2t, g1, g2, model, 0.05, 0.05, extrapolation="warn")
    assert np.nanstd(out["phi1_system_corrected"] - local) < np.nanstd(p1t - local) * 0.2
