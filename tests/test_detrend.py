import numpy as np

from gpa_phase_tool.coordinates import real_space_mesh
from gpa_phase_tool.detrend import joint_displacement_detrend
from gpa_phase_tool.phase import phase_from_displacement


def test_joint_affine_detrend_removes_common_displacement_and_keeps_local_signal():
    g1 = np.array([5.0, 0.0])
    g2 = np.array([0.0, 3.5])
    xg, yg = real_space_mesh(80, 80, 0.05, 0.05)
    ux = 0.01 + 0.002 * xg - 0.001 * yg
    uy = -0.004 - 0.001 * xg + 0.0015 * yg
    local = 0.2 * np.exp(-((xg - 2.0) ** 2 + (yg - 2.0) ** 2) / 0.08)
    phi1 = phase_from_displacement(g1, ux, uy) + local
    phi2 = phase_from_displacement(g2, ux, uy)
    roi = local < 0.01
    result = joint_displacement_detrend(phi1, phi2, g1, g2, 0.05, 0.05, np.ones_like(phi1, bool), roi=roi)
    assert np.nanstd(result.phi2_relative[roi]) < 1e-4
    assert np.nanmax(result.phi1_relative) > 0.15
