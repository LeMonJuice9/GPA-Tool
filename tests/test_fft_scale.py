import numpy as np

from gpa_phase_tool.coordinates import real_space_mesh
from gpa_phase_tool.fft_tools import compute_fft_bundle


def test_known_sinusoid_peak_lands_in_physical_q():
    nx = ny = 64
    dx = dy = 0.05
    g = np.array([3.125, 2.5])
    xg, yg = real_space_mesh(nx, ny, dx, dy)
    image = np.cos(2 * np.pi * (g[0] * xg + g[1] * yg))
    bundle = compute_fft_bundle(image, dx, dy)
    power = bundle["log_power"].copy()
    cy = np.argmin(np.abs(bundle["qy"]))
    cx = np.argmin(np.abs(bundle["qx"]))
    power[cy - 1 : cy + 2, cx - 1 : cx + 2] = 0
    iy, ix = np.unravel_index(np.argmax(power), power.shape)
    peak = np.array([bundle["qx"][ix], bundle["qy"][iy]])
    assert min(np.linalg.norm(peak - g), np.linalg.norm(peak + g)) < 1e-12
