import numpy as np

from gpa_phase_tool.masks import gaussian_reciprocal_mask, sigma_q_from_fwhm
from gpa_phase_tool.models import MaskConfig


def test_sigma_q_formula():
    assert np.isclose(sigma_q_from_fwhm(2.0), np.sqrt(2 * np.log(2)) / (2 * np.pi))


def test_gaussian_mask_is_physical_circle_with_truncation():
    qx = np.linspace(-2, 2, 81)
    qy = np.linspace(2, -2, 81)
    cfg = MaskConfig(spatial_resolution_fwhm_nm=1.0, truncate_sigma=3.0)
    mask, sigma = gaussian_reciprocal_mask(qx, qy, np.array([0.2, -0.1]), cfg)
    qxg, qyg = np.meshgrid(qx, qy)
    r = np.sqrt((qxg - 0.2) ** 2 + (qyg + 0.1) ** 2)
    assert np.all(mask[r > 3 * sigma + 1e-12] == 0)
    near = np.abs(r - sigma) < 0.03
    assert np.nanstd(mask[near]) < 0.04
