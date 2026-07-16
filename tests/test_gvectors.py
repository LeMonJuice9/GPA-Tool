import numpy as np

from gpa_phase_tool.gvector import expected_gvectors, g_delta_summary, resolve_gvectors
from gpa_phase_tool.models import GVectorConfig


def test_expected_gvectors_follow_physical_angles():
    cfg = GVectorConfig(a_inv_nm=2.0, b_inv_nm=3.0, gamma_deg=90.0, theta_deg=30.0)
    g1, g2 = expected_gvectors(cfg)
    assert np.allclose(g1, [np.sqrt(3), 1.0])
    assert np.allclose(g2, [-1.5, 3 * np.sqrt(3) / 2])


def test_resolve_keeps_peak_mask_and_expected_reference_separate():
    cfg = GVectorConfig(g1_peak=(5.1, 0.2), g2_peak=(0.1, 3.7), mask_center_mode="peak", reference_mode="expected")
    g = resolve_gvectors(cfg)
    assert np.allclose(g["g1_mask"], [5.1, 0.2])
    assert np.allclose(g["g1_reference"], g["g1_expected"])
    assert g_delta_summary(g["g1_expected"], g["g1_peak"])["relative_norm"] > 0
