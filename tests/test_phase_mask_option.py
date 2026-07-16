import numpy as np

from gpa_phase_tool.interface import HorizontalInterface
from gpa_phase_tool.io_dm import synthetic_image_data
from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig, OutputConfig
from gpa_phase_tool.pipeline import context_from_image, run_raw_phase
from gpa_phase_tool.synthetic import lattice_image


def test_valid_mask_phase_option_preserves_entire_crystal_below_interface(tmp_path, monkeypatch):
    image, _, _ = lattice_image(g1=(5.0, 0.0), g2=(0.0, 3.4375), noise=0.0)
    config = GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2, truncate_sigma=3.0),
        output=OutputConfig(root=str(tmp_path)),
    )
    config.phase.apply_valid_mask_to_unwrapped = True
    valid = np.ones(image.shape, dtype=bool)
    valid[:20, :] = False
    valid[70:80, 30:50] = False
    monkeypatch.setattr("gpa_phase_tool.pipeline.default_valid_mask", lambda *args, **kwargs: valid.copy())
    monkeypatch.setattr(
        "gpa_phase_tool.pipeline.fit_horizontal_interface",
        lambda *args, **kwargs: HorizontalInterface(4.325, 40.5, 20.0, 40.0, 20, "below", 1.0),
    )
    ctx = context_from_image(synthetic_image_data(image, 0.05, 0.05, "masked.dm3"), config)
    run_raw_phase(ctx)
    raw = ctx.data["raw_phase"]
    assert raw["phase_mask_applied"] is True
    assert not raw["phase_valid_mask"][:20].any()
    assert raw["phase_valid_mask"][41:].all()
    assert np.isnan(raw["phi1_unwrapped"][:20]).all()
    assert np.isfinite(raw["phi1_unwrapped"][70:80, 30:50]).all()


def test_new_defaults_keep_complete_phase_and_disable_self_correction():
    config = GPAConfig()
    assert config.phase.apply_valid_mask_to_unwrapped is False
    assert config.self_correction.enabled_by_default is False
