import numpy as np

from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig, OutputConfig
from gpa_phase_tool.pipeline import context_from_image, run_gvector_and_peaks, run_masks, run_raw_phase
from gpa_phase_tool.synthetic import affine_displacement, lattice_image
from gpa_phase_tool.io_dm import synthetic_image_data
from gpa_phase_tool.phase import phase_from_displacement


def _config(tmp_path):
    return GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2, truncate_sigma=3.0),
        output=OutputConfig(root=str(tmp_path)),
    )


def test_ideal_lattice_unwrapped_phase_is_nearly_constant(tmp_path):
    image, _, _ = lattice_image(g1=(5.0, 0.0), g2=(0.0, 3.4375), noise=0.0)
    ctx = context_from_image(synthetic_image_data(image, 0.05, 0.05, "ideal.dm3"), _config(tmp_path))
    run_gvector_and_peaks(ctx)
    run_masks(ctx)
    run_raw_phase(ctx)
    valid = ctx.data["raw_phase"]["valid_combined"]
    phi = ctx.data["raw_phase"]["phi1_unwrapped"][valid]
    assert np.nanstd(phi - np.nanmedian(phi)) < 0.05
    assert np.isfinite(ctx.data["raw_phase"]["phi1_unwrapped"]).all()
    assert np.isfinite(ctx.data["raw_phase"]["phi2_unwrapped"]).all()


def test_affine_displacement_phase_sign_and_scale(tmp_path):
    ux, uy = affine_displacement(128, 128, 0.05, 0.05)
    image, _, _ = lattice_image(g1=(5.0, 0.0), g2=(0.0, 3.4375), ux=ux, uy=uy)
    ctx = context_from_image(synthetic_image_data(image, 0.05, 0.05, "affine.dm3"), _config(tmp_path))
    run_raw_phase(ctx)
    valid = ctx.data["raw_phase"]["valid_combined"]
    expected = phase_from_displacement(np.array([5.0, 0.0]), ux, uy)
    measured = ctx.data["raw_phase"]["phi1_unwrapped"]
    offset = np.nanmedian(measured[valid] - expected[valid])
    assert np.nanstd((measured - offset - expected)[valid]) < 0.2
