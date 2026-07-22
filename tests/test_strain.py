import numpy as np
import h5py

from gpa_phase_tool.coordinates import real_space_mesh
from gpa_phase_tool.flat_export import export_flat_context
from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig
from gpa_phase_tool.phase import phase_from_displacement
from gpa_phase_tool.pipeline import context_from_image, run_decomposed_displacement_strain, run_raw_phase
from gpa_phase_tool.strain import compute_displacement_strain
from gpa_phase_tool.synthetic import synthetic_image_data_lattice


def test_displacement_strain_affine_sign_and_components():
    dx = dy = 0.1
    xg, yg = real_space_mesh(50, 40, dx, dy)
    ux = 0.01 + 0.002 * xg - 0.003 * yg
    uy = -0.02 + 0.004 * xg + 0.005 * yg
    g1 = np.array([5.0, 0.0])
    g2 = np.array([0.0, 4.0])
    phi1 = phase_from_displacement(g1, ux, uy)
    phi2 = phase_from_displacement(g2, ux, uy)

    result = compute_displacement_strain(phi1, phi2, g1, g2, dx, dy, valid=np.ones_like(ux, dtype=bool), source="synthetic")
    inner = np.s_[2:-2, 2:-2]
    assert np.nanstd(result.ux_nm[inner] - ux[inner]) < 1e-6
    assert np.nanstd(result.uy_nm[inner] - uy[inner]) < 1e-6
    assert np.allclose(np.nanmedian(result.epsilon_xx[inner]), 0.002, atol=1e-6)
    assert np.allclose(np.nanmedian(result.epsilon_yy[inner]), 0.005, atol=1e-6)
    assert np.allclose(np.nanmedian(result.epsilon_xy[inner]), 0.5 * (-0.003 + 0.004), atol=1e-6)
    assert np.allclose(np.nanmedian(result.rotation_xy[inner]), 0.5 * (0.004 - (-0.003)), atol=1e-6)


def test_decomposed_displacement_strain_outputs_all_phase_sources(tmp_path):
    cfg = GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2),
    )
    cfg.output.root = str(tmp_path)
    ctx = context_from_image(synthetic_image_data_lattice(g1=(5.0, 0.0), g2=(0.0, 3.4375)), cfg)
    run_raw_phase(ctx)
    raw = ctx.data["raw_phase"]
    ctx.data["system_corrected"] = {
        "phi1_system": 0.25 * raw["phi1_unwrapped"],
        "phi2_system": 0.25 * raw["phi2_unwrapped"],
        "phi1_system_corrected": 0.75 * raw["phi1_unwrapped"],
        "phi2_system_corrected": 0.75 * raw["phi2_unwrapped"],
    }

    results = run_decomposed_displacement_strain(ctx)

    assert set(results) == {"raw", "system_corrected", "system_background"}
    assert results["raw"].ux_nm.shape == raw["phi1_unwrapped"].shape
    assert results["system_corrected"].source == "system_corrected_phase"
    assert results["system_background"].source == "system_background_phase"


def test_group_export_sorts_arrays_into_requested_folders(tmp_path):
    cfg = GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2),
    )
    cfg.output.root = str(tmp_path)
    ctx = context_from_image(synthetic_image_data_lattice(g1=(5.0, 0.0), g2=(0.0, 3.4375)), cfg)
    run_raw_phase(ctx)
    raw = ctx.data["raw_phase"]
    ctx.data["system_corrected"] = {
        "phi1_system": 0.25 * raw["phi1_unwrapped"],
        "phi2_system": 0.25 * raw["phi2_unwrapped"],
        "phi1_system_corrected": 0.75 * raw["phi1_unwrapped"],
        "phi2_system_corrected": 0.75 * raw["phi2_unwrapped"],
        "phi1_system_corrected_wrapped": np.angle(np.exp(1j * 0.75 * raw["phi1_unwrapped"])),
        "phi2_system_corrected_wrapped": np.angle(np.exp(1j * 0.75 * raw["phi2_unwrapped"])),
    }
    run_decomposed_displacement_strain(ctx)

    export_flat_context(ctx, tmp_path / "Sample001" / "image_001", save_png=False, save_npy=True, png_max_pixels=100_000)

    folder = tmp_path / "Sample001" / "image_001"
    with h5py.File(folder / "input_fft" / "data.h5", "r") as handle:
        assert {"input_image", "fft_log_power"} <= set(handle)
    with h5py.File(folder / "raw" / "data.h5", "r") as handle:
        assert {"raw_g1_unwrapped", "strain_raw_ux_nm"} <= set(handle)
    with h5py.File(folder / "system_corrected" / "data.h5", "r") as handle:
        assert {"system_phi1_corrected", "strain_system_corrected_epsilon_xx"} <= set(handle)
    with h5py.File(folder / "system_background" / "data.h5", "r") as handle:
        assert {"system_phi1_system", "strain_system_background_ux_nm"} <= set(handle)
    assert not (folder / "relative_detrended").exists()
