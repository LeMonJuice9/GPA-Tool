from pathlib import Path

import h5py

from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig, OutputConfig
from gpa_phase_tool.pipeline import context_from_image, export_results, run_displacement_strain, run_raw_phase
from gpa_phase_tool.synthetic import synthetic_image_data_lattice


def test_output_tree_and_state_persistence(tmp_path):
    cfg = GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2),
        output=OutputConfig(root=str(tmp_path)),
    )
    ctx = context_from_image(synthetic_image_data_lattice(g1=(5.0, 0.0), g2=(0.0, 3.4375)), cfg)
    run_raw_phase(ctx)
    run_displacement_strain(ctx, source="raw")
    export_results(ctx)
    folder = Path(tmp_path) / "synthetic_lattice"
    assert (folder / "metadata.json").exists()
    assert (folder / "stage_state.json").exists()
    assert not (folder / "results.h5").exists()
    raw_h5 = folder / "02_raw_phase" / "data.h5"
    assert raw_h5.exists()
    with h5py.File(raw_h5, "r") as handle:
        assert "g1_unwrapped" in handle
    assert (folder / "02_raw_phase" / "png" / "g1_wrapped.png").exists()
    assert (folder / "02_raw_phase" / "png" / "g2_unwrapped.png").exists()
    with h5py.File(folder / "05_displacement_strain" / "data.h5", "r") as handle:
        assert "ux_nm" in handle
    assert (folder / "05_displacement_strain" / "png" / "epsilon_xx.png").exists()
