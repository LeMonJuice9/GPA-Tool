import h5py
import numpy as np

from gpa_group import clean_generated_npy, clean_intermediate_data
from gpa_phase_tool.interface import fit_horizontal_interface
from gpa_phase_tool.self_correction import SelfReference, apply_self_correction


def test_interface_fit_finds_horizontal_transition_in_physical_coordinates():
    valid = np.zeros((80, 100), dtype=bool)
    valid[30:, :] = True
    result = fit_horizontal_interface(valid, dx_nm=0.5, dy_nm=0.25, x_min_nm=20.0, x_max_nm=40.0)
    expected_y = (80 - 1 - 30) * 0.25
    assert abs(result.y_nm - expected_y) <= 0.25
    assert result.x_min_nm == 20.0
    assert result.x_max_nm == 40.0


def test_self_correction_preserves_values_outside_valid_mask():
    yy, xx = np.mgrid[:12, :14]
    ref1 = (0.2 * xx + 0.1 * yy).astype(np.float32)
    ref2 = (-0.1 * xx + 0.15 * yy).astype(np.float32)
    valid = np.ones(ref1.shape, dtype=bool)
    valid[:4] = False
    reference = SelfReference(ref1, ref2, valid, 0.5, 0.5, "middle.dm3", "raw")
    result = apply_self_correction(ref1 + 3.0, ref2 - 2.0, valid, 0.5, 0.5, reference)
    assert np.isfinite(result["phi1_self_corrected"]).all()
    assert np.isfinite(result["phi2_self_corrected"]).all()
    assert np.allclose(result["phi1_self_corrected"], 0.0, atol=1e-6)
    assert np.allclose(result["phi2_self_corrected"], 0.0, atol=1e-6)


def test_self_correction_extrapolates_small_domain_difference_without_nan():
    yy, xx = np.mgrid[:8, :9]
    ref = (0.1 * xx + 0.2 * yy).astype(np.float32)
    target_yy, target_xx = np.mgrid[:10, :11]
    target = (0.1 * target_xx + 0.2 * target_yy + 1.5).astype(np.float32)
    reference = SelfReference(ref, ref, np.ones(ref.shape, bool), 1.0, 1.0, "middle.dm3", "raw")
    result = apply_self_correction(target, target, np.ones(target.shape, bool), 1.0, 1.0, reference)
    assert np.isfinite(result["phi1_self_corrected"]).all()
    assert result["warnings"] == ["target grid extends outside the self-reference physical domain"]


def test_clean_npy_is_scoped_to_requested_results(tmp_path):
    sample_file = tmp_path / "results" / "sample" / "raw" / "a.npy"
    reference_file = tmp_path / "results" / "reference" / "reference_phi1_avg.npy"
    sample_file.parent.mkdir(parents=True)
    reference_file.parent.mkdir(parents=True)
    np.save(sample_file, np.ones(1))
    np.save(reference_file, np.ones(1))
    assert clean_generated_npy(tmp_path / "results", "sample") == 1
    assert not sample_file.exists()
    assert reference_file.exists()


def test_clean_intermediate_preserves_only_final_merged_strain(tmp_path):
    results = tmp_path / "results"
    intermediate = results / "sample" / "view" / "raw" / "data.h5"
    legacy = results / "sample" / "view" / "raw" / "legacy.npy"
    final = results / "sample" / "Merge" / "merged_strain.h5"
    reference = results / "reference" / "data.h5"
    for path in (intermediate, final, reference):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("epsilon_xx", data=np.ones((2, 2)))
    np.save(legacy, np.ones(1))

    assert clean_intermediate_data(results, "sample") == 2
    assert not intermediate.exists()
    assert not legacy.exists()
    assert final.exists()
    assert reference.exists()
