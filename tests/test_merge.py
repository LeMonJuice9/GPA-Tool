import json

import h5py
import numpy as np

from gpa_phase_tool.merge import merge_displacement_then_strain, merge_sample_results
from gpa_phase_tool.storage import write_h5_values


def _write_view(folder, *, height, width, value, dx=0.2, dy=0.3):
    (folder / "input_fft").mkdir(parents=True)
    (folder / "raw").mkdir()
    (folder / "system_corrected").mkdir()
    (folder / "self_corrected").mkdir()
    image = np.full((height, width), value, dtype=np.float32)
    raw = np.full((height, width), value + 1.0, dtype=np.float32)
    system = np.full((height, width), value + 2.0, dtype=np.float32)
    write_h5_values(folder / "input_fft" / "data.h5", {"input_image": image})
    for name in ("epsilon_xx", "epsilon_yy", "epsilon_xy"):
        write_h5_values(folder / "raw" / "data.h5", {f"strain_raw_{name}": raw})
        write_h5_values(folder / "system_corrected" / "data.h5", {f"strain_system_corrected_{name}": system})
        write_h5_values(folder / "self_corrected" / "data.h5", {f"strain_self_corrected_{name}": system})
    write_h5_values(
        folder / "self_corrected" / "data.h5",
        {
            "strain_self_corrected_ux_nm": np.tile(np.arange(width, dtype=np.float32), (height, 1)),
            "strain_self_corrected_uy_nm": np.zeros((height, width), dtype=np.float32),
        },
    )
    write_h5_values(
        folder / "system_corrected" / "data.h5",
        {
            "strain_system_corrected_ux_nm": np.tile(np.arange(width, dtype=np.float32), (height, 1)),
            "strain_system_corrected_uy_nm": np.zeros((height, width), dtype=np.float32),
        },
    )
    with open(folder / "raw" / "interface.json", "w", encoding="utf-8") as handle:
        json.dump({"y_nm": float((height - 2) * dy), "row_px": 1}, handle)
    with open(folder / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"dx_nm": dx, "dy_nm": dy}, handle)


def test_merge_bottom_aligns_and_orders_test_views(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "EtchEdge", height=3, width=2, value=20.0)
    _write_view(sample / "EtchCenter", height=2, width=3, value=10.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan", alignment_mode="bottom")

    with h5py.File(sample / "Merge" / "merged_strain.h5", "r") as handle:
        merged = handle["merge_raw_epsilon_xx"][...]
    assert result.ordered_images == ["EtchCenter", "EtchEdge"]
    assert merged.shape == (3, 5)
    assert np.allclose(merged[-2:, :3], 11.0)
    assert np.allclose(merged[:, 3:], 21.0)
    assert np.isnan(merged[0, :3]).all()
    with h5py.File(sample / "Merge" / "merged_strain.h5", "r") as handle:
        assert "merge_system_corrected_epsilon_xy" in handle
        assert "merge_input_image" not in handle


def test_merge_png_writes_mapping_and_separate_colorbar(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "Camera Ceta 630 kx 0001", height=3, width=2, value=20.0)
    _write_view(sample / "Camera Ceta 630 kx 0000", height=3, width=2, value=10.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=True, save_npy=False, fill_missing="nearest", png_max_pixels=100_000)

    assert result.ordered_images == ["Camera Ceta 630 kx 0000", "Camera Ceta 630 kx 0001"]
    assert (sample / "Merge" / "merge_raw_epsilon_xx.png").exists()
    assert (sample / "Merge" / "merge_raw_epsilon_xx_colorbar.png").exists()
    assert not (sample / "Merge" / "merged_strain.h5").exists()


def test_merge_interface_alignment_and_displacement_first(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "view0000", height=5, width=4, value=10.0, dy=1.0)
    _write_view(sample / "view0001", height=7, width=4, value=20.0, dy=1.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan")
    metadata = json.loads((result.folder / "merge_metadata.json").read_text(encoding="utf-8"))
    assert metadata["alignment"]["mode"] == "amorphous_crystal_interface"
    assert metadata["alignment"]["target_interface_y_nm"] == 4.0

    displacement = merge_displacement_then_strain(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan")
    with h5py.File(displacement.folder / "merged_strain.h5", "r") as handle:
        assert handle["merged_epsilon_xx"].shape[1] == 8
        assert "merged_ux_nm" not in handle
    assert displacement.folder.name == "system_corrected"


def test_merge_can_trim_seams_and_hide_amorphous_png(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "view0000", height=5, width=4, value=10.0, dx=0.2, dy=1.0)
    _write_view(sample / "view0001", height=5, width=4, value=20.0, dx=0.2, dy=1.0)
    result = merge_sample_results(
        tmp_path / "results",
        "test",
        save_png=True,
        save_npy=True,
        fill_missing="nan",
        seam_trim_nm=0.2,
        remove_amorphous_png=True,
    )
    with h5py.File(result.folder / "merged_strain.h5", "r") as handle:
        merged = handle["merge_raw_epsilon_xx"][...]
    metadata = json.loads((result.folder / "merge_metadata.json").read_text(encoding="utf-8"))
    assert merged.shape[1] == 6
    assert metadata["remove_amorphous_png"] is True
    assert metadata["alignment"]["seam_trim"]["enabled"] is True
    assert metadata["alignment"]["seam_trim"]["views"][0]["right_px"] == 1
    assert metadata["alignment"]["seam_trim"]["views"][1]["left_px"] == 1
