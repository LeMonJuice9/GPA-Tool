import json

import numpy as np

from gpa_phase_tool.merge import merge_displacement_then_strain, merge_sample_results


def _write_view(folder, *, height, width, value, dx=0.2, dy=0.3):
    (folder / "input_fft").mkdir(parents=True)
    (folder / "raw").mkdir()
    (folder / "system_corrected").mkdir()
    (folder / "self_corrected").mkdir()
    image = np.full((height, width), value, dtype=np.float32)
    raw = np.full((height, width), value + 1.0, dtype=np.float32)
    system = np.full((height, width), value + 2.0, dtype=np.float32)
    np.save(folder / "input_fft" / "input_image.npy", image)
    for name in ("epsilon_xx", "epsilon_yy", "epsilon_xy"):
        np.save(folder / "raw" / f"strain_raw_{name}.npy", raw)
        np.save(folder / "system_corrected" / f"strain_system_corrected_{name}.npy", system)
        np.save(folder / "self_corrected" / f"strain_self_corrected_{name}.npy", system)
    np.save(folder / "self_corrected" / "strain_self_corrected_ux_nm.npy", np.tile(np.arange(width, dtype=np.float32), (height, 1)))
    np.save(folder / "self_corrected" / "strain_self_corrected_uy_nm.npy", np.zeros((height, width), dtype=np.float32))
    np.save(folder / "system_corrected" / "strain_system_corrected_ux_nm.npy", np.tile(np.arange(width, dtype=np.float32), (height, 1)))
    np.save(folder / "system_corrected" / "strain_system_corrected_uy_nm.npy", np.zeros((height, width), dtype=np.float32))
    with open(folder / "raw" / "interface.json", "w", encoding="utf-8") as handle:
        json.dump({"y_nm": float((height - 2) * dy), "row_px": 1}, handle)
    with open(folder / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"dx_nm": dx, "dy_nm": dy}, handle)


def test_merge_bottom_aligns_and_orders_test_views(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "EtchEdge", height=3, width=2, value=20.0)
    _write_view(sample / "EtchCenter", height=2, width=3, value=10.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan", alignment_mode="bottom")

    merged = np.load(sample / "Merge" / "merge_raw_epsilon_xx.npy")
    assert result.ordered_images == ["EtchCenter", "EtchEdge"]
    assert merged.shape == (3, 5)
    assert np.allclose(merged[-2:, :3], 11.0)
    assert np.allclose(merged[:, 3:], 21.0)
    assert np.isnan(merged[0, :3]).all()
    assert (sample / "Merge" / "merge_system_corrected_epsilon_xy.npy").exists()
    assert (sample / "Merge" / "merge_x_nm.npy").exists()
    assert (sample / "Merge" / "merge_y_nm.npy").exists()


def test_merge_png_writes_mapping_and_separate_colorbar(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "Camera Ceta 630 kx 0001", height=3, width=2, value=20.0)
    _write_view(sample / "Camera Ceta 630 kx 0000", height=3, width=2, value=10.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=True, save_npy=False, fill_missing="nearest", png_max_pixels=100_000)

    assert result.ordered_images == ["Camera Ceta 630 kx 0000", "Camera Ceta 630 kx 0001"]
    assert (sample / "Merge" / "merge_raw_epsilon_xx.png").exists()
    assert (sample / "Merge" / "merge_raw_epsilon_xx_colorbar.png").exists()
    assert not (sample / "Merge" / "merge_raw_epsilon_xx.npy").exists()


def test_merge_interface_alignment_and_displacement_first(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "view0000", height=5, width=4, value=10.0, dy=1.0)
    _write_view(sample / "view0001", height=7, width=4, value=20.0, dy=1.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan")
    metadata = json.loads((result.folder / "merge_metadata.json").read_text(encoding="utf-8"))
    assert metadata["alignment"]["mode"] == "amorphous_crystal_interface"
    assert metadata["alignment"]["target_interface_y_nm"] == 4.0

    displacement = merge_displacement_then_strain(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan")
    assert (displacement.folder / "merged_epsilon_xx.npy").exists()
    assert np.load(displacement.folder / "merged_epsilon_xx.npy").shape[1] == 8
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
    merged = np.load(result.folder / "merge_raw_epsilon_xx.npy")
    metadata = json.loads((result.folder / "merge_metadata.json").read_text(encoding="utf-8"))
    assert merged.shape[1] == 6
    assert metadata["remove_amorphous_png"] is True
    assert metadata["alignment"]["seam_trim"]["enabled"] is True
    assert metadata["alignment"]["seam_trim"]["views"][0]["right_px"] == 1
    assert metadata["alignment"]["seam_trim"]["views"][1]["left_px"] == 1
