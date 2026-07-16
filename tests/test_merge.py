import json

import numpy as np

from gpa_phase_tool.merge import merge_sample_results


def _write_view(folder, *, height, width, value, dx=0.2, dy=0.3):
    (folder / "input_fft").mkdir(parents=True)
    (folder / "raw").mkdir()
    (folder / "system_corrected").mkdir()
    image = np.full((height, width), value, dtype=np.float32)
    raw = np.full((height, width), value + 1.0, dtype=np.float32)
    system = np.full((height, width), value + 2.0, dtype=np.float32)
    np.save(folder / "input_fft" / "input_image.npy", image)
    for name in ("epsilon_xx", "epsilon_yy", "epsilon_xy"):
        np.save(folder / "raw" / f"strain_raw_{name}.npy", raw)
        np.save(folder / "system_corrected" / f"strain_system_corrected_{name}.npy", system)
    with open(folder / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"dx_nm": dx, "dy_nm": dy}, handle)


def test_merge_bottom_aligns_and_orders_test_views(tmp_path):
    sample = tmp_path / "results" / "test"
    _write_view(sample / "EtchEdge", height=3, width=2, value=20.0)
    _write_view(sample / "EtchCenter", height=2, width=3, value=10.0)

    result = merge_sample_results(tmp_path / "results", "test", save_png=False, save_npy=True, fill_missing="nan")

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
