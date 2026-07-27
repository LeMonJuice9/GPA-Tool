from pathlib import Path

import h5py
import numpy as np

from DataAnalysis.data_analysis import H5StrainReader, line_scan, region_statistic, surface_avg


def _h5(path: Path) -> None:
    x = np.arange(10, dtype=float)
    y = np.arange(8, dtype=float)[::-1]
    values = y[:, None] + 2 * x[None, :]
    with h5py.File(path, "w") as handle:
        handle.create_dataset("merge_system_corrected_epsilon_xx", data=values)
        handle.create_dataset("merge_raw_epsilon_xx", data=values + 1)
        handle.attrs["dx_nm"] = 1.0
        handle.attrs["dy_nm"] = 1.0
        handle.attrs["extent_nm"] = [0.0, 10.0, -0.5, 7.5]
        handle.attrs["interface_y_nm"] = 6.0


def test_reader_and_line_scan(tmp_path):
    path = tmp_path / "sample.h5"
    _h5(path)
    reader = H5StrainReader(path)
    info, region = reader.read_region(x1_nm=2, x2_nm=4, y1_nm=3, y2_nm=5)
    assert info.dataset == "merge_system_corrected_epsilon_xx"
    assert region.values.shape == (3, 3)
    outputs = line_scan(reader, tmp_path / "result", "sample", x1_nm=2, x2_nm=4, y1_nm=3, y2_nm=5)
    data = np.loadtxt(outputs[0])
    assert np.allclose(data[:, 0], [2, 3, 4])
    assert np.allclose(data[:, 1], [8, 10, 12])
    assert outputs[1].exists()


def test_surface_and_region_outputs(tmp_path):
    path = tmp_path / "sample.h5"
    _h5(path)
    reader = H5StrainReader(path)
    surface = surface_avg(
        reader, tmp_path / "result", "sample",
        x1_nm=1, x2_nm=8, thickness_nm=2,
    )
    assert len(surface) == 2 and all(item.exists() for item in surface)
    surface_data = np.loadtxt(surface[0])
    assert np.allclose(surface_data[:, 0], np.arange(1, 9))
    assert np.allclose(surface_data[:, 1], 2 * np.arange(1, 9) + 5)
    outputs = region_statistic(
        reader, tmp_path / "result", "sample", x1_nm=0, x2_nm=9, thickness_nm=4,
        direction="x", k=5, nbin=8,
    )
    assert len(outputs) == 5 and all(item.exists() for item in outputs)
    average = np.loadtxt(outputs[0])
    gaussian = np.loadtxt(outputs[1])
    assert average.shape == (5, 2)
    assert gaussian.shape == (5, 3)


def test_region_statistic_keeps_absolute_y1_compatibility(tmp_path):
    path = tmp_path / "sample.h5"
    _h5(path)
    reader = H5StrainReader(path)
    outputs = region_statistic(
        reader, tmp_path / "result", "sample", x1_nm=0, x2_nm=9, y1_nm=2,
        direction="x", k=2, nbin=8,
    )
    assert all(item.exists() for item in outputs)
