import h5py
import numpy as np

from gpa_phase_tool.storage import read_h5_array, write_h5_values


def test_h5_storage_is_compressed_and_supports_direct_dataset_reads(tmp_path):
    path = tmp_path / "data.h5"
    first = np.zeros((256, 256), dtype=np.float32)
    second = np.arange(12, dtype=np.float32).reshape(3, 4)

    assert write_h5_values(path, {"first": first, "second": second, "mode": "raw"}, mode="w") == ["first", "second"]
    with h5py.File(path, "r") as handle:
        assert handle["first"].compression == "gzip"
        assert handle.attrs["mode"] == "raw"
    np.testing.assert_array_equal(read_h5_array(path, "second"), second)
    assert path.stat().st_size < first.nbytes + second.nbytes
