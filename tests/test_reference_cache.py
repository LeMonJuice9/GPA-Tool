from types import SimpleNamespace

import numpy as np

from gpa_phase_tool.models import GPAConfig
from gpa_phase_tool.reference_average import build_average_reference_model


def test_reference_average_builds_one_shared_cache_and_reuses_it(tmp_path, monkeypatch):
    paths = [tmp_path / "ref1.dm3", tmp_path / "ref2.dm3"]
    for index, path in enumerate(paths):
        path.write_bytes(f"reference-{index}".encode())

    def fake_context(path, config):
        meta = SimpleNamespace(nx=24, ny=20, dx_nm=0.2, dy_nm=0.25, fov_x_nm=4.8, fov_y_nm=5.0)
        return SimpleNamespace(meta=meta, data={}, source_path=path)

    def fake_raw(ctx, *, detect_interface=True):
        yy, xx = np.mgrid[:20, :24]
        shift = 0.2 if ctx.source_path.name == "ref2.dm3" else 0.0
        ctx.data["raw_phase"] = {
            "phi1_unwrapped": (0.01 * xx + shift).astype(np.float32),
            "phi2_unwrapped": (0.01 * yy - shift).astype(np.float32),
            "valid_combined": np.ones((20, 24), dtype=bool),
        }
        ctx.data["g"] = {
            "g1_reference": np.array([5.0, 0.0]),
            "g2_reference": np.array([0.0, 3.5]),
        }

    monkeypatch.setattr("gpa_phase_tool.reference_average.scan_dm3", lambda *args, **kwargs: paths)
    monkeypatch.setattr("gpa_phase_tool.reference_average.load_context", fake_context)
    monkeypatch.setattr("gpa_phase_tool.reference_average.run_raw_phase", fake_raw)
    monkeypatch.setattr("gpa_phase_tool.reference_average.export_reference_average", lambda *args, **kwargs: [])
    config = GPAConfig()
    config.system_correction.polynomial_order = 1
    output = tmp_path / "results" / "reference"

    first = build_average_reference_model(tmp_path, config, output_folder=output, save_png=False, save_npy=False)
    assert not first.cache_hit
    assert (output / "reference_cache.npz").exists()
    assert (output / "reference_manifest.json").exists()

    monkeypatch.setattr("gpa_phase_tool.reference_average.load_context", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache miss")))
    second = build_average_reference_model(tmp_path, config, output_folder=output, save_png=False, save_npy=False)
    assert second.cache_hit
    assert np.allclose(second.phi1_average, first.phi1_average, equal_nan=True)
