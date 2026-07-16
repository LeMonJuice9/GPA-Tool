from pathlib import Path

import numpy as np
import pytest

from gpa_phase_tool import io_dm
from gpa_phase_tool.io_dm import scan_dm3, sha256_file, synthetic_image_data
from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig, OutputConfig, StageName, StageStatus
from gpa_phase_tool.peak_fit import refine_peak_centroid
from gpa_phase_tool.pipeline import context_from_image, export_results, run_batch, run_raw_phase, run_relative_detrend, run_system_correction
from gpa_phase_tool.plotting import fft_figure, heatmap_figure
from gpa_phase_tool.state import can_run, default_states, mark_downstream_stale, parameter_hash
from gpa_phase_tool.synthetic import affine_displacement, gaussian_displacement, lattice_image
from gpa_phase_tool.calibration import build_system_model
from gpa_phase_tool.phase import phase_from_displacement


def test_scan_sha_and_dm3_reader_fallback(monkeypatch, tmp_path):
    p = tmp_path / "a.dm3"
    p.write_bytes(b"abc")
    (tmp_path / "b.txt").write_text("x")
    assert scan_dm3(tmp_path) == [p]
    assert sha256_file(p)

    image = synthetic_image_data(np.ones((4, 5)), 0.1, 0.2, str(p))

    def fail(path):
        raise RuntimeError("first failed")

    def ok(path):
        return image

    monkeypatch.setattr(io_dm, "_read_with_rsciio", fail)
    monkeypatch.setattr(io_dm, "_read_with_ncempy", ok)
    assert io_dm.read_dm3(p).metadata.reader_backend == "synthetic"


def test_dm3_scale_and_reader_failure(monkeypatch, tmp_path):
    assert io_dm._scale_to_nm(2.0, "Å") == 0.2
    with pytest.raises(Exception):
        io_dm._scale_to_nm(1.0, "pixel")
    p = tmp_path / "bad.dm3"
    p.write_bytes(b"bad")
    monkeypatch.setattr(io_dm, "_read_with_rsciio", lambda path: (_ for _ in ()).throw(RuntimeError("rsciio")))
    monkeypatch.setattr(io_dm, "_read_with_ncempy", lambda path: (_ for _ in ()).throw(RuntimeError("ncempy")))
    with pytest.raises(Exception):
        io_dm.read_dm3(p)


def test_peak_fit_success_and_failures():
    q = np.linspace(-1, 1, 41)
    qxg, qyg = np.meshgrid(q, q)
    power = np.exp(-((qxg - 0.2) ** 2 + (qyg + 0.1) ** 2) / 0.01)
    fit = refine_peak_centroid(power, q, q, np.array([0.2, -0.1]), 0.3)
    assert fit.success
    assert np.linalg.norm(fit.center - np.array([0.2, -0.1])) < 0.03
    assert not refine_peak_centroid(power, q, q, np.array([5.0, 5.0]), 0.1).success
    assert not refine_peak_centroid(np.zeros((3, 3)), np.arange(3), np.arange(3), np.array([1.0, 1.0]), 2.0).success


def test_state_helpers():
    states = default_states()
    states[StageName.FFT].status = StageStatus.COMPLETED
    states[StageName.RAW_PHASE].status = StageStatus.COMPLETED
    mark_downstream_stale(states, StageName.GVECTOR)
    assert states[StageName.RAW_PHASE].status == StageStatus.STALE
    assert can_run(states, [StageName.FFT])
    assert parameter_hash({"b": 2, "a": 1}) == parameter_hash({"a": 1, "b": 2})


def test_plotting_helpers_return_figures():
    fig = heatmap_figure(np.ones((3, 3)), title="h")
    assert fig.layout.title.text == "h"
    fft = fft_figure(np.ones((3, 3)), np.arange(3), np.arange(3), markers={"g": np.array([1, 2])})
    assert len(fft.data) >= 3


def test_pipeline_system_detrend_and_batch_failure(tmp_path):
    cfg = GPAConfig(
        g_vectors=GVectorConfig(a_inv_nm=5.0, b_inv_nm=3.4375, gamma_deg=90.0, theta_deg=0.0, refine_peak=False),
        mask=MaskConfig(spatial_resolution_fwhm_nm=1.2),
        output=OutputConfig(root=str(tmp_path)),
    )
    g1 = np.array([5.0, 0.0])
    g2 = np.array([0.0, 3.4375])
    ux, uy = affine_displacement(96, 96, 0.04, 0.04)
    model = build_system_model(
        phase_from_displacement(g1, ux, uy),
        phase_from_displacement(g2, ux, uy),
        np.ones_like(ux, bool),
        g1,
        g2,
        0.04,
        0.04,
        order=2,
    )
    aux, auy = affine_displacement(128, 128, 0.05, 0.05)
    lux, luy = gaussian_displacement(128, 128, 0.05, 0.05)
    image, _, _ = lattice_image(g1=tuple(g1), g2=tuple(g2), ux=aux + lux, uy=auy + luy)
    ctx = context_from_image(synthetic_image_data(image, 0.05, 0.05, "pipe.dm3"), cfg)
    run_raw_phase(ctx)
    cfg.system_correction.extrapolation = "warn"
    run_system_correction(ctx, model)
    result = run_relative_detrend(ctx)
    assert "relative" in result.__dict__["mode"] or result.mode == "joint_affine_displacement"
    export_results(ctx)

    missing = tmp_path / "missing.dm3"
    batch = run_batch([missing], cfg)
    assert batch[0][1] is None and batch[0][2]
