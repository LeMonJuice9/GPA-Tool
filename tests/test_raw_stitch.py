import json

import numpy as np
import tifffile

from gpa_phase_tool.io_dm import synthetic_image_data
from gpa_phase_tool import raw_stitch
from gpa_phase_tool.raw_stitch import stitch_image_data


def test_stitch_recovers_overlap_vertical_shift_and_intensity_change():
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[:300, :700]
    base = (
        0.6 * np.sin(2.0 * np.pi * xx / 9.3)
        + 0.5 * np.cos(2.0 * np.pi * (xx + yy) / 13.7)
        + 0.004 * xx
        + 0.003 * yy
        + rng.normal(0.0, 0.15, (300, 700))
    ).astype(np.float32)
    left = base[10:266, :400]
    right = ((base[:256, 300:700] - 2.0) / 1.25).astype(np.float32)
    images = [
        synthetic_image_data(left, 0.1, 0.1, "left.dm3"),
        synthetic_image_data(right, 0.1, 0.1, "right.dm3"),
    ]

    stitched, alignments, dx_nm, dy_nm = stitch_image_data(
        images,
        overlap_nm=10.0,
        overlap_tolerance_nm=2.0,
        max_vertical_shift_nm=3.0,
        min_correlation=0.65,
        blend="cosine",
    )

    assert stitched.shape == (246, 700)
    assert dx_nm == dy_nm == 0.1
    assert len(alignments) == 1
    pair = alignments[0]
    assert pair.overlap_px == 100
    assert pair.vertical_shift_px == -10
    assert pair.correlation > 0.99
    assert np.isclose(pair.gain, 1.25, atol=1e-4)
    assert np.isclose(pair.offset, 2.0, atol=1e-4)


def test_stitch_raw_writes_float_tiff_png_and_metadata(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    base = rng.normal(size=(160, 360)).astype(np.float32)
    images = {
        "left.dm3": synthetic_image_data(base[6:146, :220], 0.1, 0.1, "left.dm3"),
        "right.dm3": synthetic_image_data(base[:140, 160:360], 0.1, 0.1, "right.dm3"),
    }
    monkeypatch.setattr(raw_stitch, "read_dm3", lambda path: images[str(path)])

    result = raw_stitch.stitch_raw_dm3(
        ["left.dm3", "right.dm3"],
        tmp_path / "StitchedRaw",
        overlap_nm=6.0,
        overlap_tolerance_nm=1.0,
        max_vertical_shift_nm=2.0,
        min_correlation=0.65,
    )

    saved = tifffile.imread(result.tiff_path)
    assert saved.dtype == np.float32
    assert saved.shape == result.shape == (134, 360)
    assert result.png_path.exists()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["dx_nm"] == metadata["dy_nm"] == 0.1
    assert metadata["pair_alignments"][0]["overlap_px"] == 60
