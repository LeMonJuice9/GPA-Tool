import numpy as np

from gpa_phase_tool.export import save_heatmap_png, save_png_previews


def test_save_heatmap_png(tmp_path):
    path = save_heatmap_png(tmp_path / "phase.png", np.linspace(-np.pi, np.pi, 100).reshape(10, 10), title="phase", cmap="twilight", vmin=-np.pi, vmax=np.pi)
    assert path.exists()
    assert path.stat().st_size > 1000


def test_save_png_previews_selects_phase_arrays(tmp_path):
    written = save_png_previews(
        tmp_path,
        {
            "02_raw_phase": {
                "g1_wrapped": np.zeros((8, 8)),
                "g2_unwrapped": np.ones((8, 8)),
                "not_previewed": np.ones((8, 8)),
            }
        },
    )
    assert len(written) == 2
    assert (tmp_path / "02_raw_phase" / "png" / "g1_wrapped.png").exists()
    assert (tmp_path / "02_raw_phase" / "png" / "g2_unwrapped.png").exists()
