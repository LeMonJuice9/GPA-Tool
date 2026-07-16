import importlib.util
from pathlib import Path

import pytest


def _load_batch_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "process_remaining_samples.py"
    spec = importlib.util.spec_from_file_location("process_remaining_samples", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_batch_script_selects_all_or_one_sample(tmp_path):
    module = _load_batch_script()
    for name in ("sample_b", "sample_a", "skip_me"):
        (tmp_path / name).mkdir()
    selected = module.select_samples(tmp_path, scope="all", single_sample="", skipped={"skip_me"})
    assert [path.name for path in selected] == ["sample_a", "sample_b"]
    single = module.select_samples(tmp_path, scope="single", single_sample="sample_b", skipped=set())
    assert [path.name for path in single] == ["sample_b"]


def test_batch_script_rejects_missing_optional_prerequisite():
    module = _load_batch_script()
    with pytest.raises(ValueError, match="WITH_SELF_CORRECTION"):
        module.validate_settings(
            with_relative=False,
            with_self=False,
            run_direct_merge=True,
            run_displacement_merge=True,
            displacement_source="self_corrected",
            seam_trim_nm=3.0,
            strain_vmin=-0.015,
            strain_vmax=0.015,
        )
