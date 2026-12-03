"""Read merged HDF5 directly and run project statistics and outlier audit."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from run import _project_config, _run_analysis
from window_outliers import clean_window_scan_csv

PROJECT = "5-20251219-etch-1100nm"


def run_analysis(project: str = PROJECT, *, clean_outliers: bool = True,
                 x_range_nm: tuple[float, float] | None = None) -> Path:
    _config_path, config = _project_config(project)
    output = ROOT / "Results" / project / "analysis"
    if config.get("workflow", "standard") == "raw_vertical_stack":
        import workflow_raw_vertical as vertical
        vertical.ANALYSIS_DIR = output
        vertical._run_analysis(ROOT / "Results" / project / "merge" / "raw_vertical_stack.h5", config)
    else:
        _run_analysis(project, None)
    if clean_outliers:
        for path in output.rglob("*initial_result.csv"):
            clean_window_scan_csv(path, x_range_nm=x_range_nm)
    return output


if __name__ == "__main__":
    print(run_analysis())
