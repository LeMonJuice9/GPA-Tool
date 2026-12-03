"""HDF5 通用统计入口。

analyze_file(path, source, component, settings, output_root) 读取最终 HDF5；
path 是 .h5 文件，source 指 raw/system_corrected 等场，component 指 epsilon_xx 等；
settings 设厚度、分组、窗宽/步长等（长度均为 nm），output_root 是 Results 根目录。
analyze_batch 接受文件、目录或文件列表。直接运行时编辑文件顶部的
HDF5_INPUTS、SOURCE、COMPONENT、SETTINGS 和 OUTPUT_ROOT。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 直接运行或经总入口调用时不写 .pyc。

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts"))
from result_paths import result_path
from DataAnalysis.reader import H5StrainReader
from DataAnalysis.line_scan import line_scan
from DataAnalysis.surface_avg import surface_avg
from DataAnalysis.region_statistic import region_statistic
from DataAnalysis.window_scan import window_scan

SOURCE = "raw"
COMPONENT = "epsilon_xx"
# 独立运行时填最终 HDF5 文件或其所在目录；留空会明确报错。
# 例如 ROOT / "Results" / "HDF5" / "GPA1st" / "BentSi.h5"
# 或 ROOT / "Results" / "HDF5" / "GPA1st"（分析目录内所有 .h5）。
HDF5_INPUTS: list[str | Path] = []
SETTINGS = {
    "methods": ["line_scan", "surface_avg", "region_statistic", "window_scan"],
    "thickness_nm": 5.0,
    "region_direction": "x",
    "region_count": 100,
    "histogram_bins": 800,
    "window_width_nm": 5.0,
    "window_step_nm": 2.0,
    "criteria_gaussian_sigma_max": 0.01,
}
OUTPUT_ROOT: Path | None = None  # None 表示 ROOT / "Results"。


def analyze_file(path: str | Path, *, source: str = SOURCE, component: str = COMPONENT,
                 settings: dict | None = None, output_root: str | Path | None = None) -> Path:
    path = Path(path)
    options = settings or {}
    project = path.stem
    result_root = Path(output_root) if output_root else ROOT / "Results"
    out = result_root / project / "DataAnalysis"
    reader = H5StrainReader(path)
    x1, x2, y1, y2 = reader.coordinate_bounds(source, component)
    methods = set(options.get("methods", ("line_scan", "surface_avg", "region_statistic", "window_scan")))
    unsupported = methods - {"line_scan", "surface_avg", "region_statistic", "window_scan"}
    if unsupported:
        raise ValueError(f"unknown statistics methods: {sorted(unsupported)}")
    if "line_scan" in methods:
        line_scan(reader, out, project, source=source, component=component,
                  x1_nm=x1, x2_nm=x2, y1_nm=y1, y2_nm=y2, average_direction="y")
    info = reader.field_info(source, component)
    if info.interface_y_nm is not None:
        thickness = float(options.get("thickness_nm", 5.0))
        direction = options.get("region_direction", "x")
        if "surface_avg" in methods:
            surface_avg(reader, out, project, source=source, component=component,
                        x1_nm=x1, x2_nm=x2, thickness_nm=thickness)
        if "region_statistic" in methods:
            region_statistic(reader, out, project, source=source, component=component,
                             x1_nm=x1, x2_nm=x2, thickness_nm=thickness,
                             direction=direction, k=int(options.get("region_count", 100)),
                             nbin=int(options.get("histogram_bins", 800)))
        if "window_scan" in methods:
            window_scan(reader, out, project, source=source, component=component,
                        x1_nm=x1, x2_nm=x2, thickness_nm=thickness, direction=direction,
                        window_width_nm=float(options.get("window_width_nm", 5.0)),
                        step_nm=float(options.get("window_step_nm", 2.0)),
                        nbin=int(options.get("histogram_bins", 800)),
                        criteria_gaussian_sigma_max=float(options.get("criteria_gaussian_sigma_max", 0.01)))
    elif methods - {"line_scan"} and "methods" in options:
        raise ValueError("SurfaceAvg, RegionStatistic and WindowScan require interface_y_nm in HDF5")
    return out


def analyze_batch(inputs: str | Path | list[str | Path], **kwargs) -> list[Path]:
    selected = [inputs] if isinstance(inputs, (str, Path)) else inputs
    files = [h5 for item in selected for h5 in
             (sorted(Path(item).glob("*.h5")) if Path(item).is_dir() else [Path(item)])]
    if not files:
        raise FileNotFoundError("no HDF5 files selected")
    return [analyze_file(path, **kwargs) for path in files]


def main() -> list[Path]:
    """Run the file-top independent-analysis selection from a Python editor."""
    if not HDF5_INPUTS:
        raise ValueError("先在 Statistics.py 顶部的 HDF5_INPUTS 填入 .h5 文件或目录")
    destination = result_path(OUTPUT_ROOT or "Results")
    return analyze_batch(HDF5_INPUTS, source=SOURCE, component=COMPONENT,
                         settings=SETTINGS, output_root=destination)


if __name__ == "__main__":
    print(main())
