"""DataAnalysis 命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from data_analysis import H5StrainReader, line_scan, region_statistic, surface_avg


ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="独立 HDF5 应变场数据分析")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--analysis", choices=["line_scan", "surface_avg", "region_statistic", "all"])
    parser.add_argument("--input", type=Path, help="覆盖 config.input_file")
    parser.add_argument("--source", help="raw/system_corrected/self_corrected/relative_detrended")
    parser.add_argument("--component", choices=["epsilon_xx", "epsilon_yy", "epsilon_xy"])
    parser.add_argument("--x1", type=float)
    parser.add_argument("--x2", type=float)
    parser.add_argument("--y1", type=float, help="LineScan/RegionStatistic 使用的 y 下边界，单位 nm")
    parser.add_argument("--y2", type=float, help="仅 LineScan 使用")
    parser.add_argument(
        "--thickness",
        "--t",
        dest="thickness",
        type=float,
        help="SurfaceAvg 使用：交界线以下的分析厚度，单位 nm",
    )
    parser.add_argument("--direction", choices=["x", "y"], help="LineScan 为平均方向；RegionStatistic 为分割方向")
    parser.add_argument("--k", type=int)
    parser.add_argument("--nbin", type=int)
    parser.add_argument("--list-fields", action="store_true")
    return parser


def _value(args: argparse.Namespace, section: dict, arg: str, key: str | None = None):
    value = getattr(args, arg)
    return value if value is not None else section[key or arg]


def main() -> None:
    args = _parser().parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if args.input is not None:
        input_path = args.input
        if not input_path.is_absolute():
            input_path = (Path.cwd() / input_path).resolve()
    else:
        input_path = Path(cfg["input_file"])
        if not input_path.is_absolute():
            input_path = (args.config.parent / input_path).resolve()
    output_root = Path(cfg.get("output_root", "result"))
    if not output_root.is_absolute():
        output_root = (args.config.parent / output_root).resolve()
    reader = H5StrainReader(input_path)
    if args.list_fields:
        print("\n".join(reader.available_fields()))
        return
    analysis = args.analysis or cfg.get("analysis", "surface_avg")
    source = args.source or cfg.get("source", "system_corrected")
    component = args.component or cfg.get("component", "epsilon_xx")
    sample_name = cfg.get("sample_name") or input_path.stem
    actions = ["line_scan", "surface_avg", "region_statistic"] if analysis == "all" else [analysis]
    outputs: list[Path] = []
    for action in actions:
        section = cfg[action]
        common = dict(reader=reader, output_root=output_root, sample_name=sample_name, source=source, component=component)
        if action == "line_scan":
            outputs += line_scan(
                **common, x1_nm=_value(args, section, "x1"), x2_nm=_value(args, section, "x2"),
                y1_nm=_value(args, section, "y1"), y2_nm=_value(args, section, "y2"),
                average_direction=_value(args, section, "direction", "average_direction"),
            )
        elif action == "surface_avg":
            outputs += surface_avg(
                **common, x1_nm=_value(args, section, "x1"), x2_nm=_value(args, section, "x2"),
                thickness_nm=_value(args, section, "thickness", "thickness_nm"),
            )
        elif action == "region_statistic":
            if args.y1 is not None:
                y1_nm = args.y1
                thickness_nm = None
            elif args.thickness is not None:
                y1_nm = None
                thickness_nm = args.thickness
            else:
                y1_nm = section.get("y1")
                thickness_nm = section.get("thickness_nm") if y1_nm is None else None
            outputs += region_statistic(
                **common, x1_nm=_value(args, section, "x1"), x2_nm=_value(args, section, "x2"),
                y1_nm=y1_nm, thickness_nm=thickness_nm,
                direction=_value(args, section, "direction"),
                k=_value(args, section, "k"), nbin=_value(args, section, "nbin"),
            )
        else:
            raise ValueError(f"未知分析类型: {action}")
    print("分析完成：")
    print("\n".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()
