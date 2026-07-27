"""批量运行 DataAnalysis；参数由 batch_config.yaml 或命令行选择。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

import yaml

from data_analysis import H5StrainReader, line_scan, region_statistic, surface_avg


ROOT = Path(__file__).resolve().parent
MODES = ("surface_avg", "region_statistic", "line_scan")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量分析 rawdata 中的 HDF5 应变文件")
    parser.add_argument("--config", type=Path, default=ROOT / "batch_config.yaml")
    parser.add_argument("--modes", nargs="+", choices=MODES, help="覆盖配置中的处理模式")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--files", nargs="+", help="只处理指定文件名或不含 .h5 的文件名")
    group.add_argument("--all-files", action="store_true", help="处理 rawdata 中全部 .h5")
    parser.add_argument("--dry-run", action="store_true", help="只显示任务，不执行")
    return parser


def _resolve_path(config_path: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def _select_files(input_dir: Path, selection: str | list[str]) -> list[Path]:
    available = {path.name: path for path in sorted(input_dir.glob("*.h5"))}
    if selection == "all":
        return list(available.values())
    if not isinstance(selection, list) or not selection:
        raise ValueError("files 必须为 all 或非空文件名列表")
    selected: list[Path] = []
    for requested in selection:
        name = Path(requested).name
        if not name.lower().endswith(".h5"):
            name += ".h5"
        if name not in available:
            raise FileNotFoundError(f"rawdata 中不存在 {name}")
        selected.append(available[name])
    return selected


def _x_range(
    reader: H5StrainReader,
    source: str,
    component: str,
    value: str | list[float],
) -> tuple[float, float]:
    if value == "full":
        x_min, x_max, _y_min, _y_max = reader.coordinate_bounds(source, component)
        return x_min, x_max
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("x_range 必须为 full 或 [x1, x2]")
    return float(value[0]), float(value[1])


def main() -> int:
    args = _parser().parse_args()
    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    input_dir = _resolve_path(config_path, cfg.get("input_dir", "rawdata"))
    output_root = _resolve_path(config_path, cfg.get("output_root", "result"))
    selection: str | list[str]
    if args.all_files:
        selection = "all"
    elif args.files:
        selection = args.files
    else:
        selection = cfg.get("files", "all")
    files = _select_files(input_dir, selection)
    modes = args.modes or cfg.get("modes", ["surface_avg", "region_statistic"])
    invalid = [mode for mode in modes if mode not in MODES]
    if invalid:
        raise ValueError(f"不支持的处理模式: {invalid}")

    source = cfg.get("source", "system_corrected")
    component = cfg.get("component", "epsilon_xx")
    print(f"输入目录: {input_dir}")
    print(f"文件数量: {len(files)}")
    print(f"处理模式: {', '.join(modes)}")
    for path in files:
        print(f"  - {path.name}")
    if args.dry_run:
        return 0

    started = datetime.now(timezone.utc)
    records: list[dict[str, object]] = []
    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] {path.name}")
        record: dict[str, object] = {"file": path.name, "sample": path.stem, "status": "completed", "outputs": []}
        try:
            reader = H5StrainReader(path)
            common = {
                "reader": reader,
                "output_root": output_root,
                "sample_name": path.stem,
                "source": source,
                "component": component,
            }
            outputs: list[Path] = []
            for mode in modes:
                section = cfg[mode]
                x1, x2 = _x_range(reader, source, component, section.get("x_range", "full"))
                if mode == "surface_avg":
                    outputs += surface_avg(
                        **common,
                        x1_nm=x1,
                        x2_nm=x2,
                        thickness_nm=float(section["thickness_nm"]),
                    )
                elif mode == "region_statistic":
                    outputs += region_statistic(
                        **common,
                        x1_nm=x1,
                        x2_nm=x2,
                        y1_nm=section.get("y1_nm"),
                        thickness_nm=section.get("thickness_nm"),
                        direction=section.get("direction", "x"),
                        k=int(section.get("k", 100)),
                        nbin=int(section.get("nbin", 800)),
                    )
                else:
                    outputs += line_scan(
                        **common,
                        x1_nm=x1,
                        x2_nm=x2,
                        y1_nm=float(section["y1_nm"]),
                        y2_nm=float(section["y2_nm"]),
                        average_direction=section.get("average_direction", "y"),
                    )
            record["outputs"] = [str(item) for item in outputs]
            print(f"  完成，生成 {len(outputs)} 个文件")
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            record["traceback"] = traceback.format_exc()
            print(f"  失败: {exc}")
        records.append(record)

    summary = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_root": str(output_root),
        "source": source,
        "component": component,
        "modes": modes,
        "records": records,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = sum(record["status"] == "failed" for record in records)
    print(f"批处理完成: 成功 {len(records) - failed}，失败 {failed}")
    print(f"汇总: {summary_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
