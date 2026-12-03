"""批量总入口。默认只读 docs/gpa_configs/config.yaml；换材料可修改 CONFIG_PATH。

也可在 Python 中调用 run_project("docs/gpa_configs/Si.yaml")。两条工作流
run_gpa_first / run_merge_first 使用同一份配置，不从脚本顶部取额外参数。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 本入口及后续导入的项目模块不生成 __pycache__。

import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import h5py
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts"))
from result_paths import result_path
from GPA.GPA import run_gpa_images
from MergeTEM.MergeTEM import MergeTEM
from Merge.MergeGPA import merge_gpa
from DataAnalysis.Statistics import analyze_file

CONFIG_PATH = ROOT / "docs" / "gpa_configs" / "config.yaml"
SUPPORTED = {".dm3", ".png", ".jpg", ".jpeg", ".npy", ".tif", ".tiff"}


def _paths(config: dict) -> list[Path]:
    root = ROOT / config["input"]["folder"]
    names = config["input"]["files"]
    paths = [root / name for name in names]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"input image missing under {root}: {names}")
    if len({path.suffix.lower() for path in paths}) != 1 or paths[0].suffix.lower() not in SUPPORTED:
        raise ValueError("one project requires one supported input type; keep extensions explicit")
    if paths[0].suffix.lower() != ".dm3":
        for key in ("dx_nm", "dy_nm"):
            if not config["input"].get(key) or float(config["input"][key]) <= 0:
                raise ValueError(f"{key} must be positive for non-DM3 input")
    return paths


def _h5(config: dict) -> Path:
    return result_path(config.get("output", {}).get("root", "Results"), root_only=True) / "HDF5" / config["workflow"] / f"{config['project_id']}.h5"


def run_gpa_first(config: dict, paths: list[Path], project_root: Path, working_root: Path) -> Path:
    views = run_gpa_images(paths, config, project_root / "Individual", numerical_root=working_root)
    merge_options = {**config.get("merge_gpa", {}),
                     "strain_vmin": config["gpa"].get("strain_vmin", -0.015),
                     "strain_vmax": config["gpa"].get("strain_vmax", 0.015)}
    return merge_gpa(views, merge_options, project_root / "GPA_merge", _h5(config),
                     overwrite=bool(config.get("output", {}).get("overwrite_hdf5", False)),
                     numerical_root=working_root)


def run_merge_first(config: dict, paths: list[Path], project_root: Path, working_root: Path) -> Path:
    if config["gpa"].get("self_corrected", False):
        raise ValueError("self_corrected requires separate views and is invalid for Merge1st")
    options = config.get("merge_tem", {})
    tem_folder = project_root / "TEM_merge"
    result = MergeTEM(
        paths, tem_folder, axis={"x": "horizontal", "y": "vertical"}[options.get("axis", "x")],
        overlap_min_nm=float(options.get("overlap_min_nm", 0.5)),
        overlap_max_nm=float(options.get("overlap_max_nm", 19.0)),
        max_cross_shift_nm=float(options.get("max_cross_shift_nm", 5.0)),
        rotation_range_deg=float(options.get("rotation_range_deg", 0.0)),
        rotation_step_deg=float(options.get("rotation_step_deg", 0.5)),
        contrast_tolerance=float(options.get("contrast_tolerance", 0.05)),
        force_best_effort=bool(options.get("force_best_effort", False)),
        dx_nm=config["input"].get("dx_nm"), dy_nm=config["input"].get("dy_nm"),
    )
    # The stitched TIFF is re-read by the generic image loader; pass the
    # calibrated scale returned by MergeTEM, not another sample's config scale.
    gpa_config = {**config, "input": {**config["input"],
                                      "dx_nm": result["dx_nm"], "dy_nm": result["dy_nm"]}}
    view = run_gpa_images([Path(result["tiff"])], gpa_config, tem_folder,
                          numerical_root=working_root)[0]
    selected = config.get("merge_gpa", {})
    fields = selected.get("fields", ["epsilon_xx", "epsilon_yy", "epsilon_xy", "rotation_xy"])
    sources = selected.get("sources", ["raw"])
    return merge_gpa([view], {"axis": "x", "alignment": "auto", "fields": fields,
                              "sources": sources, "export_png": False,
                              "strain_vmin": config["gpa"].get("strain_vmin", -0.015),
                              "strain_vmax": config["gpa"].get("strain_vmax", 0.015)},
                     tem_folder, _h5(config), workflow="Merge1st",
                     overwrite=bool(config.get("output", {}).get("overwrite_hdf5", False)),
                     numerical_root=working_root)


def run_project(config_path: str | Path = CONFIG_PATH) -> Path:
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["workflow"] not in {"GPA1st", "Merge1st"}:
        raise ValueError("workflow must be GPA1st or Merge1st")
    if not config.get("project_id") or Path(config["project_id"]).name != config["project_id"]:
        raise ValueError("project_id must be a single folder name")
    paths = _paths(config)
    h5 = _h5(config)
    if h5.exists() and not config.get("output", {}).get("overwrite_hdf5", False):
        raise FileExistsError(f"final HDF5 exists: {h5}")
    h5_root = h5.parent.parent
    for workflow in ("GPA1st", "Merge1st"):
        (h5_root / workflow).mkdir(parents=True, exist_ok=True)
    project_root = result_path(config.get("output", {}).get("root", "Results"), root_only=True) / config["project_id"]
    project_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, project_root / "config_used.yaml")
    manifest = project_root / "manifest.json"
    payload = {"project_id": config["project_id"], "workflow": config["workflow"],
               "run_id": datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"),
               "status": "RUNNING", "input_files": [str(path) for path in paths]}
    working_base = h5_root / "_working" / config["workflow"] / config["project_id"]
    working_base.mkdir(parents=True, exist_ok=True)
    working_root = Path(tempfile.mkdtemp(prefix=f"{payload['run_id']}-", dir=working_base))
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        output = (run_gpa_first(config, paths, project_root, working_root) if config["workflow"] == "GPA1st"
                  else run_merge_first(config, paths, project_root, working_root))
        if config.get("output", {}).get("clean_intermediate_after_merge", True):
            with h5py.File(output, "r") as handle:
                if not any(name.startswith("merge_") for name in handle):
                    raise ValueError(f"final HDF5 has no merged fields: {output}")
            if not working_root.resolve().is_relative_to(working_base.resolve()):
                raise ValueError(f"unsafe intermediate path: {working_root}")
            shutil.rmtree(working_root)
        if config.get("analysis", {}).get("enabled", False):
            analysis = config["analysis"]
            analyze_file(output, source=analysis.get("source", "raw"),
                         component=analysis.get("component", "epsilon_xx"),
                         settings=analysis, output_root=project_root.parent)
        payload.update(status="COMPLETED", hdf5=str(output))
        return output
    except Exception as exc:
        payload.update(status="FAILED", error=str(exc))
        raise
    finally:
        manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> Path:
    """Run the CONFIG_PATH selected at the top of this file."""
    return run_project(CONFIG_PATH)


if __name__ == "__main__":
    print(main())
