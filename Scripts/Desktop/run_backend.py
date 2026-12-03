"""Subprocess bridge that calls the existing backend's Python API."""
from __future__ import annotations

import runpy
import json
import shutil
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import yaml
import h5py


def _run_new_workflow(settings: dict, config_path: Path, api: dict) -> Path:
    workflow = settings["workflow"]
    if workflow not in {"GPAOnly", "MergeOnly"}:
        raise ValueError(f"unsupported workflow: {workflow}")
    paths = api["_paths"](settings)
    if workflow == "GPAOnly" and len(paths) != 1:
        raise ValueError("GPAOnly requires exactly one image")
    if workflow == "MergeOnly" and len(paths) < 2:
        raise ValueError("MergeOnly requires at least two images")
    project_id = settings["project_id"]
    if not project_id or Path(project_id).name != project_id:
        raise ValueError("project_id must be a single folder name")
    results = api["result_path"](settings["output"]["root"], root_only=True)
    project_root = results / project_id / workflow
    project_root.mkdir(parents=True, exist_ok=True)
    final = (results / "HDF5" / workflow / f"{project_id}.h5" if workflow == "GPAOnly"
             else project_root / "TEM_merge" / "merged_tem.tif")
    overwrite = bool(settings["output"].get("overwrite_hdf5", False))
    if final.exists() and not overwrite:
        raise FileExistsError(f"result already exists: {final}")
    if workflow == "MergeOnly" and not overwrite:
        for name in ("merged_tem.png", "merge_tem_qc.json"):
            candidate = final.with_name(name)
            if candidate.exists():
                raise FileExistsError(f"result already exists: {candidate}")
    shutil.copy2(config_path, project_root / "config_used.yaml")
    manifest = project_root / "manifest.json"
    payload = {"project_id": project_id, "workflow": workflow,
               "run_id": datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"),
               "status": "RUNNING", "input_files": [str(path) for path in paths]}
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        if workflow == "MergeOnly":
            options = settings["merge_tem"]
            result = api["MergeTEM"](
                paths, project_root / "TEM_merge",
                axis={"x": "horizontal", "y": "vertical"}[options.get("axis", "x")],
                overlap_min_nm=float(options["overlap_min_nm"]),
                overlap_max_nm=float(options["overlap_max_nm"]),
                max_cross_shift_nm=float(options.get("max_cross_shift_nm", 5.0)),
                rotation_range_deg=float(options.get("rotation_range_deg", 0.0)),
                rotation_step_deg=float(options.get("rotation_step_deg", 0.5)),
                contrast_tolerance=float(options.get("contrast_tolerance", 0.05)),
                force_best_effort=bool(options.get("force_best_effort", False)),
                dx_nm=settings["input"].get("dx_nm"), dy_nm=settings["input"].get("dy_nm"),
            )
            final = Path(result["tiff"])
            payload["quality"] = result["status"]
            if result["status"] != "completed":
                print("拼接结果为 best_effort_unverified；请检查 TEM_merge/merge_tem_qc.json 与接缝。", flush=True)
        else:
            working_base = results / "HDF5" / "_working" / workflow / project_id
            working_base.mkdir(parents=True, exist_ok=True)
            working = Path(tempfile.mkdtemp(prefix=f"{payload['run_id']}-", dir=working_base))
            views = api["run_gpa_images"](
                paths, settings, project_root / "Individual", numerical_root=working)
            selected = {**settings["merge_gpa"], "axis": "x", "alignment": "auto",
                        "strain_vmin": settings["gpa"].get("strain_vmin", -0.015),
                        "strain_vmax": settings["gpa"].get("strain_vmax", 0.015)}
            # One input passes through merge_gpa solely to package the established
            # merge_<source>_<field> HDF5 schema; no placement or stitching occurs.
            final = api["merge_gpa"](
                views, selected, project_root / "GPA", final,
                overwrite=overwrite, workflow=workflow, numerical_root=working)
            if settings["output"].get("clean_intermediate_after_merge", True):
                with h5py.File(final, "r") as handle:
                    if not any(name.startswith("merge_") for name in handle):
                        raise ValueError(f"final HDF5 has no GPA fields: {final}")
                if not working.resolve().is_relative_to(working_base.resolve()):
                    raise ValueError(f"unsafe intermediate path: {working}")
                shutil.rmtree(working)
            analysis = settings.get("analysis", {})
            if analysis.get("enabled", False):
                api["analyze_file"](
                    final, source=analysis.get("source", "raw"),
                    component=analysis.get("component", "epsilon_xx"),
                    settings=analysis, output_root=results)
        payload.update(status="COMPLETED", result=str(final))
        return final
    except Exception as exc:
        payload.update(status="FAILED", error=str(exc))
        raise
    finally:
        manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    backend_root = Path(sys.argv[1]).resolve()
    config_path = Path(sys.argv[2]).resolve()
    entry = backend_root / "Scripts" / "Workflow" / "RunGPA.py"
    if not entry.is_file():
        print(f"GPATOOL_ERROR:后端入口不存在：{entry}", flush=True)
        return 2
    try:
        api = runpy.run_path(str(entry))
        settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        output = (api["run_project"](config_path) if settings["workflow"] in {"GPA1st", "Merge1st"}
                  else _run_new_workflow(settings, config_path, api))
    except Exception as exc:
        traceback.print_exc()
        print(f"GPATOOL_ERROR:{exc}", flush=True)
        return 1
    print(f"GPATOOL_RESULT:{output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
