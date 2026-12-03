"""Merge standard GPA outputs. Edit PROJECT below and run, or import run_merge."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from run import _project_config, legacy_main

ROOT = Path(__file__).resolve().parent
PROJECT = "5-20251219-etch-1100nm"


def run_merge(project: str = PROJECT) -> Path:
    _path, config = _project_config(project)
    workflow = config.get("workflow", "standard")
    output = ROOT / "Results" / project
    if workflow == "raw_top_aligned":
        from workflow_raw_top import _config, merge_and_analyze
        settings = _config(_path)
        settings["_runtime"] = {"run_dir": str(output)}
        merge_and_analyze(settings, skip_analysis=True)
        return output / "merge"
    if workflow == "raw_vertical_stack":
        import workflow_raw_vertical as vertical
        settings = vertical._load_yaml(_path)
        vertical.RESULTS_DIR = output
        vertical.VIEWS_DIR = output / "views"
        vertical.STITCHED_DIR = output / "merge"
        views = {label: vertical.VIEWS_DIR / label for label in ("bottom", "mid", "top")}
        merged = vertical._stack_vertical(views, settings)
        vertical._render_stitched_pngs(merged, vertical._raw_only_config(settings).output.png_max_pixels)
        return output / "merge"
    if workflow != "standard":
        raise ValueError(f"unsupported workflow: {workflow}")
    work_root = output / "_work"
    if not (work_root / project).is_dir():
        raise FileNotFoundError(f"run GPA first: {work_root / project}")
    if legacy_main(["merge", project, "--output-root", str(work_root), "--export", "both"]) != 0:
        raise RuntimeError(f"merge failed for {project}")
    work = work_root / project
    views = output / "views"
    views.mkdir(exist_ok=True)
    for item in work.iterdir():
        destination = output / "merge" if item.name == "Merge" else views / item.name
        if destination.exists():
            raise FileExistsError(destination)
        shutil.move(str(item), str(destination))
    shutil.rmtree(work_root)
    manifest = output / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["status"] = "COMPLETED"
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output / "merge"


if __name__ == "__main__":
    print(run_merge())
