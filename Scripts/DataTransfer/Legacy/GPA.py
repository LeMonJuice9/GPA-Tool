"""Standard GPA stage. Edit PROJECT below and run this file, or import run_gpa."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from run import _project_config, _start_run, legacy_main

PROJECT = "5-20251219-etch-1100nm"


def run_gpa(project: str = PROJECT, *, run_id: str | None = None) -> Path:
    config_path, config = _project_config(project)
    workflow = config.get("workflow", "standard")
    output = _start_run(project, config_path, config, run_id)
    if workflow == "raw_top_aligned":
        from workflow_raw_top import _config, _inputs, _run_view
        settings = _config(config_path)
        settings["_runtime"] = {"run_dir": str(output)}
        for source in _inputs(settings):
            _run_view(settings, source)
        return output
    if workflow == "raw_vertical_stack":
        from workflow_raw_vertical import _load_yaml, _raw_only_config, _process_views
        import workflow_raw_vertical as vertical
        vertical.RESULTS_DIR = output
        vertical.VIEWS_DIR = output / "views"
        vertical.WORKING_DIR = output / "qc"
        settings = _load_yaml(config_path)
        _process_views(settings, _raw_only_config(settings))
        return output
    if workflow != "standard":
        raise ValueError(f"unsupported workflow: {workflow}")
    options = config.get("standard", {})
    arguments = ["full", project, "--data-root", str(Path(config["input_dir"]).parent),
                 "--reference-dir", str(config.get("reference_dir", "Data/reference")),
                 "--output-root", str(output / "_work"), "--export", str(options.get("export", "both"))]
    for key, flag in (("dx_nm", "--dx-nm"), ("dy_nm", "--dy-nm")):
        if key in options:
            arguments += [flag, str(options[key])]
    if legacy_main(arguments) != 0:
        raise RuntimeError(f"GPA stage failed for {project}; inspect {output / '_work'}")
    return output


if __name__ == "__main__":
    print(run_gpa())
