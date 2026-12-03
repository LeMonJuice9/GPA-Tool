"""One-time, same-volume migration to the unified Data/ and Results/ layout."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_id(path: Path, suffix: str = "legacy") -> str:
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{suffix}"


def rename_case(source: Path, target_name: str) -> Path:
    target = source.with_name(target_name)
    if target.exists():
        return target
    # Windows does not reliably perform case-only directory renames.
    temporary = source.with_name(f"__migration_{source.name}__")
    source.rename(temporary)
    temporary.rename(target)
    return target


def move(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"migration destination already exists: {target}")
    shutil.move(str(source), str(target))


def write_manifest(run: Path, project: str, sources: list[str], workflow: str, recorded_run_id: str) -> None:
    payload = {
        "status": "MIGRATED",
        "project_id": project,
        "run_id": recorded_run_id,
        "workflow": workflow,
        "migrated_at": datetime.now().astimezone().isoformat(),
        "source_locations": sources,
        "note": "Historical output rearranged without recalculation.",
    }
    (run / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def migrate_generic_project(project_root: Path) -> Path:
    project = project_root.name
    run = project_root
    recorded_run_id = run_id(project_root)
    views = run / "views"
    merge = run / "merge"
    for item in list(project_root.iterdir()):
        if item.name in {"manifest.json", "active_run.json"}:
            continue
        if item.name == "Merge":
            move(item, merge / "direct")
        elif item.name == "MergeDisplacement":
            move(item, merge / "displacement")
        else:
            move(item, views / item.name)
    write_manifest(run, project, [str(project_root)], "legacy_standard", recorded_run_id)
    return run


def migrate_sige(results_root: Path, source: Path) -> Path:
    project = "SiGe-Center-20261026"
    project_root = results_root / project
    recorded_run_id = run_id(source, "raw-vertical-stack")
    run = project_root
    run.mkdir(parents=True, exist_ok=True)
    mapping = {"views": "views", "stitched": "merge", "data_analysis": "analysis", "stage_state": "qc"}
    for name, destination in mapping.items():
        item = source / name
        if item.exists():
            move(item, run / destination)
    write_manifest(run, project, [str(source)], "raw_vertical_stack", recorded_run_id)
    return run


def migrate_tsv(results_root: Path, discard_invalid_standard: bool) -> Path:
    project = "TSV Last-20260928"
    project_root = results_root / project
    invalid = project_root / "GPAStandard"
    if invalid.exists():
        if not discard_invalid_standard:
            raise RuntimeError("GPAStandard is known-invalid; rerun with --discard-invalid-standard to remove it")
        shutil.rmtree(invalid)
    source = project_root / "GPARawTopAligned"
    if not source.exists():
        raise FileNotFoundError(f"missing current TSV raw result: {source}")
    recorded_run_id = run_id(source, "raw-top-aligned")
    run = project_root
    run.mkdir(parents=True, exist_ok=True)
    image_root = source / project
    if image_root.exists():
        for item in list(image_root.iterdir()):
            if item.name == "Merge":
                move(item, run / "merge")
            else:
                move(item, run / "views" / item.name)
        image_root.rmdir()
    if (source / "data_analysis").exists():
        move(source / "data_analysis", run / "analysis")
    if any(source.iterdir()):
        move(source, run / "legacy_metadata")
    else:
        source.rmdir()
    write_manifest(run, project, [str(source)], "raw_top_aligned", recorded_run_id)
    return run


def move_analysis_artifacts(results_root: Path, analysis_root: Path, rawdata_root: Path) -> None:
    for folder in sorted(analysis_root.iterdir()) if analysis_root.exists() else []:
        if not folder.is_dir():
            continue
        project_root = results_root / folder.name
        if not project_root.exists():
            continue
        target = project_root / "analysis" / "legacy"
        move(folder, target)

    for h5 in sorted(rawdata_root.glob("*.h5")) if rawdata_root.exists() else []:
        project = h5.stem
        if project == "TSV Last-20260928_merged_raw_top_aligned":
            project = "TSV Last-20260928"
        project_root = results_root / project
        if not project_root.exists():
            continue
        merge = project_root / "merge"
        target = merge / "merged_from_data_analysis.h5"
        # The TSV HDF5 is an exact duplicate made by shutil.copy2; discard only
        # after a SHA-256 equality check.
        if project == "TSV Last-20260928":
            existing = next(merge.glob("*.h5"), None)
            if existing and existing.stat().st_size == h5.stat().st_size:
                import hashlib
                def digest(path: Path) -> str:
                    hasher = hashlib.sha256()
                    with path.open("rb") as handle:
                        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                            hasher.update(block)
                    return hasher.hexdigest()
                if digest(existing) == digest(h5):
                    h5.unlink()
                    continue
        move(h5, target)


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate GPA workspace to unified project layout")
    parser.add_argument("--discard-invalid-standard", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data"
    results = ROOT / "results"
    data_root = rename_case(data, "Data") if data.exists() else ROOT / "Data"
    results_root = rename_case(results, "Results") if results.exists() else ROOT / "Results"
    results_root.mkdir(exist_ok=True)

    shared = results_root / "_shared"
    for name in ("_mplconfig", "reference"):
        source = results_root / name
        if source.exists():
            move(source, shared / name)

    tsv_root = results_root / "TSV Last-20260928"
    if tsv_root.exists():
        migrate_tsv(results_root, args.discard_invalid_standard)

    sige_source = ROOT / "SiGe" / "results"
    if sige_source.exists():
        migrate_sige(results_root, sige_source)

    for project_root in sorted(results_root.iterdir()):
        if not project_root.is_dir() or project_root.name.startswith("_"):
            continue
        if (project_root / "manifest.json").exists():
            continue
        if project_root.name in {"TSV Last-20260928", "SiGe-Center-20261026"}:
            continue
        migrate_generic_project(project_root)

    move_analysis_artifacts(results_root, ROOT / "DataAnalysis" / "result", ROOT / "DataAnalysis" / "rawdata")
    print(f"Data root: {data_root}")
    print(f"Results root: {results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
