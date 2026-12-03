"""Move single-run Results content directly into each project directory.

Use --check to validate all moves without changing files. The move is on the
same volume, checks every destination for collisions, and removes only empty
legacy containers and their obsolete active_run.json pointers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "Results"


def inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def plan() -> list[tuple[Path, Path, Path | None]]:
    root = RESULTS.resolve()
    planned: list[tuple[Path, Path, Path | None]] = []
    for project in sorted(root.iterdir()):
        if not project.is_dir() or project.name.startswith("_"):
            continue
        pointer = project / "active_run.json"
        runs = project / "runs"
        if runs.is_dir():
            run_dirs = [item for item in runs.iterdir() if item.is_dir()]
            if len(run_dirs) != 1:
                raise RuntimeError(f"Expected exactly one run in {project}, found {len(run_dirs)}")
            source = run_dirs[0]
            expected = json.loads(pointer.read_text(encoding="utf-8"))["run_id"]
            if source.name != expected:
                raise RuntimeError(f"active_run.json mismatch: {project}")
            manifest = source / "manifest.json"
            if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("run_id") != expected:
                raise RuntimeError(f"manifest run ID mismatch: {project}")
            container = runs
        elif project.name == "window-exx-comparison" and pointer.is_file():
            expected = json.loads(pointer.read_text(encoding="utf-8"))["run_id"]
            source = project / expected
            if not source.is_dir():
                raise RuntimeError(f"comparison output directory missing: {source}")
            container = None
        else:
            continue
        if not all(inside(path, root) for path in (project, source, pointer)):
            raise RuntimeError(f"Path outside Results: {project}")
        children = list(source.iterdir())
        if not children:
            raise RuntimeError(f"Empty source directory: {source}")
        for child in children:
            target = project / child.name
            if not inside(child, root) or not inside(target, root):
                raise RuntimeError(f"Path outside Results: {child}")
            if target.exists():
                raise FileExistsError(f"Destination exists: {target}")
        planned.append((source, project, container))
    return planned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate without moving")
    args = parser.parse_args()
    planned = plan()
    for source, project, _container in planned:
        print(f"{source} -> {project} ({len(list(source.iterdir()))} entries)")
    if args.check:
        print(f"Validated {len(planned)} project moves")
        return
    for source, project, container in planned:
        for child in list(source.iterdir()):
            child.rename(project / child.name)
        source.rmdir()
        if container is not None:
            container.rmdir()
        (project / "active_run.json").unlink()
        if project.name == "window-exx-comparison":
            (project / "manifest.json").write_text(
                json.dumps({"project_id": project.name, "run_id": source.name,
                            "status": "COMPLETED", "workflow": "window_exx_comparison"},
                           ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Flattened {len(planned)} project outputs")


if __name__ == "__main__":
    main()
