"""Validate destinations used by the project's formal execution entries."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = (PROJECT_ROOT / "Results").resolve()


def result_path(value: str | Path, *, root_only: bool = False) -> Path:
    path = Path(value)
    path = (PROJECT_ROOT / path).resolve()
    if (root_only and path != RESULTS_ROOT) or not path.is_relative_to(RESULTS_ROOT):
        raise ValueError(f"结果位置必须{'是' if root_only else '位于'}项目 Results 目录：{RESULTS_ROOT}；收到：{path}")
    return path
