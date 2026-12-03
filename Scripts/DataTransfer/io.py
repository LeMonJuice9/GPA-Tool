"""统一数值/图像读写接口；算法模块仍通过 core.io_dm 使用相同实现。"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "GPA"))
from core.io_dm import read_image, scan_images, read_dm3


def list_hdf5(root: str | Path) -> list[Path]:
    path = Path(root)
    return sorted(path.glob("*.h5")) if path.is_dir() else [path]


def hdf5_fields(path: str | Path) -> list[str]:
    with h5py.File(path, "r") as handle:
        return sorted(name for name, obj in handle.items() if isinstance(obj, h5py.Dataset))
