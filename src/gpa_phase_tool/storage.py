from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


H5_FILENAME = "data.h5"
H5_COMPRESSION = "gzip"
H5_COMPRESSION_LEVEL = 4


def write_h5_values(path: str | Path, values: dict[str, Any], *, mode: str = "a") -> list[str]:
    """Write named values to one compressed HDF5 file and return dataset names."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    datasets: list[str] = []
    with h5py.File(target, mode) as handle:
        handle.attrs["format"] = "gpa_phase_tool_category_data"
        handle.attrs["compression"] = f"{H5_COMPRESSION}-{H5_COMPRESSION_LEVEL}"
        for name, value in values.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                handle.attrs[name] = value
                continue
            if isinstance(value, dict):
                handle.attrs[name] = json.dumps(value, ensure_ascii=False, default=str)
                continue
            if isinstance(value, (list, tuple)):
                attribute = np.asarray(value)
                if attribute.dtype.kind not in {"U", "O"}:
                    handle.attrs[name] = attribute
                else:
                    handle.attrs[name] = json.dumps(value, ensure_ascii=False, default=str)
                continue
            array = np.asarray(value)
            if array.dtype.kind in {"U", "O"}:
                handle.attrs[name] = str(value)
                continue
            if name in handle:
                del handle[name]
            options = {}
            if array.ndim > 0 and array.size > 0:
                options = {
                    "compression": H5_COMPRESSION,
                    "compression_opts": H5_COMPRESSION_LEVEL,
                    "shuffle": True,
                }
            handle.create_dataset(name, data=array, **options)
            datasets.append(name)
    return datasets


def read_h5_array(path: str | Path, dataset: str, *, dtype: np.dtype | type | None = None) -> np.ndarray:
    """Read one named dataset without extracting any other arrays from the file."""
    with h5py.File(path, "r") as handle:
        if dataset not in handle:
            raise KeyError(f"dataset {dataset!r} not found in {path}")
        array = handle[dataset][...]
    return np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
