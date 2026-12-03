"""Average a rectangular HDF5 strain region along x or y.

Pass reader, output_root, sample_name, source/component, x/y bounds in nm,
and average_direction; return TXT and PNG paths.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .reader import H5StrainReader
from .common import Direction, _output_folder, _save_profile, _plot_profile

def line_scan(
    reader: H5StrainReader,
    output_root: str | Path,
    sample_name: str,
    *,
    source: str = "system_corrected",
    component: str = "epsilon_xx",
    x1_nm: float,
    x2_nm: float,
    y1_nm: float,
    y2_nm: float,
    average_direction: Direction = "y",
) -> list[Path]:
    info, region = reader.read_region(
        source=source, component=component, x1_nm=x1_nm, x2_nm=x2_nm, y1_nm=y1_nm, y2_nm=y2_nm
    )
    if average_direction == "y":
        coordinate, strain, axis_name = region.x_nm, np.nanmean(region.values, axis=0), "x"
    elif average_direction == "x":
        coordinate, strain, axis_name = region.y_nm, np.nanmean(region.values, axis=1), "y"
    else:
        raise ValueError("average_direction 只能是 x 或 y")
    prefix = f"LineScan_{info.source}_{info.component}_avg-{average_direction}"
    folder = _output_folder(output_root, sample_name)
    txt, png = folder / f"{prefix}.txt", folder / f"{prefix}.png"
    _save_profile(txt, coordinate, strain)
    _plot_profile(png, coordinate, strain, axis_name, prefix)
    return [txt, png]
