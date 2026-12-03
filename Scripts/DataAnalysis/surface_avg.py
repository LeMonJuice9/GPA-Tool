"""Average strain across the band immediately below interface_y_nm.

Pass reader, output_root, sample_name, source/component, x bounds in nm and
thickness_nm; return x-profile TXT and PNG paths.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .reader import H5StrainReader
from .common import _output_folder, _save_profile, _plot_profile

def surface_avg(
    reader: H5StrainReader,
    output_root: str | Path,
    sample_name: str,
    *,
    source: str = "system_corrected",
    component: str = "epsilon_xx",
    x1_nm: float,
    x2_nm: float,
    thickness_nm: float,
) -> list[Path]:
    if not np.isfinite(thickness_nm) or thickness_nm <= 0:
        raise ValueError("SurfaceAvg 的 thickness_nm 必须为正数")
    info = reader.field_info(source, component)
    if info.interface_y_nm is None:
        raise ValueError("HDF5 中缺少 interface_y_nm，无法执行 SurfaceAvg")
    y1_nm = info.interface_y_nm - thickness_nm
    _, region = reader.read_region(
        source=source,
        component=component,
        x1_nm=x1_nm,
        x2_nm=x2_nm,
        y1_nm=y1_nm,
        y2_nm=info.interface_y_nm,
    )
    strain = np.nanmean(region.values, axis=0)
    prefix = f"SurfaceAvg_{info.source}_{info.component}_t-{thickness_nm:g}nm"
    folder = _output_folder(output_root, sample_name)
    txt, png = folder / f"{prefix}.txt", folder / f"{prefix}.png"
    _save_profile(txt, region.x_nm, strain)
    _plot_profile(
        png,
        region.x_nm,
        strain,
        "x",
        f"{prefix} (interface={info.interface_y_nm:.6g} nm)",
    )
    return [txt, png]
