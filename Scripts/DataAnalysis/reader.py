"""Read 2-D strain fields from final HDF5 using physical nm coordinates.

H5StrainReader(path) accepts a final .h5 path; read_region accepts source,
component and x/y bounds in nm. Physical +y points upward.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np

SOURCE_ALIASES = {
    "systemcorrected": "system_corrected",
    "system-corrected": "system_corrected",
    "system_corrected": "system_corrected",
    "raw": "raw",
    "selfcorrected": "self_corrected",
    "self_corrected": "self_corrected",
    "relative": "relative_detrended",
    "relative_detrended": "relative_detrended",
}

@dataclass(frozen=True)
class FieldInfo:
    dataset: str
    source: str
    component: str
    shape: tuple[int, int]
    dx_nm: float
    dy_nm: float
    extent_nm: tuple[float, float, float, float]
    interface_y_nm: float | None


@dataclass(frozen=True)
class Region:
    values: np.ndarray
    x_nm: np.ndarray
    y_nm: np.ndarray


class H5StrainReader:
    """按物理 nm 坐标从 HDF5 中仅读取所需矩形区域。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"HDF5 文件不存在: {self.path}")

    def available_fields(self) -> list[str]:
        with h5py.File(self.path, "r") as handle:
            return sorted(
                name for name, obj in handle.items()
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and "epsilon_" in name
            )

    def field_info(self, source: str = "system_corrected", component: str = "epsilon_xx") -> FieldInfo:
        normalized = SOURCE_ALIASES.get(source.lower().replace(" ", ""), source.lower())
        component = component.lower()
        with h5py.File(self.path, "r") as handle:
            fields = self.available_fields()
            exact = [
                f"merge_{normalized}_{component}",
                f"strain_{normalized}_{component}",
                f"merged_{component}" if normalized == "system_corrected" else "",
            ]
            dataset = next((name for name in exact if name and name in handle), None)
            if dataset is None:
                matches = [name for name in fields if normalized in name and name.endswith(component)]
                if len(matches) != 1:
                    raise KeyError(
                        f"无法唯一确定应变场 source={source!r}, component={component!r}; "
                        f"可用数据集: {fields}"
                    )
                dataset = matches[0]
            obj = handle[dataset]
            ny, nx = obj.shape
            dx = float(handle.attrs.get("dx_nm", obj.attrs.get("dx_nm", np.nan)))
            dy = float(handle.attrs.get("dy_nm", obj.attrs.get("dy_nm", np.nan)))
            if not np.isfinite(dx) or dx <= 0 or not np.isfinite(dy) or dy <= 0:
                raise ValueError("HDF5 缺少有效的 dx_nm/dy_nm 属性")
            raw_extent = handle.attrs.get("extent_nm", obj.attrs.get("extent_nm"))
            if raw_extent is None:
                extent = (0.0, nx * dx, 0.0, ny * dy)
            else:
                extent = tuple(float(value) for value in raw_extent)
                if len(extent) != 4:
                    raise ValueError("extent_nm 必须为 [x_min, x_max, y_min, y_max]")
            interface = handle.attrs.get(
                "interface_y_nm", handle.attrs.get("amorphous_crystal_interface_y_nm", None)
            )
            interface_y = float(interface) if interface is not None else None
            return FieldInfo(dataset, normalized, component, (ny, nx), dx, dy, extent, interface_y)

    @staticmethod
    def _axes(info: FieldInfo) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = info.shape
        x0, _x1, _y0, y1 = info.extent_nm
        # 与 GPA 合并代码一致：x 从 0 递增，数组 row 向下而物理 y 向上。
        x = x0 + np.arange(nx, dtype=np.float64) * info.dx_nm
        y = y1 - 0.5 * info.dy_nm - np.arange(ny, dtype=np.float64) * info.dy_nm
        return x, y

    def coordinate_bounds(
        self,
        source: str = "system_corrected",
        component: str = "epsilon_xx",
    ) -> tuple[float, float, float, float]:
        """返回数据像素中心的 (x_min, x_max, y_min, y_max)，单位 nm。"""
        info = self.field_info(source, component)
        x, y = self._axes(info)
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())

    def read_region(
        self,
        *,
        source: str = "system_corrected",
        component: str = "epsilon_xx",
        x1_nm: float,
        x2_nm: float,
        y1_nm: float,
        y2_nm: float,
    ) -> tuple[FieldInfo, Region]:
        info = self.field_info(source, component)
        if x1_nm > x2_nm or y1_nm > y2_nm:
            raise ValueError("区域边界必须满足 x1 <= x2 且 y1 <= y2")
        x, y = self._axes(info)
        x_idx = np.flatnonzero((x >= x1_nm) & (x <= x2_nm))
        y_idx = np.flatnonzero((y >= y1_nm) & (y <= y2_nm))
        if x_idx.size == 0 or y_idx.size == 0:
            raise ValueError(
                f"请求区域不含像素；数据范围 x=[{x.min():.6g}, {x.max():.6g}] nm, "
                f"y=[{y.min():.6g}, {y.max():.6g}] nm"
            )
        row_slice = slice(int(y_idx[0]), int(y_idx[-1]) + 1)
        col_slice = slice(int(x_idx[0]), int(x_idx[-1]) + 1)
        with h5py.File(self.path, "r") as handle:
            values = np.asarray(handle[info.dataset][row_slice, col_slice], dtype=np.float64)
        return info, Region(values, x[col_slice], y[row_slice])
