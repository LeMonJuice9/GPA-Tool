"""Persistent, workflow-aware science controls; imported YAML remains the data source."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from .science_config import parse_science_yaml


def _with_defaults(defaults: dict, values: dict) -> dict:
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(defaults.get(key), dict):
            _with_defaults(defaults[key], value)
        else:
            defaults[key] = deepcopy(value)
    return defaults


def blank_config(workflow: str) -> dict:
    """Generic model defaults; reciprocal vectors are intentionally unset."""
    data = {
        "project_id": "", "workflow": workflow,
        "input": {"folder": "", "files": [], "dx_nm": None, "dy_nm": None},
        "gpa": {
            "g_vectors": {"a_inv_nm": None, "b_inv_nm": None, "gamma_deg": 90,
                          "theta_deg": 0, "mask_center_mode": "peak",
                          "reference_mode": "expected", "refine_peak": True,
                          "search_radius_inv_nm": 0.35},
            "mask": {"spatial_resolution_fwhm_nm": 2.0, "truncate_sigma": 3.0},
            "phase": {"amplitude_threshold_relative": 0.15,
                      "apply_valid_mask_to_unwrapped": False},
            "interface": {"enabled": False, "x_min_nm": 0.0, "x_max_nm": 1.0,
                          "min_column_valid_fraction": 0.1},
            "reference_dir": "Data/reference",
            "png_max_pixels": 4_000_000, "strain_vmin": -0.015, "strain_vmax": 0.015,
        },
        "merge_tem": {"axis": "x", "overlap_min_nm": 0.5, "overlap_max_nm": 19.0,
                      "max_cross_shift_nm": 5.0, "rotation_range_deg": 0.0,
                      "rotation_step_deg": 0.5, "contrast_tolerance": 0.05,
                      "force_best_effort": False},
        "merge_gpa": {"axis": "x", "alignment": "auto", "sources": ["raw"],
                      "fields": ["ux_nm", "uy_nm", "epsilon_xx", "epsilon_yy",
                                 "epsilon_xy", "rotation_xy"], "export_png": True},
        "analysis": {"enabled": False, "methods": ["line_scan"], "source": "raw",
                     "component": "epsilon_xx", "thickness_nm": 5.0,
                     "region_direction": "x", "region_count": 100,
                     "histogram_bins": 800, "window_width_nm": 5.0,
                     "window_step_nm": 2.0, "criteria_gaussian_sigma_max": 0.01},
        "output": {"root": "Results", "overwrite_hdf5": False,
                   "clean_intermediate_after_merge": True},
    }
    if workflow == "MergeOnly":
        for key in ("gpa", "merge_gpa", "analysis"):
            data.pop(key)
    elif workflow == "GPAOnly":
        data.pop("merge_tem")
    return data


class ScienceForm(QWidget):
    changed = Signal()

    def __init__(self, workflow: str, parent=None) -> None:
        super().__init__(parent)
        self.workflow = workflow
        self.source: str | None = None
        self._data = blank_config(workflow)
        self.controls: dict[tuple[str, ...], QWidget] = {}
        self.groups: dict[str, QGroupBox] = {}
        layout = QVBoxLayout(self)
        title = QLabel("科学参数")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.source_label = QLabel("参数来源：界面新建")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        import_button = QPushButton("导入 YAML 参数")
        import_button.clicked.connect(self.import_yaml)
        layout.addWidget(import_button)
        self._build(layout)
        layout.addStretch()
        self._populate()
        self.set_workflow(workflow)

    def _group(self, layout: QVBoxLayout, key: str, title: str) -> QFormLayout:
        box = QGroupBox(title)
        self.groups[key] = box
        layout.addWidget(box)
        form = QFormLayout(box)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        return form

    def _add(self, form: QFormLayout, path: str, title: str,
             kind: str = "number", choices: tuple[str, ...] = ()) -> None:
        if kind == "number":
            widget = QDoubleSpinBox()
            widget.setRange(0 if path.endswith(("a_inv_nm", "b_inv_nm")) else -1e12, 1e12)
            widget.setDecimals(9)
            if path.endswith(("a_inv_nm", "b_inv_nm")):
                widget.setSpecialValueText("未设置")
            widget.valueChanged.connect(self.changed)
        elif kind == "bool":
            widget = QCheckBox()
            widget.toggled.connect(self.changed)
        elif kind == "choice":
            widget = QComboBox()
            widget.addItems(choices)
            widget.currentIndexChanged.connect(self.changed)
        else:
            widget = QLineEdit()
            widget.setProperty("field_kind", kind)
            widget.textEdited.connect(self.changed)
        self.controls[tuple(path.split("."))] = widget
        form.addRow(title, widget)

    def _build(self, layout: QVBoxLayout) -> None:
        group = self._group(layout, "gpa", "晶格与 GPA")
        for key, label in (
            ("a_inv_nm", "a (1/nm)"), ("b_inv_nm", "b (1/nm)"),
            ("gamma_deg", "夹角 γ (°)"), ("theta_deg", "方向 θ (°)"),
            ("search_radius_inv_nm", "寻峰半径 (1/nm)"),
        ):
            self._add(group, "gpa.g_vectors." + key, label)
        for key, label, values in (
            ("mask_center_mode", "光圈中心", ("peak", "expected", "manual")),
            ("reference_mode", "相位参考", ("expected", "peak", "manual")),
        ):
            self._add(group, "gpa.g_vectors." + key, label, "choice", values)
        self._add(group, "gpa.g_vectors.refine_peak", "细化衍射峰", "bool")
        self._add(group, "gpa.g_vectors.g1_manual", "g1 手动 gx, gy (1/nm)", "vector")
        self._add(group, "gpa.g_vectors.g2_manual", "g2 手动 gx, gy (1/nm)", "vector")
        self._add(group, "gpa.g_vectors.g1_peak", "g1 峰覆盖 gx, gy (1/nm)", "vector")
        self._add(group, "gpa.g_vectors.g2_peak", "g2 峰覆盖 gx, gy (1/nm)", "vector")
        self._add(group, "gpa.reference_dir", "系统校正参考目录", "text")
        group = self._group(layout, "filter", "滤波与相位")
        self._add(group, "gpa.mask.spatial_resolution_fwhm_nm", "空间分辨率 FWHM (nm)")
        self._add(group, "gpa.mask.truncate_sigma", "光圈截断 σ 倍数")
        self._add(group, "gpa.phase.amplitude_threshold_relative", "相对振幅阈值")
        self._add(group, "gpa.phase.apply_valid_mask_to_unwrapped", "有效区用于展开相位", "bool")
        group = self._group(layout, "interface", "材料界面（没有时关闭）")
        self._add(group, "gpa.interface.enabled", "检测非晶/晶体界面", "bool")
        self._add(group, "gpa.interface.x_min_nm", "取列起点 x (nm)")
        self._add(group, "gpa.interface.x_max_nm", "取列终点 x (nm)")
        self._add(group, "gpa.interface.min_column_valid_fraction", "有效列比例阈值")
        interface_hint = QLabel("x 范围用于选取拟合列，不是图像左右边界；全晶格图请关闭检测。")
        interface_hint.setWordWrap(True)
        group.addRow(interface_hint)
        group = self._group(layout, "merge_gpa", "GPA1st · 数值场拼接")
        self._add(group, "merge_gpa.axis", "方向", "choice", ("x", "y"))
        self._add(group, "merge_gpa.alignment", "对齐", "choice", ("auto", "mask"))
        self._add(group, "merge_gpa.export_png", "导出拼接检查图", "bool")
        group = self._group(layout, "merge_tem", "原图拼接")
        self._add(group, "merge_tem.axis", "方向", "choice", ("x", "y"))
        for key, label in (
            ("overlap_min_nm", "最小重叠 (nm)"), ("overlap_max_nm", "最大重叠 (nm)"),
            ("max_cross_shift_nm", "最大横向偏移 (nm)"),
            ("rotation_range_deg", "旋转范围 (°)"),
            ("rotation_step_deg", "旋转步长 (°)"),
            ("contrast_tolerance", "亮度差容差"),
        ):
            self._add(group, "merge_tem." + key, label)
        self._add(group, "merge_tem.force_best_effort", "质量未达标仍导出候选", "bool")
        group = self._group(layout, "fields", "输出数值场")
        self._add(group, "merge_gpa.sources", "来源（逗号分隔）", "list")
        self._add(group, "merge_gpa.fields", "场名（逗号分隔）", "list")
        self._add(group, "gpa.strain_vmin", "应变检查图下限")
        self._add(group, "gpa.strain_vmax", "应变检查图上限")
        self._add(group, "gpa.png_max_pixels", "单图预览最大像素数")
        group = self._group(layout, "analysis", "统计分析（启用时）")
        self._add(group, "analysis.methods", "方法（逗号分隔）", "list")
        self._add(group, "analysis.source", "来源", "choice",
                  ("raw", "system_corrected", "self_corrected", "relative_detrended"))
        self._add(group, "analysis.component", "数值场", "choice",
                  ("epsilon_xx", "epsilon_yy", "epsilon_xy", "rotation_xy", "ux_nm", "uy_nm"))
        for key, label in (("thickness_nm", "界面带厚度 (nm)"),
                           ("region_count", "区域组数"), ("histogram_bins", "直方图 bins"),
                           ("window_width_nm", "滑窗宽度 (nm)"),
                           ("window_step_nm", "滑窗步长 (nm)"),
                           ("criteria_gaussian_sigma_max", "高斯宽度筛选阈值")):
            self._add(group, "analysis." + key, label)
        self._add(group, "analysis.region_direction", "分组方向", "choice", ("x", "y"))
        group = self._group(layout, "storage", "临时数据")
        self._add(group, "output.clean_intermediate_after_merge", "最终结果确认后清理临时 HDF5", "bool")

    def _populate(self) -> None:
        for path, widget in self.controls.items():
            value = self._data
            for part in path:
                value = value.get(part) if isinstance(value, dict) else None
            with QSignalBlocker(widget):
                if isinstance(widget, QDoubleSpinBox):
                    widget.setValue(float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0)
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, QComboBox):
                    widget.setCurrentText(str(value))
                else:
                    widget.setText(", ".join(str(item) for item in value) if isinstance(value, (list, tuple))
                                   else value if isinstance(value, str) else "")
        self.source_label.setText(f"参数来源：{self.source or '界面新建'}")

    def config(self) -> dict:
        data = deepcopy(self._data)
        for path, widget in self.controls.items():
            if path[0] not in data:
                continue
            section = data
            for part in path[:-1]:
                section = section[part]
            if isinstance(widget, QDoubleSpinBox):
                value = widget.value()
            elif isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentText()
            else:
                pieces = [piece.strip() for piece in widget.text().split(",") if piece.strip()]
                if widget.property("field_kind") == "text":
                    value = widget.text().strip()
                elif widget.property("field_kind") == "vector":
                    try:
                        value = [float(piece) for piece in pieces] if len(pieces) == 2 else pieces or None
                    except ValueError:
                        value = pieces
                else:
                    value = pieces
            section[path[-1]] = value
        data["workflow"] = self.workflow
        return data

    def dump_yaml(self) -> str:
        data = self.config()
        if self.workflow == "MergeOnly":
            for key in ("gpa", "merge_gpa", "analysis"):
                data.pop(key, None)
        elif self.workflow == "GPAOnly":
            data.pop("merge_tem", None)
        return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)

    def set_workflow(self, workflow: str) -> None:
        if workflow != self.workflow:
            old = self.config()
            self._data = _with_defaults(blank_config(workflow), old)
            self.workflow = workflow
            self._populate()
        gpa = workflow != "MergeOnly"
        for key in ("gpa", "filter", "interface", "analysis"):
            self.groups[key].setVisible(gpa)
        self.groups["storage"].setVisible(gpa)
        self.groups["merge_tem"].setVisible(workflow in {"Merge1st", "MergeOnly"})
        self.groups["merge_gpa"].setVisible(workflow == "GPA1st")
        self.groups["fields"].setVisible(gpa)

    def load_yaml(self, content: str, source: str | None = None) -> None:
        data = parse_science_yaml(content)
        data = _with_defaults(blank_config(self.workflow), data)
        data["workflow"] = self.workflow
        self._data, self.source = data, source
        self._populate()
        self.changed.emit()

    def reset(self, workflow: str) -> None:
        self.workflow = workflow
        self._data = blank_config(workflow)
        self.source = None
        self._populate()
        self.set_workflow(workflow)

    def import_yaml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入科学参数", "", "YAML 配置 (*.yaml *.yml)")
        if not path:
            return
        try:
            self.load_yaml(Path(path).read_text(encoding="utf-8"), str(Path(path).resolve()))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "YAML 无法导入", str(exc))
