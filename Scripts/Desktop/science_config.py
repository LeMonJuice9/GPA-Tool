"""Map an explicitly selected complete backend YAML to the current desktop project."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import yaml

from .project import Project


def parse_science_yaml(content: str) -> dict:
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 格式错误：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("科学配置必须是包含各配置段的 YAML 对象。")
    workflow = data.get("workflow", "GPA1st")
    if workflow not in {"GPA1st", "Merge1st", "GPAOnly", "MergeOnly"}:
        raise ValueError("workflow 必须是 GPA1st、Merge1st、GPAOnly 或 MergeOnly。")
    data.setdefault("workflow", workflow)
    required = ("input", "merge_tem", "output") if workflow == "MergeOnly" else (
        "input", "gpa", "merge_gpa", "analysis", "output")
    for section in required:
        if not isinstance(data.get(section), dict):
            raise ValueError(f"科学配置缺少 {section} 段。")
    if workflow == "Merge1st" and not isinstance(data.get("merge_tem"), dict):
        raise ValueError("科学配置缺少 merge_tem 段。")
    if workflow != "MergeOnly":
        for section in ("g_vectors", "mask", "phase", "interface"):
            if not isinstance(data["gpa"].get(section), dict):
                raise ValueError(f"科学配置缺少 gpa.{section} 段。")
    return data


def prepare_run_config(project: Project, output_root: Path) -> dict:
    """Return one complete config; never mutate the imported YAML or input files."""
    project.validate()
    if not project.files:
        raise ValueError("请先导入至少一张图像。")
    if not project.science_yaml:
        raise ValueError("请先填写或导入科学参数。")
    paths = [Path(value).resolve() for value in project.files]
    parents = {path.parent for path in paths}
    if len(parents) != 1:
        raise ValueError("当前后端要求一批输入位于同一文件夹；请分项目处理不同目录。")
    config = deepcopy(parse_science_yaml(project.science_yaml))
    config["project_id"] = project.name
    config["workflow"] = project.workflow
    config["input"].update(folder=str(paths[0].parent), files=[path.name for path in paths],
                           dx_nm=project.dx_nm, dy_nm=project.dy_nm)
    if project.workflow != "MergeOnly":
        config["gpa"].update(system_corrected=project.system_corrected,
                             self_corrected=project.self_corrected,
                             relative_detrended=project.relative_detrended)
        config["analysis"]["enabled"] = project.analysis_enabled
    config["output"].update(root=str(output_root.resolve()),
                            overwrite_hdf5=project.overwrite_hdf5)
    _validate_science_choices(config)
    return config


def _validate_science_choices(config: dict) -> None:
    if config["workflow"] == "MergeOnly":
        _validate_merge_tem(config["merge_tem"])
        return
    gpa = config["gpa"]
    g_vectors = gpa["g_vectors"]
    for key in ("a_inv_nm", "b_inv_nm"):
        value = g_vectors.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"gpa.g_vectors.{key} 必须是正数 1/nm，请核对材料参数。")
    if "manual" in (g_vectors.get("mask_center_mode"), g_vectors.get("reference_mode")):
        for key in ("g1_manual", "g2_manual"):
            values = g_vectors.get(key)
            if not isinstance(values, (list, tuple)) or len(values) != 2 or any(
                    not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
                raise ValueError(f"手动模式要求 gpa.g_vectors.{key} 为 gx, gy 两个倒易坐标（1/nm）。")
    mask = gpa["mask"]
    resolution = mask.get("spatial_resolution_fwhm_nm")
    if not isinstance(resolution, (int, float)) or isinstance(resolution, bool) or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("gpa.mask.spatial_resolution_fwhm_nm 必须是正数 nm。")
    interface = gpa["interface"]
    if interface.get("enabled"):
        x0, x1 = interface.get("x_min_nm"), interface.get("x_max_nm")
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                   for value in (x0, x1)) or not 0 <= x0 < x1:
            raise ValueError("启用界面检测时，横向范围须满足 0 ≤ x_min_nm < x_max_nm。")
    if config["workflow"] == "Merge1st":
        _validate_merge_tem(config["merge_tem"])
    merge = config["merge_gpa"]
    if not isinstance(merge.get("sources"), list) or not isinstance(merge.get("fields"), list) or not merge["sources"] or not merge["fields"]:
        raise ValueError("merge_gpa.sources 和 fields 不能留空。")
    if any(not isinstance(value, str) for value in merge["sources"] + merge["fields"]):
        raise ValueError("merge_gpa.sources 和 fields 必须是名称列表。")
    fields = {"ux_nm", "uy_nm", "epsilon_xx", "epsilon_yy", "epsilon_xy", "rotation_xy"}
    if set(merge["fields"]) - fields:
        raise ValueError("merge_gpa.fields 含不支持的数值场。")
    available = {"raw"}
    if gpa["system_corrected"]:
        available.add("system_corrected")
    if gpa["self_corrected"]:
        available.add("self_corrected")
    if gpa["relative_detrended"]:
        available.add("relative_detrended")
    if set(merge["sources"]) - available:
        raise ValueError("merge_gpa.sources 选择了未启用计算的校正来源。")
    analysis = config["analysis"]
    if analysis["enabled"]:
        if analysis.get("source", "raw") not in merge["sources"] or analysis.get("component", "epsilon_xx") not in merge["fields"]:
            raise ValueError("analysis.source/component 必须包含在本次 merge_gpa.sources/fields 输出中。")
        selected = analysis.get("methods", ["line_scan", "surface_avg", "region_statistic", "window_scan"])
        if not isinstance(selected, list) or not selected:
            raise ValueError("analysis.methods 必须是非空列表。")
        if any(not isinstance(value, str) for value in selected):
            raise ValueError("analysis.methods 必须是方法名称列表。")
        methods = set(selected)
        if methods - {"line_scan", "surface_avg", "region_statistic", "window_scan"}:
            raise ValueError("analysis.methods 含不支持的统计方法。")
        if methods - {"line_scan"}:
            if config["workflow"] != "GPA1st" or merge.get("alignment") != "mask" or merge.get("axis") != "x":
                raise ValueError("界面相关统计需要 GPA1st、merge_gpa.alignment=mask 且 axis=x；否则仅选 line_scan。")


def _validate_merge_tem(options: dict) -> None:
    if options.get("axis", "x") not in {"x", "y"}:
        raise ValueError("merge_tem.axis 必须是 x 或 y。")
    low = options.get("overlap_min_nm")
    high = options.get("overlap_max_nm")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in (low, high)) or not 0 < low < high:
        raise ValueError("原图拼接重叠范围须满足 0 < overlap_min_nm < overlap_max_nm（nm）。")


def dump_run_config(config: dict) -> str:
    return yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
