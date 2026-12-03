from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED = {".dm3", ".png", ".jpg", ".jpeg", ".npy", ".tif", ".tiff"}


@dataclass
class Project:
    name: str = "Untitled"
    workflow: str = "GPA1st"
    files: list[str] = field(default_factory=list)
    dx_nm: float | None = None
    dy_nm: float | None = None
    system_corrected: bool = False
    self_corrected: bool = False
    relative_detrended: bool = False
    analysis_enabled: bool = False
    result_hdf5: str | None = None
    result_image: str | None = None
    science_yaml: str | None = None
    science_source: str | None = None
    overwrite_hdf5: bool = False

    def add_files(self, paths: list[str]) -> int:
        incoming = [Path(value).resolve() for value in paths]
        invalid = [p for p in incoming if not p.is_file() or p.suffix.lower() not in SUPPORTED]
        if invalid:
            raise ValueError(f"不支持或不存在的文件：{invalid[0]}")
        kinds = {Path(value).suffix.lower() for value in self.files}
        kinds.update(p.suffix.lower() for p in incoming)
        if len(kinds) > 1:
            raise ValueError("现有后端要求同一项目的输入文件扩展名一致，请分批导入。")
        seen = set(self.files)
        added = 0
        for path in incoming:
            value = str(path)
            if value not in seen:
                self.files.append(value)
                seen.add(value)
                added += 1
        return added

    def validate(self) -> None:
        if not self.name or Path(self.name).name != self.name or self.name in {".", ".."}:
            raise ValueError("项目名称必须是单个文件夹名。")
        if self.workflow not in {"GPA1st", "Merge1st", "GPAOnly", "MergeOnly"}:
            raise ValueError("工作流必须是 GPA1st、Merge1st、GPAOnly 或 MergeOnly。")
        if self.workflow != "GPA1st" and self.self_corrected:
            raise ValueError("逐图自校正只适用于 GPA1st。")
        if self.workflow == "GPAOnly" and len(self.files) != 1:
            raise ValueError("GPAOnly 需要恰好一张输入图像。")
        if self.workflow in {"MergeOnly", "Merge1st"} and len(self.files) < 2:
            raise ValueError(f"{self.workflow} 至少需要两张输入图像。")
        if self.files:
            if any(not Path(value).is_file() for value in self.files):
                raise ValueError("输入列表中有文件已不存在。")
            if len({Path(value).suffix.lower() for value in self.files}) != 1:
                raise ValueError("同一项目的文件扩展名必须一致。")
            if Path(self.files[0]).suffix.lower() != ".dm3":
                if (self.dx_nm is None or self.dy_nm is None or not math.isfinite(self.dx_nm)
                        or not math.isfinite(self.dy_nm) or self.dx_nm <= 0 or self.dy_nm <= 0):
                    raise ValueError("非 DM3 文件必须填写正数 dx、dy，单位 nm/px。")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Project:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("项目文件必须是 JSON 对象。")
        if not isinstance(data.get("name"), str) or not data["name"]:
            raise ValueError("项目文件中的 name 格式错误。")
        if not isinstance(data.get("workflow"), str) or data["workflow"] not in {"GPA1st", "Merge1st", "GPAOnly", "MergeOnly"}:
            raise ValueError("项目文件中的 workflow 格式错误。")
        if not isinstance(data.get("files"), list) or any(not isinstance(p, str) for p in data["files"]):
            raise ValueError("项目文件中的 files 格式错误。")
        for key in ("dx_nm", "dy_nm"):
            value = data.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value <= 0):
                raise ValueError(f"项目文件中的 {key} 必须是正数或 null。")
        for key in ("system_corrected", "self_corrected", "relative_detrended", "analysis_enabled"):
            if not isinstance(data.get(key), bool):
                raise ValueError(f"项目文件中的 {key} 格式错误。")
        if not isinstance(data.get("overwrite_hdf5", False), bool):
            raise ValueError("项目文件中的 overwrite_hdf5 格式错误。")
        for key in ("science_yaml", "science_source"):
            if data.get(key) is not None and not isinstance(data[key], str):
                raise ValueError(f"项目文件中的 {key} 格式错误。")
        if data.get("result_hdf5") is not None and not isinstance(data["result_hdf5"], str):
            raise ValueError("项目文件中的 result_hdf5 格式错误。")
        if data.get("result_image") is not None and not isinstance(data["result_image"], str):
            raise ValueError("项目文件中的 result_image 格式错误。")
        project = cls(**data)
        if not project.name or Path(project.name).name != project.name or project.name in {".", ".."}:
            raise ValueError("项目名称必须是单个文件夹名。")
        if project.workflow != "GPA1st" and project.self_corrected:
            raise ValueError("逐图自校正只适用于 GPA1st。")
        return project
