# GPATool 2.0 桌面端

这是集成 Python 科学计算与 Windows 本地界面的 TEM/STEM 几何相位分析工具。当前开发版支持输入文件、项目草稿、已有结果查看，以及通过完整科学配置启动 GPA。先完善功能与数据流，完成后再做安装包。

## 直接打开

在本机已创建快捷方式时，可双击 **`启动 GPATool.lnk`**。快捷方式调用本目录 `.venv/Scripts/pythonw.exe`，再运行 `launch.pyw`，所以不会出现命令行窗口。快捷方式含本机路径，不纳入版本库；从 GitHub 获取项目后，可在配置环境后运行 `.\.venv\Scripts\pythonw.exe launch.pyw`，或为该命令自行创建快捷方式。移动项目或重建虚拟环境后需核对快捷方式目标。

首次配置开发环境时，需要 Python 3.10+ 并在本目录安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
```

DM3 读取另需 `pip install -e ".[dm3]"`。桌面端和独立计算进程使用同一 `.venv`。

## “项目”是什么

新建项目会创建一份**尚未保存的工作草稿**。保存项目得到 `.gpa.json`，记录项目名称、已导入图像的绝对路径及顺序、工作流、像素标尺、功能选项、科学参数 YAML 快照，以及最近打开的 HDF5/结果图片路径。再次打开该项目可恢复设置并尝试打开记录的结果；原图和结果必须仍在原路径。项目文件不复制图像或结果，也不代表计算已执行。

修改项目后，标题出现 `*`。新建项目、导入/移除/重排图像、修改选项、打开或关闭 HDF5、记录结果图片路径都属于项目草稿变更。打开其他项目、再次新建或退出时，会提示**保存、放弃或取消**。在 HDF5 中切换数值场只是查看，不改写结果文件。

## 当前功能

- 单张/多张图像导入、文件夹第一层批量导入、拖放；同一项目保持同种扩展名，列表顺序是未来拼接顺序。
- 多图预览工作区可同时打开多张原图和已落盘的阶段结果；子窗口可拖动、调整大小、最小化和平铺。“工具 → 绘图”菜单中的直线、矩形、圆形并排显示；切到“选择/移动标注”后可选中并按 Delete 或右键删除标注。删除标注或移除预览都不会删除原文件。16 位灰度 PNG 在保留原始灰度值后才做屏幕归一化；部分压缩图读取仍可能短暂占用界面线程。
- 输入列表右键可打开标尺计算器：像素数由文件读取，真实视野宽/高须由用户填入；点“确定”后立即回填右侧 dx/dy（保留 12 位小数）。普通图片的 DPI 不作为科学标尺。
- 运行时按后端落盘进度展示所选单图的 FFT、相位、位移/应变/旋转检查图；Merge1st 还显示原图拼接结果。FFT 的 g1 红色、g2 青色半高 mask 轮廓从临时 HDF5 抽样叠加；临时文件被清理后该叠加视图不能重新读取。选左侧不同图可查看对应单图的已落盘内容。阶段 PNG 仅用于检查，不能代替数值 HDF5。
- “文件”菜单集中新建/打开/保存项目、导入图像/文件夹和“预览结果”；结果入口按文件类型自动打开 PNG/TIFF 或 HDF5。HDF5 页顶部也有 **导入 HDF5** 和 **关闭 HDF5**。二维数值场可选配色和自动/手动色标上下限；关闭不会改写数值文件。
- 科学参数表单常驻右侧，工作流和 dx/dy 下方可直接编辑；“检测非晶/晶体材料界面”开关位于 dx/dy 下方，并与参数表单中的同一开关同步。“导入 YAML 参数”会把已有配置填入表单。切换工作流只显示对应参数。表单新建时晶格倒易矢量没有样品默认值，必须人工填写。界面会用当前项目名称、输入顺序、标尺及开关覆盖对应配置字段。
- 工作流包括 `GPA1st`（逐图后拼数值场）、`Merge1st`（先拼原图再 GPA）、`GPAOnly`（单图 GPA）和 `MergeOnly`（只拼原图）。`GPAOnly` 输出 `Results/HDF5/GPAOnly/<项目名>.h5`；`MergeOnly` 输出 `Results/<项目名>/MergeOnly/TEM_merge/` 下的带标尺 TIFF、PNG 检查图及配准 QC。新工作流的中间图分别放在项目名下的工作流子目录，避免覆盖原工作流文件。后两者模板见 `docs/gpa_configs/templates/`。
- 运行前检查文件、标尺、同文件夹约束、来源选择和部分统计冲突；默认禁止覆盖同名 HDF5。运行任务使用本项目统一虚拟环境，在独立进程中执行，日志显示在“任务日志”页，完成后自动打开 HDF5。当前只有运行/完成/失败状态，没有逐阶段百分比或安全取消功能；运行期间不能关闭窗口。

## 运行 GPA 的操作顺序

1. 新建项目，导入同一文件夹内同类型原图并核对顺序；非 DM3 输入填写本批数据的 `dx/dy`，单位 nm/px。
2. 在右侧常驻表单填写本批晶格、衍射峰、mask 和拼接参数，或点 **导入 YAML 参数** 并核对回填值。旧样品 YAML 中的参数仅是示例；内容会随项目草稿保存。没有非晶/晶体材料界面时，应关闭“检测非晶/晶体界面”；x 起止值仅是界面拟合的取列带，不是图像边界。
3. 按需选择工作流、校正、统计和覆盖策略，点击 **运行所选工作流**。运行前弹窗列出关键参数；选择“是”继续，选择“否”返回表单。
4. 查看“任务日志”和生成结果。GPA 工作流的数值场写入 `Results/HDF5/<workflow>/<project_id>.h5`；`MergeOnly` 的校准 TIFF 和配准 QC 写入 `Results/<project_id>/MergeOnly/TEM_merge/`。项目结果目录同时保存实际使用的 `config_used.yaml`。

桌面端通过独立进程调用本项目 `Scripts/Workflow/RunGPA.py` 和计算模块。一个项目的输入必须位于同一文件夹；若现有 HDF5 同名，默认阻止运行，勾选覆盖后仍会再提示确认。`Results/` 是生成数据，已被 `.gitignore` 排除。

## 文件架构

```text
GPATool 2.0/
├─ AGENTS.md、README.md、pyproject.toml
├─ launch.pyw、启动 GPATool.lnk、.venv/
├─ Scripts/                   所有 GPA 与桌面端脚本
│  ├─ Desktop/                界面、项目草稿、任务调度与结果预览
│  ├─ Workflow/               两条原有工作流的总流程
│  ├─ GPA/                    GPA 核心与单图入口
│  ├─ MergeTEM/               原图拼接
│  ├─ Merge/                  GPA 数值场拼接
│  ├─ DataAnalysis/           HDF5 统计及表格后处理
│  └─ DataTransfer/           数据读写与历史维护工具
├─ Lattice/                   独立晶格生成及验证功能
├─ docs/
│  ├─ 科学需求与参数.md
│  └─ gpa_configs/            GPA 总配置、模板和历史配置
├─ Data/raw/、Data/reference/ 原图与共享参考输入
└─ Results/                   唯一项目结果目录，含 HDF5 和 Lattice 结果
```

各模块操作见其功能说明；[脚本入口总览](Scripts/使用说明.md)及[结果存储说明](Results/README.md)介绍入口和输出。`.venv/` 是本机依赖，`__pycache__/` 是可再生的 Python 缓存；原始数据、生成结果和虚拟环境不应加入版本库。快捷方式是本机文件，移动项目或重建环境后需核对其目标。

## 独立计算入口

可在 Python 编辑器中直接运行 `Scripts/Workflow/RunGPA.py`，默认读取 `docs/gpa_configs/config.yaml`。也可在 Python 中调用 `run_project` 并指定另一份完整 YAML；每次只读一份配置，不叠加隐藏的 GPA 默认配置。正式总流程及独立 GPA 的 `output.root` 必须指向本项目根目录的 `Results/`；原图拼接和分析的独立脚本输出须位于该目录内。底层 Python 函数仍可显式指定其他目录以供编程复用。`docs/gpa_configs/` 存放可编辑的 GPA 配置及模板；运行生成的 `config_used.yaml` 仍保存在对应结果目录，作为运行快照。`Lattice/config.yaml` 属于独立晶格功能配置。配置的 `input.files` 顺序决定拼接顺序，同一批扩展名需一致。原图可以是 DM3、PNG、JPG、NPY 或 TIFF；非 DM3 输入必须填写当前样品的可信 `dx_nm/dy_nm`，DM3 优先读取内置标尺。

`GPA1st` 的单图 PNG 在 `Individual/`，场拼接图在 `GPA_merge/`；直接排列的 `merged_tem_direct.png` 不做重叠配准或融合。`Merge1st` 的拼接图、配准 QC 及大图 GPA 图在 `TEM_merge/`，合成 TIFF 的实际标尺传给后续 GPA。系统校正需共享参考图，逐图自校正只适用于多图 GPA1st；无清晰 validMask 过渡时场拼接应使用 `alignment: auto`。

`analysis.enabled` 可在总流程完成后分析最终 HDF5；独立的 `Scripts/DataAnalysis/Statistics.py` 支持单文件、目录或文件列表。CSV/Excel 的异常审计与趋势拟合由 `Scripts/DataAnalysis/ResultAnalysis.py` 单独执行；拟合结果不自动代表应力模型。最终 HDF5 字段以 `merge_<source>_<field>` 命名，默认保护同名结果；单图工作 HDF5 在最终结果验证成功后按配置清理，失败时保留供排查。详细参数和调用方式见各模块说明。

## 后续开发边界

`GPA1st` 与 `Merge1st` 由 `run_project(config_path)` 执行；`GPAOnly` 和 `MergeOnly` 在桌面端独立进程内编排项目内已有计算函数。阶段预览依据落盘文件，尚无计算内部进度百分比、安全取消和大图内存实测。结果以 HDF5 为 GPA 数值真值，PNG 和屏幕抽样仅供检查。长度单位 nm，标尺 nm/px，倒易长度 1/nm，物理 +x 向右、+y 向上。需要用户输入的参数及工作流限制见 [科学需求与参数](docs/科学需求与参数.md)。
