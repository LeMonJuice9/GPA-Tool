# Results 存储说明

此目录是合并项目的统一结果根目录。`Lattice/` 保存晶格生成器的历史及新生成结果；`GPAOnly` 的数值文件位于 `HDF5/GPAOnly/`，`MergeOnly` 的校准 TIFF、检查图和配准 QC 位于 `<project_id>/MergeOnly/TEM_merge/`，不生成 GPA HDF5。

`Results/<project_id>/` 保存该项目的图片、质量记录和分析输出：

| 文件夹/文件 | 内容 |
|---|---|
| `Individual/` | `GPA1st` 每张原图独立计算的 FFT、相位、位移、应变、旋转 PNG；不保存单图 HDF5。 |
| `GPA_merge/` | `GPA1st` 拼接后的所选场 PNG、按相同偏移量直接排放原图的 `merged_tem_direct.png`、对齐位置和拼接元数据。原图直拼不进行重叠配准或融合。 |
| `TEM_merge/` | `Merge1st` 拼好的原始 TEM TIFF/PNG、配准 QC；其 `merged_tem/` 子目录保存大图 GPA 的 PNG。 |
| `Reference/` | 启用 `system_corrected` 时，共用参考图的平均相位、拟合背景与质量记录。 |
| `DataAnalysis/` | 从最终 HDF5 读取并生成的曲线、CSV、统计图。 |
| `config_used.yaml` | 本次实际使用的总配置快照。 |
| `manifest.json` | 项目名、工作流、运行时间 ID、状态、最终 HDF5 路径或错误。 |

最终数值文件集中放在 `Results/HDF5/GPA1st/<project_id>.h5` 或
`Results/HDF5/Merge1st/<project_id>.h5`。HDF5 根目录中的数据集按
`merge_<source>_<field>` 命名，并保存像素标尺、物理范围及工作流属性。
DataAnalysis 可读取单个文件、某个工作流目录内全部 HDF5，或显式文件列表。
运行时需要的单图 `data.h5` 统一暂存在 `Results/HDF5/_working/<workflow>/<project_id>/<run_id>-*/`；最终 HDF5 写成并验证后，`output.clean_intermediate_after_merge: true` 删除该次工作目录。拼接失败时暂存数据保留用于排查，但不会混入最终 HDF5 目录。已迁移的 SiGe 历史单图数据保存在 `Results/HDF5/_working/GPA1st/SiGe-Center-20261026/legacy/`，不作为最终结果批量分析。
独立的 CSV/Excel 后处理默认写在 `Results/ResultAnalysis/<输入文件名>/`，可由调用参数更改结果根目录；源表不会修改。使用方式见 `Scripts/DataAnalysis/结果分析使用说明.md`。

PNG 仅供查看，数值分析读 HDF5。默认不覆盖同名最终 HDF5；如要重新运行同一项目，需在总配置中明确设置 `output.overwrite_hdf5: true`。
