# DataAnalysis 独立应变数据分析

## 1. 功能说明

`DataAnalysis` 直接读取已经计算好的 `.h5` 应变文件，不运行也不依赖 GPA 前处理步骤。

目前包含三种分析：

1. **LineScan**
   - 输入矩形区域 `x1、x2、y1、y2`。
   - 指定沿 `x` 或 `y` 平均。
   - 输出一张曲线 PNG 和一个两列 TXT。
2. **SurfaceAvg**
   - 输入 `x1、x2` 和界面下方厚度 `t`。
   - 程序从 HDF5 读取 `interface_y_nm`。
   - 实际分析范围为：

     ```text
     x1 <= x <= x2
     interface_y_nm - t <= y <= interface_y_nm
     ```

   - 沿 y 方向平均，输出 `strain-x` PNG 和两列 TXT。
3. **RegionStatistic**
   - 输入 `x1、x2、y1`，上边界自动使用 `interface_y_nm`。
   - 沿指定方向均分为 `k` 个区域。
   - 输出算术平均值、Gaussian 均值和标准差，以及三张 PNG。

所有空间坐标和厚度都使用 `nm`。应变为无量纲。`NaN` 和 `Inf` 不参与统计。

## 2. 目录结构

```text
GPATool/
├─ .venv/
├─ DataAnalysis/
│  ├─ config.yaml
│  ├─ batch_config.yaml
│  ├─ data_analysis.py
│  ├─ run_analysis.py
│  ├─ run_batch.py
│  ├─ rawdata/               # 放置待分析的 HDF5
│  ├─ result/
│  │  └─ <样品名>/           # 每个样品的结果
│  └─ tests/
└─ results/                  # 原 GPA 项目的结果
```

代码职责：

- `data_analysis.py`：HDF5 读取、物理坐标转换、三种分析和绘图。
- `run_analysis.py`：单文件分析入口。
- `run_batch.py`：多文件批处理入口；单文件失败不会中断其他文件。
- `config.yaml`：单文件分析参数。
- `batch_config.yaml`：批处理的文件、模式和参数选择。

程序只读取选定区域，不会把完整的大型 HDF5 一次性加载到内存。

## 3. 统一运行位置

以下所有命令都在 **GPATool 根目录**执行：

```powershell
cd "C:\ThermalLab\GPA Analysis\GPATool"
```

统一使用该 Python：

```powershell
.\.venv\Scripts\python.exe
```

不需要进入 `DataAnalysis` 目录。

## 4. 准备输入文件

推荐将待分析文件放入：

```text
DataAnalysis\rawdata\
```

然后修改 [config.yaml](config.yaml)：

```yaml
input_file: "rawdata/sample.h5"
sample_name: "sample"
```

`input_file` 的相对路径以 `DataAnalysis` 目录为基准，也可以填写绝对路径。

HDF5 必须包含：

- 至少一个二维应变数据集；
- 根属性 `dx_nm` 和 `dy_nm`；
- 推荐根属性 `extent_nm = [x_min, x_max, y_min, y_max]`；
- SurfaceAvg 和 RegionStatistic 需要根属性 `interface_y_nm`。

查看文件内可识别的应变数据集：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py --list-fields
```

## 5. 配置文件

默认使用：

```text
DataAnalysis\config.yaml
```

关键配置如下：

```yaml
analysis: "surface_avg"
source: "system_corrected"
component: "epsilon_xx"

surface_avg:
  x1: 10.0
  x2: 500.0
  thickness_nm: 7.64246858997891
```

### 应变场来源

`source` 可选：

- `raw`
- `system_corrected`，默认值
- `self_corrected`
- `relative_detrended`

### 应变分量

`component` 可选：

- `epsilon_xx`，默认值
- `epsilon_yy`
- `epsilon_xy`

### 分析类型

`analysis` 可选：

- `line_scan`
- `surface_avg`
- `region_statistic`
- `all`

命令行参数优先于 `config.yaml`。

## 6. 批量处理（推荐）

批处理参数集中在 [batch_config.yaml](batch_config.yaml)。当前默认配置为：

```yaml
files: "all"
modes:
  - "surface_avg"
  - "region_statistic"

source: "system_corrected"
component: "epsilon_xx"

surface_avg:
  x_range: "full"
  thickness_nm: 5.0

region_statistic:
  x_range: "full"
  thickness_nm: 5.0
  direction: "x"
  k: 100
  nbin: 800
```

含义：

- 处理 `rawdata` 中全部 `.h5`；
- x 使用每个文件自己的完整范围；
- SurfaceAvg 使用界面以下 5 nm；
- RegionStatistic 同样使用界面以下 5 nm，并沿 x 分成 100 段。

处理全部文件：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py
```

只处理一个文件：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py `
  --files "5-20251219-etch-1100nm.h5"
```

处理指定的多个文件：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py `
  --files "5-20251219-etch-1100nm.h5" "8-20260603-Cu-new-700nm.h5"
```

临时只执行 SurfaceAvg：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py `
  --all-files --modes surface_avg
```

临时只执行 RegionStatistic：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py `
  --all-files --modes region_statistic
```

执行前只检查任务列表：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_batch.py --dry-run
```

每个样品的结果写入 `DataAnalysis\result\<样品名>\`。批次状态写入
`DataAnalysis\result\batch_summary.json`。

若要永久改变处理模式、厚度、`k`、`nbin` 或文件选择，直接修改
`batch_config.yaml`。

## 7. 单文件运行

修改 `config.yaml` 后执行：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py
```

结果写入：

```text
DataAnalysis\result\<sample_name>\
```

## 8. SurfaceAvg

SurfaceAvg 不再输入 `y1`。只输入界面以下的厚度 `t`。

例如，分析 `x=10–500 nm`、界面以下 `7.6425 nm`：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --analysis surface_avg `
  --x1 10 --x2 500 `
  --thickness 7.6425
```

`--t` 是 `--thickness` 的简写：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --analysis surface_avg --x1 10 --x2 500 --t 7.6425
```

输出：

```text
SurfaceAvg_<source>_<component>_t-<厚度>nm.png
SurfaceAvg_<source>_<component>_t-<厚度>nm.txt
```

TXT 两列为：

```text
coordinate_nm    strain
```

第一列是 x 坐标，第二列是界面以下厚度范围内的 y 方向平均应变。

## 9. LineScan

沿 y 平均，输出 `strain-x`：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --analysis line_scan `
  --x1 10 --x2 500 --y1 52 --y2 59 `
  --direction y
```

沿 x 平均，输出 `strain-y`：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --analysis line_scan `
  --x1 10 --x2 500 --y1 52 --y2 59 `
  --direction x
```

`--direction` 表示被平均的方向。

## 10. RegionStatistic

推荐按界面以下厚度指定范围。例如，在界面以下 5 nm 内沿 x 分成
100 个区域：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --analysis region_statistic `
  --x1 10 --x2 500 --t 5 `
  --direction x --k 100 --nbin 800
```

程序自动使用 `y1 = interface_y_nm - 5 nm`。为兼容旧流程，仍可用
`--y1 52` 指定绝对 y 下边界；`--y1` 和 `--t` 不应同时指定。

输出：

- 算术平均值—坐标 PNG；
- Gaussian 均值—坐标 PNG；
- Gaussian 均值 ± 标准差 PNG；
- 两列算术平均值 TXT；
- 三列 Gaussian 均值和标准差 TXT。

## 11. 更换文件或应变场

不修改配置文件，直接指定输入：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --input ".\DataAnalysis\rawdata\sample.h5" `
  --analysis surface_avg `
  --source raw `
  --component epsilon_yy `
  --x1 20 --x2 300 --t 5
```

也可以指定另一份配置：

```powershell
.\.venv\Scripts\python.exe .\DataAnalysis\run_analysis.py `
  --config ".\DataAnalysis\config.yaml"
```

## 12. 测试

在 GPATool 根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q .\DataAnalysis\tests
```

## 13. 结果说明

- 每个样品拥有独立结果目录。
- SurfaceAvg 文件名包含厚度，修改厚度不会覆盖其他厚度的结果。
- RegionStatistic 文件名包含厚度或绝对 y1，便于追溯选区。
- `rawdata/*.h5` 和 `result/` 生成文件已加入 Git 忽略规则，不会提交大型数据。
- 相同参数再次运行会覆盖同名结果。
- 程序不会自动平滑、删除异常值或修改原始应变。
- Gaussian 拟合失败时，回退到该子区域有限数据的均值和总体标准差。
