# DM3 GPA 相位、位移、应变处理工具

## 1. 工具介绍

本项目用于 HRTEM 原子像 DM3 文件的 GPA 处理，支持一组样品的批量处理和结果拼接。当前正式入口是：

```bash
python gpa_group.py ...
```

主要能力：

- 读取 DM3 原子像、像素标尺、FOV 和 metadata。
- 在物理倒易坐标 `1/nm` 下计算 FFT。
- 根据 `a,b,gamma,theta` 构造 `g1,g2`，并可做峰位拟合。
- 生成物理 q 空间 Gaussian mask。
- 计算 raw phase、raw displacement、raw strain。
- 用 reference Si 平均相位建立 system background，计算 system-corrected phase、displacement、strain。
- 可选执行 relative affine detrend；默认不执行。
- 对一组样品结果做横向拼接，输出 merged atom image、raw strain、system-corrected strain。

不实现 stress、FEM/eigenstrain，不写回 DM3/DM4。

## 2. 项目结构

```text
GPATool/
├─ app.py                         # Streamlit 页面
├─ gpa_group.py                   # 推荐的本地命令行入口
├─ configs/
│  ├─ default.yaml                # 默认参数
│  └─ example_si.yaml
├─ data/
│  ├─ raw/                        # 正式样品组，每组一个文件夹
│  ├─ reference/                  # 标准无应变 Si reference DM3
│  └─ test/                       # 真实测试 DM3
├─ src/gpa_phase_tool/
│  ├─ io_dm.py                    # DM3 读取
│  ├─ coordinates.py              # x/y, qx/qy 物理坐标
│  ├─ fft_tools.py                # FFT
│  ├─ gvector.py                  # g_expected/g_peak/g_reference
│  ├─ masks.py                    # Gaussian reciprocal mask
│  ├─ phase.py                    # Bragg field, phase, unwrap
│  ├─ calibration.py              # reference Si system model
│  ├─ strain.py                   # ux/uy, strain, rotation
│  ├─ detrend.py                  # 可选 relative detrend
│  ├─ reference_average.py        # 多张 reference 平均
│  ├─ flat_export.py              # 样品结果导出
│  ├─ merge.py                    # 一组视野拼接
│  └─ pipeline.py                 # 处理流水线
└─ tests/
```

旧的 `run_local.py`、`run_full_with_reference.py` 和 `demo/synthetic_demo.py` 已移除。后续本地工作统一使用 `gpa_group.py`。

## 3. 基本约定

坐标和单位：

- 实空间单位：`nm`
- 倒易空间单位：`1/nm`
- 相位单位：`rad`
- 物理 `+x`：图像向右
- 物理 `+y`：图像向上
- NumPy row 向下，因此代码中显式使用 `d/dy = -d/drow/dy`

g 矢量输入：

```text
a_inv_nm = |g1|
b_inv_nm = |g2|
gamma_deg = 从 g1 到 g2 的逆时针夹角
theta_deg = 从物理 +x 到 g1 的逆时针角
```

相位约定：

```text
phi_g(r) = -2*pi*g dot u(r)
```

颜色约定：

- 原子像、FFT、amplitude、mask：灰度图。
- wrapped phase：固定 `[-pi, pi]`，使用周期色图。
- unwrapped/system-corrected/relative phase：HSV 预览。
- displacement/strain/rotation：`coolwarm`。
- merge 的 mapping PNG 和 colorbar PNG 分开导出，mapping 使用 600 dpi 和 Arial 字体。

导出图坐标：

- 原子像、phase、displacement、strain、merge：`x (nm)`、`y (nm)`。
- FFT/mask：`qx (1/nm)`、`qy (1/nm)`。

## 4. 本地运行方法

### 4.1 进入环境

Windows PowerShell：

```powershell
cd "C:\ThermalLab\GPA Analysis\GPATool"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e .
pip install -r requirements.txt
```

如果已经有可用环境，只需：

```powershell
cd "C:\ThermalLab\GPA Analysis\GPATool"
.\.venv\Scripts\Activate.ps1
```

检查：

```bash
python --version
pytest -q
```

### 4.2 数据放置

正式样品组示例：

```text
data/raw/Sample01/
├─ Camera Ceta 630 kx 0000.dm3
├─ Camera Ceta 630 kx 0001.dm3
└─ Camera Ceta 630 kx 0002.dm3
```

reference 放在：

```text
data/reference/
```

需要根据实际数据修改的字段：

- `Sample01`：样品组文件夹名。
- `--data-root data/raw`：样品组所在根目录。
- `--reference-dir data/reference`：reference DM3 文件夹。
- `--a --b --gamma --theta`：实际晶格参数。
- `--mask-fwhm`：mask 对应实空间分辨率。

### 4.3 一键完成全流程

默认只导出 PNG：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export png
```

导出 NPY：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export npy
```

PNG 和 NPY 都导出，后续 merge 推荐使用：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export both
```

带关键参数的完整格式：

```bash
python gpa_group.py full Sample01 ^
  --data-root data/raw ^
  --reference-dir data/reference ^
  --output-root results ^
  --export both ^
  --a 5.20793 ^
  --b 3.68256 ^
  --gamma 90 ^
  --theta 0 ^
  --mask-fwhm 2.0 ^
  --truncate-sigma 3.0 ^
  --amplitude-threshold 0.15 ^
  --png-max-pixels 4000000
```

常用可选项：

```text
--export png|npy|both|none       默认 png
--a <float>                      |g1|, 1/nm
--b <float>                      |g2|, 1/nm
--gamma <float>                  g1 到 g2 的夹角, deg
--theta <float>                  +x 到 g1 的角度, deg
--mask-fwhm <float>              Gaussian mask 实空间 FWHM, nm
--truncate-sigma <float>         mask 截断倍数
--amplitude-threshold <float>    amplitude 有效阈值
--no-peak-refine                 不做峰位拟合
--search-radius <float>          峰位搜索半径, 1/nm
--reference-order 1|2|3          reference system model 多项式阶数
--with-relative-detrend          full 时额外执行 relative detrend
--skip-displacement-strain       跳过位移/应变
--png-max-pixels <int>           PNG 预览最大像素
```

### 4.4 分步命令

每个分步命令会自动计算必要前置步骤，但只导出当前步骤结果。

```bash
python gpa_group.py save_input_png Sample01 --data-root data/raw --output-root results
python gpa_group.py save_fft_png Sample01 --data-root data/raw --output-root results
python gpa_group.py save_mask_png Sample01 --data-root data/raw --output-root results --mask-fwhm 2.0
python gpa_group.py save_raw_phase_png Sample01 --data-root data/raw --output-root results
python gpa_group.py save_system_corrected_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
python gpa_group.py save_displacement_strain_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

保存 NPY 时把 `_png` 改成 `_npy`：

```bash
python gpa_group.py save_displacement_strain_npy Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

relative detrend 只有明确执行时才生成：

```bash
python gpa_group.py save_relative_detrended_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

### 4.5 拼接一组样品结果

strain 拼接需要 NPY 数组，推荐先运行：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export both
```

然后拼接：

```bash
python gpa_group.py merge Sample01 --output-root results --export png
```

同时导出 PNG 和 NPY：

```bash
python gpa_group.py merge Sample01 --output-root results --export both
```

拼接排序：

- 文件夹名末尾有数字时按数字从小到大，例如 `0000`、`0001`、`0002`。
- 没有数字时按自然排序。
- 当前测试数据中 `EtchCenter` 在左，`EtchEdge` 在右。

拼接内容：

- `merge_input_image`
- `merge_raw_epsilon_xx`
- `merge_raw_epsilon_yy`
- `merge_raw_epsilon_xy`
- `merge_system_corrected_epsilon_xx`
- `merge_system_corrected_epsilon_yy`
- `merge_system_corrected_epsilon_xy`

每个拼接目标会导出两张 PNG：

- `<name>.png`：拼接后的 mapping，不包含 colorbar。
- `<name>_colorbar.png`：单独的横向 colorbar。

像素高度不一致时默认底部对齐，缺失顶部区域使用最近邻填充：

```bash
python gpa_group.py merge Sample01 --output-root results --merge-fill nearest
```

保留 NaN：

```bash
python gpa_group.py merge Sample01 --output-root results --merge-fill nan
```

## 5. 文件输出结构

```text
results/
├─ reference/
│  ├─ reference_phi1_avg.png
│  ├─ reference_phi2_avg.png
│  ├─ reference_valid_avg.png
│  └─ reference_config_used.yaml
└─ Sample01/
   ├─ Camera Ceta 630 kx 0000/
   │  ├─ metadata.json
   │  ├─ config_used.yaml
   │  ├─ input_fft/
   │  ├─ raw/
   │  ├─ system_corrected/
   │  ├─ system_background/
   │  └─ relative_detrended/        # 仅明确执行 relative 时存在
   ├─ Camera Ceta 630 kx 0001/
   └─ Merge/
      ├─ merge_input_image.png
      ├─ merge_input_image_colorbar.png
      ├─ merge_raw_epsilon_xx.png
      ├─ merge_raw_epsilon_xx_colorbar.png
      ├─ merge_raw_epsilon_yy.png
      ├─ merge_raw_epsilon_xy.png
      ├─ merge_system_corrected_epsilon_xx.png
      ├─ merge_system_corrected_epsilon_yy.png
      ├─ merge_system_corrected_epsilon_xy.png
      ├─ merge_x_nm.npy
      ├─ merge_y_nm.npy
      └─ merge_metadata.json
```

每张图的类别文件夹：

- `input_fft/`：原始图像、FFT、mask。
- `raw/`：raw phase、raw displacement、raw strain。
- `system_corrected/`：system-corrected phase、displacement、strain。
- `system_background/`：被扣除的系统背景 phase、displacement、strain，用于 QC。
- `relative_detrended/`：可选 relative 结果。

PNG 和 NPY 不再分开建目录；选择 `--export both` 时同名 PNG/NPY 放在同一类别文件夹中。

## 6. 每次运行流程

`full` 流程：

1. 扫描样品组中的 DM3。
2. 读取图像、pixel size、FOV 和 metadata。
3. 计算物理实空间和倒易空间坐标。
4. 计算 FFT。
5. 构造 `g1_expected/g2_expected`。
6. 可选拟合 `g1_peak/g2_peak`。
7. 生成 Gaussian reciprocal mask。
8. 计算 Bragg fields、amplitude、wrapped/unwrapped raw phase。
9. 建立 valid mask。
10. 处理 reference DM3，得到平均 reference phase。
11. 建立 system displacement background model。
12. 对每张目标图计算 system-corrected phase。
13. 默认分别由 raw、system-corrected、system background phase 计算 displacement/strain/rotation。
14. 导出 PNG/NPY。

`full` 默认不执行 relative detrend。需要时使用 `--with-relative-detrend` 或单独执行 relative 命令。

`merge` 流程：

1. 读取每个视野结果文件夹。
2. 按文件名末尾数字排序。
3. 读取 input image 和 strain NPY。
4. 按底部对齐横向拼接。
5. 根据 metadata 中的 `dx_nm/dy_nm` 换算物理坐标。
6. 输出 mapping PNG 和单独 colorbar PNG。

## 7. 测试

```bash
python gpa_group.py full test --data-root data --reference-dir data/reference --output-root results/test_run --export both
python gpa_group.py merge test --output-root results/test_run --export png
pytest -q
```

## 8. 开源参考和许可证

参考：

- Hÿtch, Snoeck & Kilaas, Ultramicroscopy 74 (1998) 131–146。
- RosettaSciIO DigitalMicrograph reader。
- ncempy DM3 reader。
- scikit-image `unwrap_phase`。
- pyGPA 和 Strain++ 的公开 GPA 思路。
- Streamlit session state/button 文档。

代码未复制 GPL 项目源码。项目许可证见 `pyproject.toml` 中的 MIT 声明；第三方依赖遵守各自许可证。
