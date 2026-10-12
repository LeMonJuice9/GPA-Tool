# DM3 GPA 相位、位移、应变处理工具

## Git 版本管理

本项目远程仓库为 `https://github.com/LeMonJuice9/GPA.git`。首次使用可检查本项目的 Git 身份和远程地址：

```bash
git config user.name "LeMonJuice9"
git config user.email "yxZhang1113@163.com"
git remote -v
```

每次迭代完成后使用以下流程记录并上传。提交说明应准确描述本次修改；认证使用 Git Credential Manager 或 GitHub personal access token，不要把密码/token 写入 README、脚本或配置文件。

```bash
git status
git add .
git commit -m "描述本次修改"
git log --oneline
git push origin main
```

开始新一轮修改前，工作区无未提交改动时可同步云端：

```bash
git pull --ff-only origin main
```

原始 DM3、`results/`、虚拟环境和缓存已由 `.gitignore` 排除，不会上传到 GitHub。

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

导出数值数据（兼容选项名 `npy`，实际格式为压缩 HDF5）：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export npy
```

PNG 和压缩 HDF5 都导出，后续 merge 推荐使用：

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
--export png|npy|both|none       默认 png；兼容名 npy 现表示压缩 HDF5
--a <float>                      |g1|, 1/nm
--b <float>                      |g2|, 1/nm
--gamma <float>                  g1 到 g2 的夹角, deg
--theta <float>                  +x 到 g1 的角度, deg
--mask-fwhm <float>              Gaussian mask 实空间 FWHM, nm
--truncate-sigma <float>         mask 截断倍数
--amplitude-threshold <float>    valid mask 幅值阈值；也可写 --valid-mask-threshold
--no-peak-refine                 不做峰位拟合
--search-radius <float>          峰位搜索半径, 1/nm
--reference-order 1|2|3          reference system model 多项式阶数
--with-relative-detrend          full 时额外执行 relative detrend
--with-self-correction           full 时执行可选的组内中间图 self correction（默认不执行）
--skip-self-correction           显式保持 self correction 关闭；不能与上一项同时使用
--self-phase-source system_corrected|raw
                                 self correction 使用的相位来源，默认 system_corrected
--mask-unwrapped-phase           用 valid_combined 处理 unwrapped phase
--keep-complete-unwrapped        保留完整 unwrapped phase（默认；与上一项互斥）
--interface-x-min <float>        分界线拟合 x 下限，默认 20 nm
--interface-x-max <float>        分界线拟合 x 上限，默认 40 nm
--strain-vmin <float>            应变 PNG colorbar 下限，默认 -0.015
--strain-vmax <float>            应变 PNG colorbar 上限，默认 0.015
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
python gpa_group.py save_self_corrected_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
python gpa_group.py save_displacement_strain_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

保存数值数据时把 `_png` 改成 `_npy`。为兼容既有命令，动作名保持不变，但实际写入各类别目录的压缩 `data.h5`：

```bash
python gpa_group.py save_displacement_strain_npy Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

relative detrend 只有明确执行时才生成：

```bash
python gpa_group.py save_relative_detrended_png Sample01 --data-root data/raw --reference-dir data/reference --output-root results
```

`full` 默认不执行 self correction。需要时加 `--with-self-correction`，程序从组内按文件名排序后的中间一张图建立一次 self reference，并把结果写入每张图的 `self_corrected/`。单独保存数值数据时仍使用兼容命令 `save_self_corrected_npy`。如需使用 raw phase 作为组内参考：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --with-self-correction --self-phase-source raw
```

unwrapped phase 默认不使用 valid mask，保留完整场。需要恢复更新前的 mask 展开方式时使用：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export both --mask-unwrapped-phase --valid-mask-threshold 0.15
```

启用后，非晶/低有效区可成为 NaN，但拟合分界线以下的整块晶体区会被强制保留，不再因局部 amplitude 小于阈值产生大量孔洞。每次运行只能选择 mask 或完整相位模式，不能同时传入 `--mask-unwrapped-phase` 和 `--keep-complete-unwrapped`。

### 4.5 拼接一组样品结果

strain 拼接需要数值数组，推荐先运行。每个类别的数组会集中存入一个 gzip 压缩的 `data.h5`，拼接时按数据集名称直接读取，不需要解压整个文件：

```bash
python gpa_group.py full Sample01 --data-root data/raw --reference-dir data/reference --output-root results --export both
```

然后拼接：

```bash
python gpa_group.py merge Sample01 --output-root results --export png
```

同时导出 PNG 和压缩 HDF5 数值数据：

```bash
python gpa_group.py merge Sample01 --output-root results --export both
```

只拼接应变场并保留适合后续 FEM 读取的 `Merge/merged_strain.h5`（推荐）：

```bash
python gpa_group.py merge Sample01 --output-root results --export both --merge-strain-only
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

默认先读取各图 `raw/interface.json`，把非晶/晶体分界线对齐到整组分界线 y 值的平均值，再拼接。`--merge-fill` 控制对齐后画布空白区域：

```bash
python gpa_group.py merge Sample01 --output-root results --merge-fill nearest
```

保留 NaN：

```bash
python gpa_group.py merge Sample01 --output-root results --merge-fill nan
```

如需复现旧版底部对齐，可显式指定：

```bash
python gpa_group.py merge Sample01 --output-root results --merge-alignment bottom
```

可选的“先拼位移、再计算整体应变”模块默认不执行。它读取各类别的 `data.h5`，默认使用 `system_corrected` 位移：

```bash
python gpa_group.py merge_displacement Sample01 --output-root results --export png
python gpa_group.py merge_displacement Sample01 --output-root results --export both --merge-displacement-source system_corrected
```

合并时可选择仅在 PNG 中隐藏分界线以上的非晶区；数值 HDF5 保持不变：

```bash
python gpa_group.py merge Sample01 --output-root results --export png --merge-remove-amorphous
```

还可在拼接前忽略每条接缝左右各 3 nm：第一张裁掉右侧，最后一张裁掉左侧，中间图同时裁掉左右两侧。默认不裁边：

```bash
python gpa_group.py merge Sample01 --output-root results --export both --merge-trim-seams
python gpa_group.py merge_displacement Sample01 --output-root results --export both --merge-trim-seams --merge-seam-trim-nm 3
```

两项可同时使用，并同时适用于直接拼接应变和“先拼位移再求应变”：

```bash
python gpa_group.py merge Sample01 --output-root results --export both --merge-remove-amorphous --merge-trim-seams
```

拼接和单图应变 PNG 默认统一使用 `[-0.015, 0.015]`，可通过 `--strain-vmin`、`--strain-vmax` 调整，颜色方案保持 `coolwarm`。

全部导出和拼接完成后，可一键清理指定样品的单图 HDF5/旧版 NPY 中间数据；PNG、JSON、共享 reference 缓存以及 `Merge*/merged_strain.h5` 保留：

```bash
python gpa_group.py clean_intermediate Sample01 --output-root results
```

旧版 `clean_npy` 命令仍可用于只删除遗留 NPY。共享 `reference_cache.npz` 不会被清理，后续仍可直接复用。

### 4.6 直接拼接原始 TEM 图像（不运行 GPA）

`stitch_raw` 是独立的低内存前置动作：按文件名排序逐张读取 DM3，只保留当前累计图和下一张图，利用相邻图的左右重叠区做平移配准、亮度线性匹配和融合。完成后立即写盘并退出，不计算 FFT、phase、位移或应变，也不执行 reference/background 处理。

```bash
python gpa_group.py stitch_raw Sample01 --data-root data/raw --output-root results --stitch-overlap-nm 10
```

重叠宽度不是 10 nm 时直接修改 `--stitch-overlap-nm`；程序默认在该值左右 `2 nm` 内搜索：

```bash
python gpa_group.py stitch_raw Sample01 --data-root data/raw --output-root results --stitch-overlap-nm 7.5 --stitch-overlap-tolerance-nm 1.5
```

只选择指定图片时重复使用 `--stitch-file`。例如只验证 0001 和 0002：

```bash
python gpa_group.py stitch_raw "TSV Last-20260928" --data-root data/raw --output-root results --stitch-file "0001.dm3" --stitch-file "0002.dm3" --stitch-overlap-nm 10
```

其他可选项：

```text
--stitch-max-vertical-shift-nm 5   允许的最大垂直平移
--stitch-min-correlation 0.65      低于该相关性时拒绝输出，避免晶格周期误配
--stitch-blend cosine              余弦权重平滑融合（默认）
--stitch-blend hard_seam           选择重叠区内最低差值的硬接缝
```

结果写入 `results/<sample>/StitchedRaw/`：

```text
stitched_tem.tif       # 无损 float32 数据，保存 nm 像素标尺
stitched_tem.png       # 降采样预览，不参与后续计算
stitch_metadata.json   # 每条接缝的重叠宽度、位移、相关性和亮度匹配参数
```

若任意相邻图未达到相关性阈值，程序不会写出错误的 TIFF/PNG，只保存 `stitch_failed.json` 记录输入参数和拒绝原因。

当前 RosettaSciIO/ncempy 的 DigitalMicrograph 插件只支持读取 DM3，不能可靠写出原生 DM3，因此不伪造 `.dm3` 文件。使用其正式支持的 float32 TIFF；标尺写法兼容 DigitalMicrograph/ImageJ，后续大图 GPA 也将直接读取该 TIFF。

## 5. 文件输出结构

```text
results/
├─ reference/
│  ├─ reference_phi1_avg.png
│  ├─ reference_phi2_avg.png
│  ├─ reference_valid_avg.png
│  ├─ reference_config_used.yaml
│  ├─ reference_cache.npz              # 平均相位、valid 与拟合模型的共享缓存
│  └─ reference_manifest.json          # 输入/参数哈希及共享缓存信息
└─ Sample01/
   ├─ Camera Ceta 630 kx 0000/
   │  ├─ metadata.json
   │  ├─ config_used.yaml
   │  ├─ input_fft/
   │  │  └─ data.h5                    # 本类别全部压缩数值数据
   │  ├─ raw/
   │  │  └─ data.h5
   │  ├─ system_corrected/
   │  │  └─ data.h5
   │  ├─ system_background/
   │  ├─ self_corrected/               # 组内中间图参考矫正结果
   │  └─ relative_detrended/        # 仅明确执行 relative 时存在
   ├─ Camera Ceta 630 kx 0001/
   ├─ StitchedRaw/                    # 可选：原始 DM3 重叠配准，不运行 GPA
   │  ├─ stitched_tem.tif
   │  ├─ stitched_tem.png
   │  └─ stitch_metadata.json
   ├─ Merge/
      ├─ merge_input_image.png
      ├─ merge_input_image_colorbar.png
      ├─ merge_raw_epsilon_xx.png
      ├─ merge_raw_epsilon_xx_colorbar.png
      ├─ merge_raw_epsilon_yy.png
      ├─ merge_raw_epsilon_xy.png
      ├─ merge_system_corrected_epsilon_xx.png
      ├─ merge_system_corrected_epsilon_yy.png
      ├─ merge_system_corrected_epsilon_xy.png
      ├─ merged_strain.h5              # 仅保留拼接后的各类应变场及坐标属性
      └─ merge_metadata.json
   └─ MergeDisplacement/               # 可选：拼位移后计算整体应变
```

每张图的类别文件夹：

- `input_fft/`：原始图像、FFT、mask。
- `raw/`：raw phase、raw displacement、raw strain。
- `system_corrected/`：system-corrected phase、displacement、strain。
- `system_background/`：被扣除的系统背景 phase、displacement、strain，用于 QC。
- `self_corrected/`：组内中间图作为一次性 reference 后的 phase、displacement、strain。
- `relative_detrended/`：可选 relative 结果。

PNG 与数值数据不再分开建目录；选择 `--export both` 时，PNG 和该类别唯一的压缩 `data.h5` 放在同一文件夹。可直接按名称读取某个数组：

```python
import h5py

with h5py.File("results/Sample01/Camera Ceta 630 kx 0000/raw/data.h5", "r") as f:
    epsilon_xx = f["strain_raw_epsilon_xx"][...]

with h5py.File("results/Sample01/Merge/merged_strain.h5", "r") as f:
    merged_epsilon_xx = f["merge_raw_epsilon_xx"][...]
    extent_nm = f.attrs["extent_nm"]
```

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
14. 导出 PNG/压缩 HDF5。

`full` 默认不执行 relative detrend。需要时使用 `--with-relative-detrend` 或单独执行 relative 命令。

补充规则：raw unwrapped phase 默认保留完整有限数值；只有显式传入 `--mask-unwrapped-phase` 才使用 `valid_combined`，且分界线以下晶体区不受该 mask 影响。`valid_combined` 继续用于质量评价、relative ROI 和在默认 `20 nm < x < 40 nm` 范围内拟合水平非晶/晶体分界线。reference 平均相位和 system model 只在 `results/reference/` 计算、存储一次，输入及参数未变化时直接命中缓存。`self_corrected` 默认不执行，需使用 `--with-self-correction`。

`merge` 流程：

1. 读取每个视野结果文件夹。
2. 按文件名末尾数字排序。
3. 从各类别压缩 `data.h5` 按名称读取所需 strain 数据集。
4. 按拟合的非晶/晶体分界线对齐到全组平均 y 值后横向拼接。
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

## 9. 一键清理中间数值数据

确认拼接完成后，删除指定样品的单图 `data.h5`、旧版 NPY 和临时数值文件，同时保留拼接后的 `Merge*/merged_strain.h5`：

```bash
python gpa_group.py clean_intermediate Sample01 --output-root results
```

只需清理旧版本遗留 NPY 时仍可使用兼容命令（不会删除共享 `reference_cache.npz`）：

```bash
python gpa_group.py clean_npy Sample01 --output-root results --include-reference-npy
```
