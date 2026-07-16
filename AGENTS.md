# GPA 相位前处理项目要求（供 Codex 读取）

## 1. 项目目标与边界

开发一套基于 Python 的 HRTEM 原子像 GPA 相位前处理工具，支持单个或批量 `.dm3` 文件，并提供 Streamlit 交互页面。

完整流程：

1. 读取 DM3 原子像、像素数、像素标尺和元数据；
2. 在物理倒易坐标 `1/nm` 下计算和显示 FFT；
3. 根据用户输入的 `a,b,gamma,theta` 构造 `g1,g2`；
4. 根据用户输入的实空间分辨率自动构造高斯型倒易空间 mask；
5. 逆 FFT 得到两个复 Bragg 场，计算 amplitude、wrapped phase 和 unwrapped phase；
6. 使用标准无应变 Si 的 `phi_a,phi_b` 建立稳定低频系统畸变模型，并矫正目标相位；
7. 对每个视野提供可选的、物理一致的联合仿射背景扣除，结果必须标为 relative/detrended；
8. 每个 DM3 建立独立结果文件夹，保存全部参数、中间数据、结果、状态和质量控制信息；
9. Streamlit 页面为每个关键步骤提供独立按键，并显示完成状态。

本阶段只做到 GPA 相位前处理。**不计算应变张量、rotation、stress，不做 FEM 或 eigenstrain 反演。** 代码需为后续扩展预留接口。

所有拍摄均属于同一校准组，因此不需要实现显微镜、相机、倍率或校准组匹配流程。

---

## 2. 科学与数值约定

### 2.1 坐标和单位

统一使用：

- 实空间：`nm`
- 倒易空间：`1/nm`
- 相位：`rad`
- 角度输入：`deg`，内部转 `rad`
- 物理 `+x`：图像向右
- 物理 `+y`：图像向上

NumPy 数组 row 向下，因此数组坐标与物理 `y` 必须显式转换。不得把正 row 直接当作物理 `+y`。

### 2.2 g 矢量定义

用户输入：

- `a_inv_nm = |g1|`
- `b_inv_nm = |g2|`
- `gamma_deg`：从 `g1` 逆时针转到 `g2` 的夹角
- `theta_deg`：从物理 `+x` 逆时针转到 `g1` 的夹角

定义：

\[
g_1=a\begin{bmatrix}\cos\theta\\\sin\theta\end{bmatrix},\qquad
g_2=b\begin{bmatrix}\cos(\theta+\gamma)\\\sin(\theta+\gamma)\end{bmatrix}
\]

界面可预填：

```yaml
a_inv_nm: 5.20793
b_inv_nm: 3.68256
gamma_deg: 90.0
theta_deg: 0.0
```

但不得写死。

### 2.3 必须区分三个量

每条反射分别保存：

- `g_expected`：由标准晶格输入得到的理想矢量；
- `g_peak`：实际 FFT 中亚像素拟合得到的峰中心；
- `g_reference`：相位解调使用的参考矢量。

推荐默认：

- mask 中心使用 `g_peak`；
- 绝对参考相位解调使用 `g_expected`；
- 另行输出以 `g_peak` 为参考的局部相对结果。

不得把 mask 中心和相位参考矢量混为一个变量。

### 2.4 相位约定

全项目统一采用：

\[
\phi_g(\mathbf r)=-2\pi\,\mathbf g\cdot\mathbf u(\mathbf r)
\]

符号约定需集中定义，并通过合成数据测试。不得在不同模块隐式改变符号。

### 2.5 原子像保护

默认禁止对原始原子像执行：

- 旋转；
- 重采样；
- 插值缩放；
- 锐化；
- 局部直方图增强；
- 强高通滤波。

可在分析副本上提供可选 Tukey 窗减小边界泄漏，但默认关闭，并保存参数及边界无效区。

---

## 3. 技术栈

- Python 3.11 或兼容性最好的稳定版本；
- Streamlit 作为交互页面；
- 核心算法模块与 UI 解耦；
- 使用类型注解和清晰异常类型。

推荐依赖：

- `numpy`, `scipy`, `pandas`
- `matplotlib`, `plotly`
- `scikit-image`
- `h5py`, `tifffile`
- `pyyaml`, `pydantic`
- `streamlit`
- DM3：优先 `RosettaSciIO`，失败时回退 `ncempy`
- 测试：`pytest`, `pytest-cov`

实现前参考：Hÿtch 等 GPA 经典论文、Strain++、RosettaSciIO、scikit-image `unwrap_phase`、pyGPA、Streamlit session state。遵守许可证；不得无说明复制 GPL 源码。

---

## 4. 建议项目结构

```text
gpa_phase_tool/
├─ pyproject.toml
├─ requirements.txt
├─ README.md
├─ AGENTS.md
├─ app.py
├─ configs/
│  ├─ default.yaml
│  └─ example_si.yaml
├─ src/gpa_phase_tool/
│  ├─ __init__.py
│  ├─ models.py
│  ├─ state.py
│  ├─ io_dm.py
│  ├─ coordinates.py
│  ├─ preprocessing.py
│  ├─ fft_tools.py
│  ├─ gvector.py
│  ├─ peak_fit.py
│  ├─ masks.py
│  ├─ bragg_field.py
│  ├─ phase.py
│  ├─ quality.py
│  ├─ calibration.py
│  ├─ detrend.py
│  ├─ plotting.py
│  ├─ export.py
│  ├─ pipeline.py
│  └─ exceptions.py
├─ tests/
│  ├─ test_coordinates.py
│  ├─ test_gvectors.py
│  ├─ test_fft_scale.py
│  ├─ test_mask_resolution.py
│  ├─ test_synthetic_phase.py
│  ├─ test_calibration_resample.py
│  ├─ test_detrend.py
│  └─ test_batch_output.py
└─ demo/synthetic_demo.py
```

允许调整文件名，但算法层、I/O 层、导出层、UI 层必须解耦。

---

## 5. 数据模型与状态

至少定义以下数据模型。

### `ImageMetadata`

- source path, filename, reader backend
- `nx, ny`
- `dx_nm, dy_nm`
- `fov_x_nm, fov_y_nm`
- 原始单位和原始 metadata
- acquisition date、magnification、voltage（若存在）
- 是否使用用户手动标尺

### `GVectorConfig`

- `a_inv_nm, b_inv_nm, gamma_deg, theta_deg`
- `g1_expected, g2_expected`
- `g1_peak, g2_peak`
- peak refinement 参数
- mask center mode
- reference mode

### `MaskConfig`

- spatial resolution FWHM，单位 nm
- `sigma_q`，单位 `1/nm`
- 截断倍数，默认 3
- 与零频/相邻峰重叠检查

### `StageState`

状态：

- `PENDING`
- `RUNNING`
- `COMPLETED`
- `WARNING`
- `FAILED`
- `STALE`

保存开始/结束时间、参数哈希、输出路径、warning、error traceback。参数变化后下游结果必须变为 `STALE`。

---

## 6. 详细处理流程

### Stage 1：读取单个或批量 DM3

支持：

- 多文件上传；
- 输入本地文件路径；
- 输入文件夹扫描 `*.dm3`；
- 可选递归扫描。

读取二维图像、像素数、像素标尺、FOV 和可用元数据。

检查：

- 数据必须为二维；
- `dx_nm,dy_nm > 0`；
- 单位必须可换算为 nm；
- 缺少标尺时界面阻止继续并要求手动输入；
- 不得静默猜测单位。

### Stage 2：实空间与倒易空间坐标

实空间：

\[
x_j=j d_x,\qquad y_i=(N_y-1-i)d_y
\]

FFT 频率：

\[
q_x=\mathrm{fftshift}[\mathrm{fftfreq}(N_x,d_x)]
\]

`q_y` 要处理数组行方向，最终绘图纵轴必须是物理 `qy` 向上。

\[
\Delta q_x=\frac{1}{N_xd_x},\qquad \Delta q_y=\frac{1}{N_yd_y}
\]

### Stage 3：FFT 衍射图

\[
F=\mathrm{fftshift}[\mathrm{fft2}(I)]
\]

显示：

\[
P=\log(1+|F|^2)
\]

要求：

- 横轴 `qx (1/nm)`、纵轴 `qy (1/nm)`；
- 等比例显示；
- 标记零频、`g_expected`、`g_peak` 和 mask 等值线；
- 悬停显示 `qx,qy,intensity`；
- 保存 complex FFT、log power 和坐标数组。

### Stage 4：g 矢量与亚像素峰拟合

检查：

- g1/g2 不共线；
- G 矩阵条件数合理；
- 目标频率在 Nyquist 内；
- 与零频及邻峰距离合理。

可选峰拟合：

1. 在 `g_expected` 附近物理搜索窗口找局部最大；
2. 二维高斯拟合或稳健质心；
3. 输出峰中心、峰宽、椭圆度、SNR、残差；
4. 拟合失败时允许退回 expected，但显示 warning；
5. UI 允许人工修正峰坐标。

显示：

\[
\Delta g=g_{peak}-g_{expected}
\]

并给出相对模长差和角度差。

### Stage 5：Gaussian mask

用户输入实空间分辨率 FWHM：

\[
L_{res}\ [nm]
\]

采用 FFT 核 `exp(2πiqx)` 时：

\[
\sigma_q=\frac{\sqrt{2\ln2}}{\pi L_{res}}
\]

mask：

\[
M_g=\exp\left[-\frac{(q_x-g_x)^2+(q_y-g_y)^2}{2\sigma_q^2}\right]
\]

默认在 `3 sigma` 外截断。

要求：

- 物理 q 空间中为圆形；
- 不使用硬圆孔后再 Gaussian blur；
- 显示名义实空间分辨率；
- 检查是否混入零频或邻峰；
- 提供 `0.8×/1.0×/1.2×` 敏感性预览。

### Stage 6：复 Bragg 场和 raw phase

\[
H_g^{carrier}=\mathrm{ifft2}\{\mathrm{ifftshift}[F M_g]\}
\]

解调：

\[
H_g=H_g^{carrier}\exp[-2\pi i(g_xx+g_yy)]
\]

计算：

\[
A_g=|H_g|,\qquad \phi_g^{wrapped}=\arg(H_g)
\]

对 g1/g2 保存：

- complex Bragg field；
- amplitude；
- wrapped phase；
- unwrapped phase；
- valid mask；
- unwrap 失败/残差区域。

wrapped phase 固定显示 `[-pi,pi]`，使用周期色图，不允许各图自动改变显示范围。

相位展开使用 `skimage.restoration.unwrap_phase` 或经测试的等效算法，只在有效连通区进行。数值 phase 保存为 HDF5/NPY/float TIFF，不得从 PNG 读取参与计算。

### Stage 7：质量 mask

至少组合：

- amplitude 相对阈值；
- 图像边界无效区；
- 用户手工 mask；
- 可选真空/非晶 mask。

保存 `valid_g1`, `valid_g2`, `valid_combined`。低 amplitude 区不得自动补成连续 phase。

### Stage 8：标准无应变 Si 低频系统畸变矫正

输入：

- `phi_a_reference`
- `phi_b_reference`

外部导入时必须包含：

- `dx_nm,dy_nm`
- phase 单位
- 是否已 unwrap
- 对应 g1/g2
- valid mask

**禁止直接插值 wrapped phase。**

流程：

1. 基准 phase unwrap；
2. 在有效区去除任意常数相位；
3. 联合求物理一致的系统位移场：

\[
\begin{bmatrix}\phi_a\\\phi_b\end{bmatrix}
=-2\pi
\begin{bmatrix}g_{1x}&g_{1y}\\g_{2x}&g_{2y}\end{bmatrix}
\begin{bmatrix}u_x\\u_y\end{bmatrix}
\]

4. 对 `ux,uy` 做稳健低频建模；
5. 默认提供 1–3 阶物理坐标多项式，默认 3 阶；可选平滑样条/规则网格插值；
6. 在目标图 nm 网格评估/插值 `u_sys`；
7. 投影回目标 phase：

\[
\phi_k^{sys}=-2\pi g_k\cdot u^{sys}
\]

8. 矫正：

\[
\phi_k^{syscorr}=\phi_k^{raw,unwrapped}-\phi_k^{sys}
\]

9. 生成 wrapped 预览：

\[
\phi_k^{syscorr,wrapped}=\arg(e^{i\phi_k^{syscorr}})
\]

不同像素数通过 nm 物理坐标处理。超出基准有效域时必须 warning；默认禁止静默外推。

保存基准模型、拟合/插值参数、`u_sys_x/u_sys_y`、两张系统背景 phase、矫正前后 phase 和 RMS 指标。

### Stage 9：每个视野自身背景处理

该步骤只生成相对结果，不声称唯一分离厚度、动态衍射或真实弯曲。

必须保留：

1. `raw`
2. `system_corrected`
3. `relative_affine_detrended`

默认不自动执行 detrend；只有用户点击后才生成。

模式：

- `none`
- `constant_only`
- `joint_affine_displacement`
- `joint_quadratic_displacement`（仅敏感性分析）

推荐 `joint_affine_displacement`。

不要分别任意拟合两张 phase 平面。拟合同一个位移背景：

\[
u^{bg}(r)=Ar+c
\]

并满足：

\[
\phi_k^{bg}=-2\pi g_k\cdot u^{bg}
\]

使用用户 ROI 与 `valid_combined`，采用 Huber loss 或迭代 sigma clipping。

\[
\phi_k^{relative}=\phi_k^{system-corrected}-\phi_k^{bg}
\]

文件名和 UI 必须包含 `relative` 或 `detrended`，不得标为 absolute。

ROI 支持矩形、数值边界、上传二值 mask；若 Streamlit/Plotly 支持，可加入框选。默认排除边界、低 amplitude、真空/非晶和用户指定孔壁区。若无可信参考区允许跳过。

### Stage 10：保存与导出

每个 DM3 独立文件夹：

```text
results/<dm3_stem>/
├─ metadata.json
├─ config_used.yaml
├─ stage_state.json
├─ processing.log
├─ results.h5
├─ 00_input/
├─ 01_fft/
├─ 02_raw_phase/
├─ 03_system_corrected/
├─ 04_relative_detrended/
└─ 05_qc/
```

保存 complex FFT、mask、complex Bragg field、amplitude、wrapped/unwrapped phase、valid masks、背景模型、ROI、拟合系数、残差、warning 和 QC。

数值优先 HDF5/NPY/float TIFF；PNG 仅预览。

---

## 7. 批处理要求

- 每个文件独立状态；
- 单文件失败不得终止批次；
- 可继续上次未完成任务；
- 参数未变可跳过完成阶段；
- 参数变化后下游标记 `STALE`；
- 可运行当前文件、选中文件、全部文件；
- 支持一键运行全部阶段。

状态表：

| 文件 | 读取 | FFT | g/峰 | mask | raw phase | Si矫正 | detrend | 保存 | warning/error |
|---|---|---|---|---|---|---|---|---|---|

---

## 8. Streamlit 页面要求

页面使用中文，变量名和日志可用英文。

### Tab 1：文件与元数据

按键：扫描文件夹、读取选中文件、读取全部、清除缓存。

显示文件表、图像、pixel size、FOV、metadata 和状态。

### Tab 2：FFT 与 g

输入 a、b、gamma、theta、搜索半径、峰拟合、mask center mode、reference mode。

按键：计算 FFT、拟合峰、应用人工峰坐标、保存参数。

显示交互 FFT、expected/peak、mask、数值差异。

### Tab 3：Mask 与 raw phase

输入空间分辨率、截断 sigma、amplitude threshold、unwrap 设置。

按键：预览 mask、计算 g1、计算 g2、计算两张 raw phase、运行 mask 敏感性。

显示 amplitude、wrapped/unwrapped phase、valid mask。

### Tab 4：标准 Si 矫正

选择/上传两张 reference phase，读取 pixel scale 和 g，设置低频模型。

按键：构建背景模型、预览目标网格背景、应用当前文件、应用全部文件。

显示基准 phase、系统位移模型、插值背景、矫正前后和外推 warning。

### Tab 5：每图相对 detrend

输入 mode、ROI、robust loss。

按键：更新 ROI、拟合联合位移背景、应用、撤销本步骤。

明确显示“relative，不是 absolute”。

### Tab 6：批处理与导出

按键：运行当前全部、运行选中文件全部、运行所有文件、导出当前、导出全部、重试失败。

显示总进度、阶段状态、日志、warning/error 和输出路径。

### 状态管理

- 使用 `st.session_state`；
- 同时持久化 `stage_state.json`；
- 长步骤显示 spinner/progress；
- 失败显示可理解错误并保存 traceback；
- 前置未完成时禁用下游按钮；
- completed 绿色、warning 黄色、failed 红色、stale 灰/橙色。

---

## 9. 默认配置

提供 `configs/default.yaml`：

```yaml
input:
  recursive: false
  pattern: "*.dm3"

coordinates:
  length_unit: "nm"
  reciprocal_unit: "1/nm"
  x_positive: "right"
  y_positive: "up"

g_vectors:
  a_inv_nm: 5.20793
  b_inv_nm: 3.68256
  gamma_deg: 90.0
  theta_deg: 0.0
  mask_center_mode: "peak"
  reference_mode: "expected"
  refine_peak: true
  search_radius_inv_nm: 0.35

mask:
  spatial_resolution_fwhm_nm: 2.0
  truncate_sigma: 3.0

phase:
  convention_sign: -1
  unwrap: true
  amplitude_threshold_relative: 0.15

system_correction:
  model: "joint_displacement_polynomial"
  polynomial_order: 3
  extrapolation: "forbid"

per_image_detrend:
  enabled_by_default: false
  mode: "joint_affine_displacement"
  robust_loss: "huber"

output:
  root: "./results"
  save_hdf5: true
  save_npy: true
  save_float_tiff: true
  save_png_preview: true
```

所有配置用 Pydantic 验证。

---

## 10. 可追溯性

保存：

- 软件和 Python 版本；
- 依赖版本；
- 输入 SHA-256；
- 配置快照；
- 用户修改的 peak/ROI；
- 各阶段参数和时间；
- warning/error；
- 输出清单。

相同输入和配置应数值一致。

---

## 11. 测试和验收

必须有数值测试，不能只写 UI。

### 合成晶格测试

- 理想无应变且参考一致：phase 近常数；
- 已知 g mismatch：得到预期线性 phase ramp；
- 已知 affine displacement：phase 梯度符号和量级正确；
- 局部 Gaussian displacement：局部 phase 正确；
- 改变像素数和 pixel size 后物理结果一致。

### 坐标与 FFT

- x/y、qx/qy 方向正确；
- 已知正弦波峰落在正确 `1/nm`；
- Nyquist 检查正确。

### mask

- `L_res -> sigma_q` 公式正确；
- 物理圆形、截断正确；
- 不同图像尺寸下物理宽度一致。

### 基准矫正

- 不同像素数/网格的合成 reference 和 target；
- 矫正后低频残差显著降低；
- 不产生 ±π 插值假边界；
- 超域时 warning/阻止。

### detrend

- affine 背景被去除；
- 局部扰动保留；
- 两张 phase 背景来自同一个位移场。

### 批处理

- 各 DM3 输出到独立目录；
- 单文件失败不影响其他文件；
- 状态持久化；
- 参数改变使下游 stale。

最低验收：

- `pytest` 全通过；
- 核心模块覆盖率目标 ≥80%；
- 无 DM3 时 synthetic demo 可完整运行；
- Streamlit 可启动；
- 每个关键步骤有按钮和状态；
- 核心流程不得留 `TODO/pass` 或假按钮；
- README 给出完整安装、启动和测试命令。

---

## 12. 性能与错误处理

- 避免重复复制大型 complex FFT；
- 可用 `st.cache_data`，缓存键包含输入 hash 和参数；
- 单文件异常捕获；
- 自动 fallback 必须 warning；
- 不得静默修改 g、标尺、单位或 phase sign；
- 无效区域使用 mask/NaN，不得美化填充。

---

## 13. 明确不实现

暂不实现：

- 应变、rotation、stress；
- FEM/eigenstrain；
- 自动删除所谓“厚度效应”；
- 自动把线性 phase ramp 判为伪影；
- 写回 DM3/DM4。

可预留接口，但不可伪装成已完成。

---

## 14. 最终交付物

1. 可运行 Python 项目；
2. Streamlit 页面；
3. 单文件和批处理；
4. README；
5. pyproject/requirements；
6. 默认 YAML；
7. 完整测试；
8. synthetic demo；
9. 输出目录示例；
10. 开源参考和许可证说明；
11. 测试结果摘要；
12. 已知限制。

README 应给出准确命令，例如：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
pip install -e .
streamlit run app.py
pytest -q
```
