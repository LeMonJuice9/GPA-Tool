from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from gpa_phase_tool.calibration import build_system_model
from gpa_phase_tool.io_dm import read_dm3, scan_dm3
from gpa_phase_tool.models import GPAConfig, GVectorConfig, MaskConfig, OutputConfig, StageName
from gpa_phase_tool.pipeline import (
    ProcessingContext,
    context_from_image,
    export_results,
    run_batch,
    run_displacement_strain,
    run_fft,
    run_gvector_and_peaks,
    run_masks,
    run_raw_phase,
    run_relative_detrend,
    run_system_correction,
)
from gpa_phase_tool.plotting import fft_figure, heatmap_figure
from gpa_phase_tool.synthetic import synthetic_image_data_lattice


st.set_page_config(page_title="GPA 相位前处理", layout="wide")


def load_config() -> GPAConfig:
    path = Path("configs/default.yaml")
    return GPAConfig.from_yaml(path) if path.exists() else GPAConfig()


def init_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = load_config()
    if "files" not in st.session_state:
        st.session_state.files = []
    if "contexts" not in st.session_state:
        st.session_state.contexts = {}
    if "current_file" not in st.session_state:
        st.session_state.current_file = None
    if "system_model" not in st.session_state:
        st.session_state.system_model = None


def current_ctx() -> ProcessingContext | None:
    key = st.session_state.current_file
    if key is None:
        return None
    return st.session_state.contexts.get(str(key))


def release_large_arrays(ctx: ProcessingContext | None) -> None:
    if ctx is None:
        return
    keep = {"png_previews"}
    ctx.data = {key: value for key, value in ctx.data.items() if key in keep}


def show_states(ctx: ProcessingContext | None) -> None:
    stages = [s for s in StageName]
    if ctx is None:
        st.info("尚未读取当前文件。")
        return
    cols = st.columns(len(stages))
    colors = {"COMPLETED": "green", "WARNING": "orange", "FAILED": "red", "STALE": "gray", "RUNNING": "blue", "PENDING": "gray"}
    for col, stage in zip(cols, stages):
        status = ctx.states[stage].status.value
        col.markdown(f":{colors.get(status, 'gray')}[{stage.value}: {status}]")
    if any(s.error for s in ctx.states.values()):
        for stage, state in ctx.states.items():
            if state.error:
                st.error(f"{stage.value}: {state.error}")


def update_config_from_sidebar() -> GPAConfig:
    cfg: GPAConfig = st.session_state.config
    st.sidebar.header("默认参数")
    cfg.output.root = st.sidebar.text_input("输出目录", cfg.output.root)
    preview_max = st.sidebar.number_input("页面预览最大像素", min_value=100_000, max_value=4_000_000, value=int(cfg.output.streamlit_preview_max_pixels), step=100_000)
    png_max = st.sidebar.number_input("PNG 最大像素", min_value=200_000, max_value=16_000_000, value=int(cfg.output.png_max_pixels), step=200_000)
    cfg.output.streamlit_preview_max_pixels = int(preview_max)
    cfg.output.png_max_pixels = int(png_max)
    cfg.g_vectors = GVectorConfig(
        a_inv_nm=st.sidebar.number_input("a |g1| (1/nm)", value=float(cfg.g_vectors.a_inv_nm), format="%.6f"),
        b_inv_nm=st.sidebar.number_input("b |g2| (1/nm)", value=float(cfg.g_vectors.b_inv_nm), format="%.6f"),
        gamma_deg=st.sidebar.number_input("gamma (deg)", value=float(cfg.g_vectors.gamma_deg), format="%.3f"),
        theta_deg=st.sidebar.number_input("theta (deg)", value=float(cfg.g_vectors.theta_deg), format="%.3f"),
        mask_center_mode=st.sidebar.selectbox("mask center", ["peak", "expected", "manual"], index=["peak", "expected", "manual"].index(cfg.g_vectors.mask_center_mode)),
        reference_mode=st.sidebar.selectbox("phase reference", ["expected", "peak", "manual"], index=["expected", "peak", "manual"].index(cfg.g_vectors.reference_mode)),
        refine_peak=st.sidebar.checkbox("峰拟合", cfg.g_vectors.refine_peak),
        search_radius_inv_nm=st.sidebar.number_input("搜索半径 (1/nm)", value=float(cfg.g_vectors.search_radius_inv_nm), format="%.3f"),
        g1_peak=cfg.g_vectors.g1_peak,
        g2_peak=cfg.g_vectors.g2_peak,
        g1_manual=cfg.g_vectors.g1_manual,
        g2_manual=cfg.g_vectors.g2_manual,
    )
    cfg.mask = MaskConfig(
        spatial_resolution_fwhm_nm=st.sidebar.number_input("空间分辨率 FWHM (nm)", value=float(cfg.mask.spatial_resolution_fwhm_nm), format="%.3f"),
        truncate_sigma=st.sidebar.number_input("截断 sigma", value=float(cfg.mask.truncate_sigma), format="%.2f"),
    )
    cfg.phase.amplitude_threshold_relative = st.sidebar.slider("amplitude 阈值", 0.01, 0.8, float(cfg.phase.amplitude_threshold_relative), 0.01)
    cfg.output.save_png_preview = st.sidebar.checkbox("导出 PNG heatmap 预览", cfg.output.save_png_preview)
    release_after_export = st.sidebar.checkbox("导出后释放当前大数组缓存", True)
    st.session_state.release_after_export = release_after_export
    st.session_state.config = cfg
    return cfg


init_state()
cfg = update_config_from_sidebar()
st.title("DM3 原子像 GPA 相位前处理工具")

tabs = st.tabs(["文件与元数据", "FFT 与 g", "Mask 与 raw phase", "标准 Si 矫正", "每图 relative detrend", "批处理与导出"])

with tabs[0]:
    st.subheader("文件与元数据")
    folder = st.text_input("扫描文件夹", "data/test")
    recursive = st.checkbox("递归扫描", cfg.input.recursive)
    col1, col2, col3, col4 = st.columns(4)
    if col1.button("扫描文件夹"):
        st.session_state.files = [str(p) for p in scan_dm3(folder, cfg.input.pattern, recursive)]
    if col4.button("清除缓存"):
        st.session_state.contexts = {}
    files = st.session_state.files
    selected = st.selectbox("选择文件", files, index=0 if files else None, placeholder="先扫描或输入文件")
    manual = st.text_input("或输入本地 DM3 路径", selected or "")
    if manual:
        st.session_state.current_file = manual
    if col2.button("读取选中文件", disabled=not bool(manual)):
        with st.spinner("读取 DM3..."):
            image_data = read_dm3(manual)
            st.session_state.contexts[str(manual)] = context_from_image(image_data, cfg)
            st.session_state.current_file = manual
    if col3.button("读取全部", disabled=not bool(files)):
        progress = st.progress(0)
        for i, path in enumerate(files):
            try:
                st.session_state.contexts[str(path)] = context_from_image(read_dm3(path), cfg)
            except Exception as exc:
                st.warning(f"{Path(path).name} 读取失败: {exc}")
            progress.progress((i + 1) / len(files))
    ctx = current_ctx()
    show_states(ctx)
    if ctx:
        st.write(ctx.meta.model_dump(exclude={"original_metadata"}))
        st.plotly_chart(heatmap_figure(ctx.image_data.image, title="原始原子像", colorscale="Gray", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)

with tabs[1]:
    st.subheader("FFT 与 g")
    ctx = current_ctx()
    show_states(ctx)
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("计算 FFT", disabled=ctx is None):
        with st.spinner("计算 FFT..."):
            run_fft(ctx)
    if c2.button("拟合峰", disabled=ctx is None):
        with st.spinner("拟合 g peak..."):
            run_gvector_and_peaks(ctx)
    g1x = c3.number_input("人工 g1 qx", value=float(cfg.g_vectors.g1_manual[0]) if cfg.g_vectors.g1_manual else 0.0, format="%.5f")
    g1y = c4.number_input("人工 g1 qy", value=float(cfg.g_vectors.g1_manual[1]) if cfg.g_vectors.g1_manual else 0.0, format="%.5f")
    g2x = c3.number_input("人工 g2 qx", value=float(cfg.g_vectors.g2_manual[0]) if cfg.g_vectors.g2_manual else 0.0, format="%.5f")
    g2y = c4.number_input("人工 g2 qy", value=float(cfg.g_vectors.g2_manual[1]) if cfg.g_vectors.g2_manual else 0.0, format="%.5f")
    if st.button("应用人工峰坐标 / 保存参数", disabled=ctx is None):
        cfg.g_vectors.g1_manual = (g1x, g1y)
        cfg.g_vectors.g2_manual = (g2x, g2y)
        st.session_state.config = cfg
        st.success("参数已保存到 session；后续 mask/reference 可选择 manual。")
    if ctx and "fft" in ctx.data:
        markers = ctx.data.get("g", {})
        st.plotly_chart(fft_figure(ctx.data["fft"]["log_power"], ctx.data["fft"]["qx"], ctx.data["fft"]["qy"], markers=markers, max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        if "g" in ctx.data:
            st.json({k: np.asarray(v).tolist() for k, v in ctx.data["g"].items()})

with tabs[2]:
    st.subheader("Mask 与 raw phase")
    ctx = current_ctx()
    show_states(ctx)
    c1, c2, c3, c4, c5 = st.columns(5)
    if c1.button("预览 mask", disabled=ctx is None):
        with st.spinner("生成 mask..."):
            run_masks(ctx)
    if c2.button("计算 g1", disabled=ctx is None):
        with st.spinner("计算两张 raw phase 后显示 g1..."):
            run_raw_phase(ctx)
    if c3.button("计算 g2", disabled=ctx is None):
        with st.spinner("计算两张 raw phase 后显示 g2..."):
            run_raw_phase(ctx)
    if c4.button("计算两张 raw phase", disabled=ctx is None):
        with st.spinner("提取 Bragg 场和展开相位..."):
            run_raw_phase(ctx)
    if c5.button("运行 mask 敏感性", disabled=ctx is None):
        st.info("敏感性预览使用 0.8x/1.0x/1.2x FWHM，可在导出结果中比较 raw phase。")
    if ctx and "masks" in ctx.data:
        st.plotly_chart(heatmap_figure(ctx.data["masks"]["g1"], x=ctx.data["fft"]["qx"], y=ctx.data["fft"]["qy"], title="g1 Gaussian mask", colorscale="Gray", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
    if ctx and "raw_phase" in ctx.data:
        raw = ctx.data["raw_phase"]
        if st.button("导出 raw phase PNG heatmap", disabled=ctx is None):
            export_results(ctx)
            st.success(f"PNG 已导出到 {ctx.folder / '02_raw_phase' / 'png'}")
        a, b = st.columns(2)
        a.plotly_chart(heatmap_figure(raw["g1"]["wrapped"], title="g1 wrapped [-pi,pi]", colorscale="HSV", zmin=-np.pi, zmax=np.pi, max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        b.plotly_chart(heatmap_figure(raw["phi1_unwrapped"], title="g1 unwrapped", colorscale="HSV", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        a.plotly_chart(heatmap_figure(raw["g2"]["wrapped"], title="g2 wrapped [-pi,pi]", colorscale="HSV", zmin=-np.pi, zmax=np.pi, max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        b.plotly_chart(heatmap_figure(raw["valid_combined"].astype(float), title="valid combined", colorscale="Gray", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)

with tabs[3]:
    st.subheader("标准 Si 系统矫正")
    ctx = current_ctx()
    show_states(ctx)
    st.caption("导入的 reference phase 必须是 rad；若未展开，请取消“已 unwrap”，程序会先 unwrap。禁止插值 wrapped phase。")
    phi_a = st.file_uploader("phi_a reference (.npy)", type=["npy"], key="phi_a")
    phi_b = st.file_uploader("phi_b reference (.npy)", type=["npy"], key="phi_b")
    ref_dx = st.number_input("reference dx_nm", value=ctx.meta.dx_nm if ctx else 0.05, format="%.6f")
    ref_dy = st.number_input("reference dy_nm", value=ctx.meta.dy_nm if ctx else 0.05, format="%.6f")
    unwrapped = st.checkbox("reference 已 unwrap", True)
    order = st.number_input("低频多项式阶数", min_value=1, max_value=3, value=int(cfg.system_correction.polynomial_order))
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("构建背景模型", disabled=ctx is None or phi_a is None or phi_b is None):
        a = np.load(phi_a)
        b = np.load(phi_b)
        valid = np.isfinite(a) & np.isfinite(b)
        if "g" not in ctx.data:
            run_gvector_and_peaks(ctx)
        st.session_state.system_model = build_system_model(a, b, valid, ctx.data["g"]["g1_reference"], ctx.data["g"]["g2_reference"], ref_dx, ref_dy, int(order), already_unwrapped=unwrapped)
        st.success("背景模型已构建。")
    if c2.button("预览目标网格背景", disabled=ctx is None or st.session_state.system_model is None):
        from gpa_phase_tool.calibration import evaluate_system_displacement
        from gpa_phase_tool.phase import phase_from_displacement
        ux, uy, warnings = evaluate_system_displacement(st.session_state.system_model, ctx.image_data.image.shape, ctx.meta.dx_nm, ctx.meta.dy_nm, extrapolation="warn")
        st.plotly_chart(heatmap_figure(phase_from_displacement(ctx.data["g"]["g1_reference"], ux, uy), title="g1 system background", colorscale="HSV", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        for w in warnings:
            st.warning(w)
    if c3.button("应用当前文件", disabled=ctx is None or st.session_state.system_model is None):
        with st.spinner("应用系统矫正..."):
            run_system_correction(ctx, st.session_state.system_model)
    if c4.button("应用全部文件", disabled=st.session_state.system_model is None):
        for item in st.session_state.contexts.values():
            try:
                run_system_correction(item, st.session_state.system_model)
            except Exception as exc:
                st.warning(f"{item.meta.filename}: {exc}")
    if ctx and "system_corrected" in ctx.data:
        out = ctx.data["system_corrected"]
        if st.button("导出 system-corrected PNG heatmap", disabled=ctx is None):
            export_results(ctx)
            st.success(f"PNG 已导出到 {ctx.folder / '03_system_corrected' / 'png'}")
        st.plotly_chart(heatmap_figure(out["phi1_system_corrected_wrapped"], title="g1 system-corrected wrapped [-pi,pi]", colorscale="HSV", zmin=-np.pi, zmax=np.pi, max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)

with tabs[4]:
    st.subheader("每图 relative detrend")
    st.warning("relative，不是 absolute。该步骤只扣除每个视野自身的联合位移背景。")
    ctx = current_ctx()
    show_states(ctx)
    mode = st.selectbox("mode", ["none", "constant_only", "joint_affine_displacement", "joint_quadratic_displacement"], index=2)
    robust = st.selectbox("robust loss", ["huber", "sigma_clip", "none"], index=0)
    cfg.per_image_detrend.robust_loss = robust
    margin = st.slider("ROI 边界排除像素", 0, 200, 10)
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("更新 ROI", disabled=ctx is None):
        st.success("当前 ROI 使用 valid mask 并排除边界。")
    if c2.button("拟合联合位移背景", disabled=ctx is None):
        shape = ctx.image_data.image.shape
        roi = np.ones(shape, bool)
        if margin:
            roi[:margin, :] = roi[-margin:, :] = roi[:, :margin] = roi[:, -margin:] = False
        with st.spinner("拟合 relative detrend..."):
            run_relative_detrend(ctx, roi=roi, mode=mode)
    if c3.button("应用", disabled=ctx is None):
        export_results(ctx)
        st.success("relative/detrended 结果已导出。")
    if c4.button("撤销本步骤", disabled=ctx is None):
        ctx.data.pop("relative_detrended", None)
        st.info("已从当前 session 移除 detrend 结果。")
    if ctx and "relative_detrended" in ctx.data:
        d = ctx.data["relative_detrended"]
        if st.button("导出 relative/detrended PNG heatmap", disabled=ctx is None):
            export_results(ctx)
            st.success(f"PNG 已导出到 {ctx.folder / '04_relative_detrended' / 'png'}")
        st.plotly_chart(heatmap_figure(d.phi1_relative, title="g1 relative_affine_detrended", colorscale="HSV", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)

    st.divider()
    strain_source = st.selectbox("displacement/strain source", ["auto", "raw", "system_corrected", "relative_detrended"], index=0)
    if st.button("Calculate ux/uy, strain, rotation", disabled=ctx is None):
        with st.spinner("Calculating displacement, strain, and rotation..."):
            run_displacement_strain(ctx, source=strain_source)
            export_results(ctx)
        st.success(f"Displacement/strain exported to {ctx.folder / '05_displacement_strain'}")
    if ctx and "displacement_strain" in ctx.data:
        s = ctx.data["displacement_strain"]
        cux, cuy = st.columns(2)
        cux.plotly_chart(heatmap_figure(s.ux_nm, title="ux (nm)", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        cuy.plotly_chart(heatmap_figure(s.uy_nm, title="uy (nm)", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        cex, cey = st.columns(2)
        cex.plotly_chart(heatmap_figure(s.epsilon_xx, title="epsilon_xx", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        cey.plotly_chart(heatmap_figure(s.epsilon_yy, title="epsilon_yy", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        cs, cr = st.columns(2)
        cs.plotly_chart(heatmap_figure(s.epsilon_xy, title="epsilon_xy", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)
        cr.plotly_chart(heatmap_figure(s.rotation_xy, title="rotation_xy", colorscale="RdBu", max_pixels=cfg.output.streamlit_preview_max_pixels), use_container_width=True)

with tabs[5]:
    st.subheader("批处理与导出")
    ctx = current_ctx()
    show_states(ctx)
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    if c1.button("运行当前全部", disabled=ctx is None):
        with st.spinner("运行当前文件到 raw phase 并导出..."):
            run_raw_phase(ctx)
            export_results(ctx)
            if st.session_state.get("release_after_export", True):
                release_large_arrays(ctx)
    if c2.button("运行选中文件全部", disabled=ctx is None):
        run_raw_phase(ctx)
        export_results(ctx)
        if st.session_state.get("release_after_export", True):
            release_large_arrays(ctx)
    if c3.button("运行所有文件", disabled=not bool(st.session_state.files)):
        results = run_batch(st.session_state.files, cfg)
        for path, batch_ctx, error in results:
            if batch_ctx:
                st.session_state.contexts[str(path)] = batch_ctx
            if error:
                st.warning(f"{path.name}: {error}")
    if c4.button("导出当前", disabled=ctx is None):
        export_results(ctx)
        if st.session_state.get("release_after_export", True):
            release_large_arrays(ctx)
    if c5.button("导出全部", disabled=not bool(st.session_state.contexts)):
        for item in st.session_state.contexts.values():
            export_results(item)
    if c7.button("仅导出 PNG", disabled=ctx is None):
        previous_h5 = cfg.output.save_hdf5
        previous_npy = cfg.output.save_npy
        previous_png = cfg.output.save_png_preview
        cfg.output.save_hdf5 = False
        cfg.output.save_npy = False
        cfg.output.save_png_preview = True
        export_results(ctx)
        if st.session_state.get("release_after_export", True):
            release_large_arrays(ctx)
        cfg.output.save_hdf5 = previous_h5
        cfg.output.save_npy = previous_npy
        cfg.output.save_png_preview = previous_png
        st.success(f"PNG heatmap 已导出到 {ctx.folder}")
    if c6.button("重试失败", disabled=not bool(st.session_state.files)):
        for path in st.session_state.files:
            try:
                if str(path) not in st.session_state.contexts:
                    st.session_state.contexts[str(path)] = context_from_image(read_dm3(path), cfg)
                run_raw_phase(st.session_state.contexts[str(path)])
            except Exception as exc:
                st.warning(f"{Path(path).name}: {exc}")
    rows = []
    for path, item in st.session_state.contexts.items():
        row = {"文件": Path(path).name, "输出": str(item.folder)}
        for stage in StageName:
            row[stage.value] = item.states[stage].status.value
        rows.append(row)
    st.dataframe(rows, use_container_width=True)
    if ctx and ctx.data.get("png_previews"):
        st.caption("最近导出的 PNG heatmap")
        st.dataframe([{"PNG": p} for p in ctx.data["png_previews"]], use_container_width=True)
