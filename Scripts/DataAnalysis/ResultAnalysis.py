"""Tabular result-analysis entry for CSV and Excel files.

analyze_result(path, x_column, y_column, audit, fit, ...) reads one table;
audit needs sigma_column/std_column, whereas fitting needs only numeric x/y.
x_range and seam coordinates use the same length unit as x. Output is written
under Results/ResultAnalysis/<input-stem>/ unless output_root is supplied.
The source file is never modified.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts"))
from result_paths import result_path
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gpatool-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from DataAnalysis.outliers import flag_gaussian_outliers
from DataAnalysis.trend import fit_trends, predict_trends


# 独立运行时只修改这一段；每个文件可以是 CSV、XLSX 或 XLSM。
# 例如 ROOT / "Results" / "BentSi" / "DataAnalysis" / "WindowScan_..._initial_result.csv"
INPUT_FILES: list[str | Path] = []
ANALYSIS_OPTIONS = {
    "sheet": 0,                    # Excel 工作表序号或名称；CSV 忽略。
    "x_column": "Position_nm",     # 横坐标列名；x_range 等长度参数沿用其单位。
    "y_column": "GaussianMu",      # 要分析/拟合的数值列。
    "sigma_column": "GaussianSigma",
    "std_column": "Std",
    "audit": False,                # True 时须有 sigma/std 列；先审计再拟合。
    "fit": True,                   # False 可只做异常审计。
    "x_range": None,               # 例如 (20.0, 500.0)；每样品可分别设置。
    "seam_positions": None,        # 已知图像拼接线坐标列表。
    "seam_half_width": 0.0,
    "mu_spike_factor": None,       # 例如 5.0；None 表示不检查局部尖峰。
    "mu_spike_floor": 0.002,
    "local_window": 11,
    "sigma_factor": 2.0,
    "std_factor": 5.0,
    "split_x": None,               # 左右分界；None 为保留范围中点。
    "knot_spacing": None,          # 样条目标结点间距；None 为跨度的 1/8。
    "output_root": None,           # 默认 ROOT / "Results" / "ResultAnalysis"。
}
PER_FILE_OPTIONS: dict[str | Path, dict] = {}
# 多样品边界不同可按输入路径覆盖：
# PER_FILE_OPTIONS = {INPUT_FILES[0]: {"x_range": (20.0, 500.0)},
#                     INPUT_FILES[1]: {"x_range": (10.0, 800.0)}}


def _read_table(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xlsm"}:
        selected = int(sheet) if isinstance(sheet, str) and sheet.isdigit() else sheet
        try:
            return pd.read_excel(path, sheet_name=selected, engine="openpyxl")
        except ImportError as exc:
            raise ImportError("Excel input requires openpyxl; install project dependencies from pyproject.toml") from exc
    raise ValueError("supported input formats are .csv, .xlsx and .xlsm")


def _plot_result(original: pd.DataFrame, fitted: pd.DataFrame, output: Path,
                 x_column: str, y_column: str, info: dict) -> None:
    x = pd.to_numeric(original[x_column], errors="coerce").to_numpy(float)
    y = pd.to_numeric(original[y_column], errors="coerce").to_numpy(float)
    order = np.argsort(x)
    keep = fitted["Keep"].to_numpy(bool) if "Keep" in fitted else np.ones(len(x), dtype=bool)
    curves = [pd.to_numeric(fitted[name], errors="coerce").to_numpy(float)
              for name in ("LeftExpFit", "RightExpFit", "SmoothTrend")]
    displayed = np.concatenate([y[np.isfinite(y)], *(curve[np.isfinite(curve)] for curve in curves)])
    low, high = float(np.min(displayed)), float(np.max(displayed))
    pad = max(0.05 * (high - low), 1e-6)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, sharey=True, constrained_layout=True)
    axes[0].plot(x[order], y[order], color="0.75", lw=0.8, label="Source")
    axes[0].scatter(x[keep], y[keep], s=8, label="Retained")
    if np.any(~keep):
        axes[0].scatter(x[~keep], y[~keep], s=17, marker="x", label="Removed")
    axes[0].set_title("Source and audit")
    for ax in axes[1:]:
        for values, label in zip(curves, ("Left exponential", "Right exponential", "Robust spline")):
            ax.plot(x[order], values[order], lw=1.5, label=label)
        ax.axvline(info["split_x"], color="0.5", ls=":", lw=0.8)
    axes[1].set_title("Fitted trends")
    axes[2].scatter(x[keep], y[keep], s=8, label="Retained data")
    axes[2].set_title("Retained data and fitted trends")
    for ax in axes:
        ax.set_ylim(low - pad, high + pad)
        ax.set_ylabel(y_column)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=4)
    axes[2].set_xlabel(x_column)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def analyze_result(path: str | Path, *, sheet: str | int = 0,
                   x_column: str = "Position_nm", y_column: str = "GaussianMu",
                   sigma_column: str = "GaussianSigma", std_column: str = "Std",
                   audit: bool = False, fit: bool = True,
                   x_range: tuple[float, float] | None = None,
                   seam_positions: list[float] | None = None,
                   seam_half_width: float = 0.0,
                   mu_spike_factor: float | None = None, mu_spike_floor: float = 0.002,
                   local_window: int = 11, sigma_factor: float = 2.0,
                   std_factor: float = 5.0,
                   split_x: float | None = None, knot_spacing: float | None = None,
                   output_root: str | Path | None = None) -> dict:
    """Audit/clean and/or fit a table, returning paths and descriptive metrics."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not audit and not fit:
        raise ValueError("enable audit or fit")
    original = _read_table(source, sheet)
    destination = (Path(output_root) if output_root else ROOT / "Results" / "ResultAnalysis") / source.stem
    destination.mkdir(parents=True, exist_ok=True)
    result: dict = {"source": source, "output": destination}
    working = original
    if audit:
        flagged = flag_gaussian_outliers(
            original, x_range_nm=x_range, x_column=x_column, y_column=y_column,
            sigma_column=sigma_column, std_column=std_column,
            seam_positions_nm=seam_positions, seam_half_width_nm=seam_half_width,
            mu_spike_factor=mu_spike_factor, mu_spike_floor=mu_spike_floor,
            local_window=local_window, sigma_factor=sigma_factor, std_factor=std_factor,
        )
        audit_path = destination / f"{source.stem}_audit.csv"
        clean_path = destination / f"{source.stem}_cleaned.csv"
        flagged.to_csv(audit_path, index=False)
        flagged.loc[flagged.Keep].to_csv(clean_path, index=False)
        result.update(audit=audit_path, cleaned=clean_path, kept=int(flagged.Keep.sum()),
                      total=len(flagged))
        working = flagged.loc[flagged.Keep].copy()
    if fit:
        # Use only retained rows for optimization, then evaluate on original
        # coordinates so removed points remain visible in the audit panel.
        _, info = fit_trends(working, x_column=x_column, y_column=y_column,
                             split_x=split_x, knot_spacing=knot_spacing)
        combined = original.copy()
        combined["Keep"] = flagged.Keep.to_numpy(bool) if audit else True
        positions = pd.to_numeric(original[x_column], errors="coerce").to_numpy(float)
        for name, values in predict_trends(positions, info).items():
            combined[name] = values
        fit_path = destination / f"{source.stem}_fit.csv"
        plot_path = destination / f"{source.stem}_fit.png"
        combined.to_csv(fit_path, index=False)
        _plot_result(original, combined, plot_path, x_column, y_column, info)
        values = pd.to_numeric(working[y_column], errors="coerce").to_numpy(float)
        position = pd.to_numeric(working[x_column], errors="coerce").to_numpy(float)
        order = np.argsort(position)
        values = values[order]
        nband = max(2, len(values) // 10)
        start, end = float(np.nanmedian(values[:nband])), float(np.nanmedian(values[-nband:]))
        lines = [f"# {source.name} 趋势分析", "",
                 f"![审计、拟合及叠加]({plot_path.name})", "",
                 f"- 输入列：x=`{x_column}`，y=`{y_column}`；拟合点数 {info['n_fit']}，横坐标范围 {info['x_min']:.6g}–{info['x_max']:.6g}。",
                 f"- 首末各约 10% 保留点的 y 中位数：{start:.6g} → {end:.6g}；净变化 {end-start:+.6g}。",
                 f"- 左右分界：x={info['split_x']:.6g}。左右各拟合 y(d)=c+A exp(-d/τ)，d 从各自端点向中心增加。",
                 f"- 左侧：c={info['left']['c']:.6g}，A={info['left']['a']:+.6g}，τ={info['left']['tau']:.6g}，R²={info['left']['r2']:.4g}，RMSE={info['left']['rmse']:.4g}。",
                 f"- 右侧：c={info['right']['c']:.6g}，A={info['right']['a']:+.6g}，τ={info['right']['tau']:.6g}，R²={info['right']['r2']:.4g}，RMSE={info['right']['rmse']:.4g}。",
                 f"- 全域稳健样条的描述性 R²={info['smooth_r2']:.4g}。左右曲线不强制对称或中点连续；τ 只有在单侧数据确实符合指数时才可作经验变化尺度。",
                 "", "这些曲线只描述输入 y 列的空间变化。单窗口高斯分布质量与空间指数拟合是不同的检验；材料机制、孔边真实距离和应力需结合原图与标尺判断。"]
        if audit:
            counts = flagged.loc[~flagged.Keep, "OutlierReason"].value_counts()
            lines[4:4] = [f"- 异常审计：保留 {result['kept']}/{result['total']} 行；详见 [{audit_path.name}]({audit_path.name})。"]
            lines.extend(["", "## 剔除原因及行数", ""] + [f"- {reason}: {count}" for reason, count in counts.items()])
        report_path = destination / f"{source.stem}_趋势分析.md"
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result.update(fit=fit_path, plot=plot_path, report=report_path,
                      metrics={key: value for key, value in info.items() if key != "_spline"})
    return result


def analyze_results(paths: list[str | Path], **kwargs) -> list[dict]:
    """Run the same tabular postprocessing settings on several files."""
    return [analyze_result(path, **kwargs) for path in paths]


def main() -> list[dict]:
    """Run the file-top table selection from a Python editor."""
    if not INPUT_FILES:
        raise ValueError("先在 ResultAnalysis.py 顶部的 INPUT_FILES 填入 CSV/Excel 文件")
    results = []
    for path in INPUT_FILES:
        options = {**ANALYSIS_OPTIONS, **PER_FILE_OPTIONS.get(path, {})}
        options["output_root"] = result_path(options.get("output_root") or "Results/ResultAnalysis")
        results.append(analyze_result(path, **options))
    return results


if __name__ == "__main__":
    for item in main():
        print(item["output"])
