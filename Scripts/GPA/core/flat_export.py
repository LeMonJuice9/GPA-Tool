from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .export import save_heatmap_png, write_json
from .models import GPAConfig
from .pipeline import ProcessingContext
from .storage import H5_FILENAME, write_h5_values


def flat_sample_folder(output_root: str | Path, sample_id: str) -> Path:
    folder = Path(output_root) / sample_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def flat_image_folder(output_root: str | Path, sample_id: str, dm3_path: str | Path) -> Path:
    folder = flat_sample_folder(output_root, sample_id) / Path(dm3_path).stem
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _category_for_name(name: str) -> str:
    if name.startswith("input_") or name.startswith("fft_"):
        return "input_fft"
    if name.startswith("raw_") or name.startswith("strain_raw_"):
        return "raw"
    if name.startswith("system_phi") and "corrected" in name:
        return "system_corrected"
    if name.startswith("strain_system_corrected_"):
        return "system_corrected"
    if name.startswith("self_") or name.startswith("strain_self_corrected_"):
        return "self_corrected"
    if name.startswith("system_") or name.startswith("strain_system_background_"):
        return "system_background"
    if name.startswith("relative_") or name.startswith("strain_relative_"):
        return "relative_detrended"
    if name.startswith("strain_"):
        return "raw"
    return "qc"


def _save_category_h5(folder: Path, name: str, value: Any, written: list[str]) -> None:
    path = folder / H5_FILENAME
    datasets = write_h5_values(path, {name: value})
    if datasets and str(path) not in written:
        written.append(str(path))


def _save_png(
    folder: Path,
    name: str,
    value: Any,
    title: str,
    cmap: str,
    max_pixels: int,
    written: list[str],
    vmin=None,
    vmax=None,
    percentile=(1.0, 99.0),
    extent: tuple[float, float, float, float] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return
    path = folder / f"{name}.png"
    save_heatmap_png(
        path,
        np.asarray(value),
        title=title,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        max_pixels=max_pixels,
        percentile=percentile,
        extent=extent,
        xlabel=xlabel,
        ylabel=ylabel,
    )
    written.append(str(path))


def _flat_arrays(ctx: ProcessingContext) -> dict[str, tuple[Any, str, str, float | None, float | None, tuple[float, float]]]:
    arrays: dict[str, tuple[Any, str, str, float | None, float | None, tuple[float, float]]] = {
        "input_image": (ctx.image_data.image, "DM3 atom image", "gray", None, None, (0.2, 99.8)),
    }
    if "fft" in ctx.data:
        arrays["fft_log_power"] = (ctx.data["fft"]["log_power"], "FFT log power", "gray", None, None, (55.0, 99.95))
    if "masks" in ctx.data:
        arrays["fft_mask_g1"] = (ctx.data["masks"]["g1"], "g1 Gaussian mask", "gray", 0.0, 1.0, (0.0, 100.0))
        arrays["fft_mask_g2"] = (ctx.data["masks"]["g2"], "g2 Gaussian mask", "gray", 0.0, 1.0, (0.0, 100.0))
    if "raw_phase" in ctx.data:
        raw = ctx.data["raw_phase"]
        arrays.update(
            {
                "raw_g1_amplitude": (raw["g1"]["amplitude"], "g1 amplitude", "gray", None, None, (0.5, 99.5)),
                "raw_g2_amplitude": (raw["g2"]["amplitude"], "g2 amplitude", "gray", None, None, (0.5, 99.5)),
                "raw_g1_wrapped": (raw["g1"]["wrapped"], "g1 wrapped phase [-pi, pi]", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
                "raw_g2_wrapped": (raw["g2"]["wrapped"], "g2 wrapped phase [-pi, pi]", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
                "raw_g1_unwrapped": (raw["phi1_unwrapped"], "g1 unwrapped phase", "coolwarm", None, None, (1.0, 99.0)),
                "raw_g2_unwrapped": (raw["phi2_unwrapped"], "g2 unwrapped phase", "coolwarm", None, None, (1.0, 99.0)),
                "raw_valid_combined": (raw["valid_combined"], "valid combined mask", "gray", 0.0, 1.0, (0.0, 100.0)),
                "raw_phase_valid_mask": (raw["phase_valid_mask"], "mask applied to unwrapped phase", "gray", 0.0, 1.0, (0.0, 100.0)),
            }
        )
    if "system_corrected" in ctx.data:
        s = ctx.data["system_corrected"]
        arrays.update(
            {
                "system_phi1_system": (s["phi1_system"], "g1 system background", "coolwarm", None, None, (1.0, 99.0)),
                "system_phi2_system": (s["phi2_system"], "g2 system background", "coolwarm", None, None, (1.0, 99.0)),
                "system_phi1_corrected": (s["phi1_system_corrected"], "g1 system-corrected phase", "coolwarm", None, None, (1.0, 99.0)),
                "system_phi2_corrected": (s["phi2_system_corrected"], "g2 system-corrected phase", "coolwarm", None, None, (1.0, 99.0)),
                "system_phi1_corrected_wrapped": (s["phi1_system_corrected_wrapped"], "g1 system-corrected wrapped", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
                "system_phi2_corrected_wrapped": (s["phi2_system_corrected_wrapped"], "g2 system-corrected wrapped", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
            }
        )
    if "self_corrected" in ctx.data:
        s = ctx.data["self_corrected"]
        arrays.update(
            {
                "self_phi1_background": (s["phi1_self_background"], "g1 self background", "coolwarm", None, None, (1.0, 99.0)),
                "self_phi2_background": (s["phi2_self_background"], "g2 self background", "coolwarm", None, None, (1.0, 99.0)),
                "self_phi1_corrected": (s["phi1_self_corrected"], "g1 self-corrected phase", "coolwarm", None, None, (1.0, 99.0)),
                "self_phi2_corrected": (s["phi2_self_corrected"], "g2 self-corrected phase", "coolwarm", None, None, (1.0, 99.0)),
                "self_phi1_corrected_wrapped": (s["phi1_self_corrected_wrapped"], "g1 self-corrected wrapped", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
                "self_phi2_corrected_wrapped": (s["phi2_self_corrected_wrapped"], "g2 self-corrected wrapped", "coolwarm", -np.pi, np.pi, (0.0, 100.0)),
                "self_reference_overlap": (s["reference_overlap"], "self-reference overlap", "gray", 0.0, 1.0, (0.0, 100.0)),
            }
        )
    if "relative_detrended" in ctx.data:
        d = ctx.data["relative_detrended"]
        arrays.update(
            {
                "relative_phi1_background": (d.phi1_bg, "g1 relative background", "coolwarm", None, None, (1.0, 99.0)),
                "relative_phi2_background": (d.phi2_bg, "g2 relative background", "coolwarm", None, None, (1.0, 99.0)),
                "relative_phi1_detrended": (d.phi1_relative, "g1 relative detrended", "coolwarm", None, None, (1.0, 99.0)),
                "relative_phi2_detrended": (d.phi2_relative, "g2 relative detrended", "coolwarm", None, None, (1.0, 99.0)),
            }
        )
    if "displacement_strain" in ctx.data:
        ds = ctx.data["displacement_strain"]
        arrays.update(
            {
                "strain_ux_nm": (ds.ux_nm, "ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
                "strain_uy_nm": (ds.uy_nm, "uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
                "strain_epsilon_xx": (ds.epsilon_xx, "epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
                "strain_epsilon_yy": (ds.epsilon_yy, "epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
                "strain_epsilon_xy": (ds.epsilon_xy, "epsilon_xy", "coolwarm", None, None, (1.0, 99.0)),
                "strain_rotation_xy": (ds.rotation_xy, "rotation_xy", "coolwarm", None, None, (1.0, 99.0)),
            }
        )
    if "displacement_strain_decomposed" in ctx.data:
        for label, ds in ctx.data["displacement_strain_decomposed"].items():
            title_prefix = label.replace("_", " ")
            arrays.update(
                {
                    f"strain_{label}_ux_nm": (ds.ux_nm, f"{title_prefix} ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
                    f"strain_{label}_uy_nm": (ds.uy_nm, f"{title_prefix} uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
                    f"strain_{label}_epsilon_xx": (ds.epsilon_xx, f"{title_prefix} epsilon_xx", "coolwarm", None, None, (1.0, 99.0)),
                    f"strain_{label}_epsilon_yy": (ds.epsilon_yy, f"{title_prefix} epsilon_yy", "coolwarm", None, None, (1.0, 99.0)),
                    f"strain_{label}_epsilon_xy": (ds.epsilon_xy, f"{title_prefix} epsilon_xy", "coolwarm", None, None, (1.0, 99.0)),
                    f"strain_{label}_rotation_xy": (ds.rotation_xy, f"{title_prefix} rotation_xy", "coolwarm", None, None, (1.0, 99.0)),
                }
            )
    return arrays


def export_flat_context(
    ctx: ProcessingContext,
    folder: str | Path,
    *,
    save_png: bool,
    save_npy: bool,
    png_max_pixels: int,
    numerical_folder: str | Path | None = None,
    only_prefixes: tuple[str, ...] | None = None,
) -> list[str]:
    out = Path(folder)
    data_out = Path(numerical_folder) if numerical_folder is not None else out
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    write_json(out / "metadata.json", ctx.meta.model_dump())
    with open(out / "config_used.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(ctx.config.model_dump_json()), handle, sort_keys=False, allow_unicode=True)
    arrays = _flat_arrays(ctx)
    real_extent = (0.0, ctx.meta.fov_x_nm, 0.0, ctx.meta.fov_y_nm)
    reciprocal_extent = None
    if "fft" in ctx.data:
        qx = np.asarray(ctx.data["fft"]["qx"], dtype=float)
        qy = np.asarray(ctx.data["fft"]["qy"], dtype=float)
        reciprocal_extent = (float(np.nanmin(qx)), float(np.nanmax(qx)), float(np.nanmin(qy)), float(np.nanmax(qy)))
    for name, (value, title, cmap, vmin, vmax, percentile) in arrays.items():
        if only_prefixes and not name.startswith(only_prefixes):
            continue
        target = out / _category_for_name(name)
        target.mkdir(parents=True, exist_ok=True)
        if name.startswith("fft_") and reciprocal_extent is not None:
            extent = reciprocal_extent
            xlabel = "qx (1/nm)"
            ylabel = "qy (1/nm)"
        else:
            extent = real_extent
            xlabel = "x (nm)"
            ylabel = "y (nm)"
        if "epsilon_" in name:
            vmin = ctx.config.output.strain_vmin
            vmax = ctx.config.output.strain_vmax
        if save_npy:
            _save_category_h5(data_out / _category_for_name(name), name, value, written)
        if save_png:
            _save_png(target, name, value, title, cmap, png_max_pixels, written, vmin=vmin, vmax=vmax, percentile=percentile, extent=extent, xlabel=xlabel, ylabel=ylabel)
            if name == "raw_valid_combined" and "interface" in ctx.data.get("raw_phase", {}):
                interface = ctx.data["raw_phase"]["interface"]
                path = target / "raw_valid_combined.png"
                fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
                image = ax.imshow(np.asarray(value, dtype=float), origin="upper", cmap="gray", vmin=0.0, vmax=1.0, extent=real_extent, aspect="equal")
                ax.axhline(float(interface["y_nm"]), color="red", linewidth=1.5, label=f"interface y={float(interface['y_nm']):.3f} nm")
                ax.set_title("valid combined mask with amorphous/crystal interface")
                ax.set_xlabel("x (nm)")
                ax.set_ylabel("y (nm)")
                ax.legend(loc="best")
                fig.colorbar(image, ax=ax, shrink=0.86)
                fig.savefig(path, dpi=180)
                plt.close(fig)
    if "interface" in ctx.data.get("raw_phase", {}):
        write_json(out / "raw" / "interface.json", ctx.data["raw_phase"]["interface"])
        written.append(str(out / "raw" / "interface.json"))
    if "raw_phase" in ctx.data:
        write_json(
            out / "raw" / "phase_mask.json",
            {
                "applied": bool(ctx.data["raw_phase"]["phase_mask_applied"]),
                "amplitude_threshold_relative": ctx.config.phase.amplitude_threshold_relative,
                "crystal_region_below_interface_protected": bool(
                    ctx.data["raw_phase"]["phase_mask_applied"] and "interface" in ctx.data["raw_phase"]
                ),
            },
        )
        written.append(str(out / "raw" / "phase_mask.json"))
    if "self_corrected" in ctx.data:
        self_result = ctx.data["self_corrected"]
        write_json(
            out / "self_corrected" / "self_correction.json",
            {
                "reference_image": self_result["reference_image"],
                "phase_source": self_result["phase_source"],
                "phase_offset_g1_rad": self_result["phase_offset_g1_rad"],
                "phase_offset_g2_rad": self_result["phase_offset_g2_rad"],
                "warnings": self_result["warnings"],
            },
        )
        written.append(str(out / "self_corrected" / "self_correction.json"))
    return written


def export_reference_average(
    folder: str | Path,
    phi1: np.ndarray,
    phi2: np.ndarray,
    valid: np.ndarray,
    config: GPAConfig,
    *,
    save_png: bool,
    save_npy: bool,
    png_max_pixels: int,
    extent: tuple[float, float, float, float] | None = None,
) -> list[str]:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with open(out / "reference_config_used.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(config.model_dump_json()), handle, sort_keys=False, allow_unicode=True)
    payload = {
        "reference_phi1_avg": (phi1, "reference average phi1", "coolwarm", None, None, (1.0, 99.0)),
        "reference_phi2_avg": (phi2, "reference average phi2", "coolwarm", None, None, (1.0, 99.0)),
        "reference_valid_avg": (valid, "reference average valid mask", "gray", 0.0, 1.0, (0.0, 100.0)),
    }
    for name, (value, title, cmap, vmin, vmax, percentile) in payload.items():
        # The shared reference_cache.npz is the single canonical numerical copy.
        # Avoid duplicating the same large reference arrays in an export data.h5.
        if save_png:
            _save_png(
                out,
                name,
                value,
                title,
                cmap,
                png_max_pixels,
                written,
                vmin=vmin,
                vmax=vmax,
                percentile=percentile,
                extent=extent,
                xlabel="x (nm)" if extent is not None else None,
                ylabel="y (nm)" if extent is not None else None,
            )
    return written
