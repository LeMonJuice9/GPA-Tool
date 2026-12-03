"""独立 GPA 入口；顶部开关只用于直接运行本文件。"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 直接运行或经总入口调用时不写 .pyc。

from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts" / "GPA"))
from result_paths import result_path
from core.flat_export import export_flat_context
from core.models import GPAConfig
from core.pipeline import (
    load_context, run_raw_phase, run_system_correction, run_self_correction,
    run_relative_detrend, run_displacement_strain, run_decomposed_displacement_strain,
)
from core.reference_average import build_average_reference_model
from core.self_correction import SelfReference

CONFIG_PATH = ROOT / "docs" / "gpa_configs" / "config.yaml"
SYSTEM_CORRECTED = False
SELF_CORRECTED = False
RELATIVE_DETRENDED = False


def _config(settings: dict[str, Any], output_root: Path) -> GPAConfig:
    gpa = settings["gpa"]
    values = {key: gpa[key] for key in ("g_vectors", "mask", "phase", "interface") if key in gpa}
    values["input"] = {key: settings["input"].get(key) for key in ("dx_nm", "dy_nm")}
    values["output"] = {"root": str(output_root), "layout": "flat", "save_hdf5": False,
                        "save_npy": True, "save_png_preview": True,
                        "png_max_pixels": int(gpa.get("png_max_pixels", 4_000_000)),
                        "strain_vmin": float(gpa.get("strain_vmin", -0.015)),
                        "strain_vmax": float(gpa.get("strain_vmax", 0.015))}
    return GPAConfig.model_validate(values)


def run_gpa_images(paths: list[Path], settings: dict[str, Any], output_root: Path,
                   *, numerical_root: Path | None = None) -> list[Path]:
    """Run each image independently; return per-image numerical/PNG folders."""
    if not paths:
        raise ValueError("no GPA input images")
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = _config(settings, output_root)
    options = settings["gpa"]
    system = bool(options.get("system_corrected", False))
    self_enabled = bool(options.get("self_corrected", False))
    relative = bool(options.get("relative_detrended", False))
    model = None
    if system:
        reference_dir = ROOT / options.get("reference_dir", "Data/reference")
        result = build_average_reference_model(reference_dir, cfg,
                    output_folder=output_root.parent / "Reference", save_png=True, save_npy=True)
        model = result.model
    self_reference = None
    if self_enabled:
        middle = load_context(paths[len(paths) // 2], cfg)
        run_raw_phase(middle, detect_interface=cfg.interface.enabled)
        if system:
            run_system_correction(middle, model)
            phase = middle.data["system_corrected"]
            p1, p2 = phase["phi1_system_corrected"], phase["phi2_system_corrected"]
            source = "system_corrected"
        else:
            phase = middle.data["raw_phase"]
            p1, p2 = phase["phi1_unwrapped"], phase["phi2_unwrapped"]
            source = "raw"
        self_reference = SelfReference(phi1=np.asarray(p1), phi2=np.asarray(p2),
             valid=np.asarray(middle.data["raw_phase"]["valid_combined"], dtype=bool),
             dx_nm=middle.meta.dx_nm, dy_nm=middle.meta.dy_nm,
             source_image=paths[len(paths)//2].name, phase_source=source)
    outputs = []
    for path in paths:
        print(f"GPA: {path.name}", flush=True)
        ctx = load_context(path, cfg)
        run_raw_phase(ctx, detect_interface=cfg.interface.enabled)
        if system:
            run_system_correction(ctx, model)
        if self_enabled:
            run_self_correction(ctx, self_reference)
        if relative:
            run_relative_detrend(ctx, roi=np.asarray(ctx.data["raw_phase"]["valid_combined"], dtype=bool))
        if system or self_enabled or relative:
            run_decomposed_displacement_strain(ctx)
        else:
            run_displacement_strain(ctx, source="raw")
        folder = output_root / path.stem
        export_flat_context(ctx, folder, save_png=True, save_npy=True,
                            png_max_pixels=cfg.output.png_max_pixels,
                            numerical_folder=(numerical_root / path.stem if numerical_root else None))
        outputs.append(folder)
    return outputs


def main(config_path: str | Path = CONFIG_PATH) -> list[Path]:
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if settings["workflow"] != "GPA1st":
        raise ValueError("independent GPA.py processes the original images; select GPA1st")
    settings["gpa"].update(system_corrected=SYSTEM_CORRECTED,
                           self_corrected=SELF_CORRECTED,
                           relative_detrended=RELATIVE_DETRENDED)
    paths = [ROOT / settings["input"]["folder"] / name for name in settings["input"]["files"]]
    results_root = result_path(settings["output"].get("root", "Results"), root_only=True)
    return run_gpa_images(paths, settings, results_root / settings["project_id"] / "Individual",
                          numerical_root=results_root / "HDF5" / "_working" / "GPA1st" /
                          settings["project_id"])


if __name__ == "__main__":
    print(main())
