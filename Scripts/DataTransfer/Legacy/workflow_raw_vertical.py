"""Run the requested raw-only GPA workflow for SiGe-Center-20261026.

The vertical mosaic intentionally performs no registration or correction.  Its
physical order is fixed: bottom at the lowest y, mid in the middle, and top at
the highest y.  Since NumPy row 0 is the displayed/physical top, stacked data
are written in the order top, mid, bottom.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SIGE_DIR = ROOT
RESULTS_DIR = ROOT / "Results" / "SiGe-Center-20261026"
VIEWS_DIR = RESULTS_DIR / "views"
STITCHED_DIR = RESULTS_DIR / "merge"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
WORKING_DIR = RESULTS_DIR / "qc"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from analysis import H5StrainReader, line_scan, region_statistic, surface_avg, window_scan
from core.export import save_heatmap_png
from core.flat_export import export_flat_context
from core.models import GPAConfig
from core.pipeline import load_context, run_displacement_strain, run_raw_phase


RAW_DATASET_NAMES = (
    "raw_g1_amplitude",
    "raw_g2_amplitude",
    "raw_g1_wrapped",
    "raw_g2_wrapped",
    "raw_g1_unwrapped",
    "raw_g2_unwrapped",
    "raw_valid_combined",
    "raw_phase_valid_mask",
    "strain_ux_nm",
    "strain_uy_nm",
    "strain_epsilon_xx",
    "strain_epsilon_yy",
    "strain_epsilon_xy",
    "strain_rotation_xy",
)


STITCHED_PNG_SPECS = {
    "raw_g1_amplitude": ("g1 raw amplitude", "gray", None, None, (0.5, 99.5)),
    "raw_g2_amplitude": ("g2 raw amplitude", "gray", None, None, (0.5, 99.5)),
    "raw_g1_wrapped": ("g1 raw wrapped phase [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
    "raw_g2_wrapped": ("g2 raw wrapped phase [-pi, pi]", "hsv", -np.pi, np.pi, (0.0, 100.0)),
    "raw_g1_unwrapped": ("g1 raw unwrapped phase", "hsv", None, None, (1.0, 99.0)),
    "raw_g2_unwrapped": ("g2 raw unwrapped phase", "hsv", None, None, (1.0, 99.0)),
    "raw_valid_combined": ("raw valid mask", "gray", 0.0, 1.0, (0.0, 100.0)),
    "strain_ux_nm": ("raw ux displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
    "strain_uy_nm": ("raw uy displacement (nm)", "coolwarm", None, None, (1.0, 99.0)),
    "strain_epsilon_xx": ("raw epsilon_xx", "coolwarm", -0.015, 0.015, (1.0, 99.0)),
    "strain_epsilon_yy": ("raw epsilon_yy", "coolwarm", -0.015, 0.015, (1.0, 99.0)),
    "strain_epsilon_xy": ("raw epsilon_xy", "coolwarm", -0.015, 0.015, (1.0, 99.0)),
    "strain_rotation_xy": ("raw rotation_xy", "coolwarm", None, None, (1.0, 99.0)),
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        result = yaml.safe_load(handle) or {}
    if not isinstance(result, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return result


def _raw_only_config(settings: dict[str, Any]) -> GPAConfig:
    g = settings["g_vectors"]
    mask = settings["mask"]
    phase = settings["phase"]
    interface = settings["interface"]
    output = settings["output"]
    config = GPAConfig.model_validate(
        {
            "input": {"dx_nm": settings.get("dx_nm"), "dy_nm": settings.get("dy_nm")},
            "g_vectors": g,
            "mask": mask,
            "phase": phase,
            "interface": interface,
            "output": {
                "root": str(WORKING_DIR),
                "layout": "flat",
                "save_hdf5": False,
                "save_npy": True,
                "save_png_preview": True,
                "png_max_pixels": int(output["png_max_pixels"]),
                "strain_vmin": float(output["strain_vmin"]),
                "strain_vmax": float(output["strain_vmax"]),
            },
            # These flags are recorded for traceability.  No corresponding
            # correction function is ever called in this script.
            "system_correction": {"extrapolation": "forbid"},
            "self_correction": {"enabled_by_default": False},
            "per_image_detrend": {"enabled_by_default": False},
        }
    )
    return config


def _view_label(filename: str) -> str:
    token = filename.lower()
    for label in ("bottom", "mid", "top"):
        if label in token:
            return label
    raise ValueError(f"view filename must identify bottom, mid, or top: {filename}")


def _process_views(settings: dict[str, Any], config: GPAConfig) -> dict[str, Path]:
    input_dir = (ROOT / settings["input_dir"]).resolve()
    filenames = list(settings["views_bottom_to_top"])
    if len(filenames) != 3 or {_view_label(item) for item in filenames} != {"bottom", "mid", "top"}:
        raise ValueError("views_bottom_to_top must contain exactly one bottom, one mid, and one top image")

    outputs: dict[str, Path] = {}
    for filename in filenames:
        source = input_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f"DM3 input missing: {source}")
        label = _view_label(filename)
        print(f"[{label}] raw GPA: {source.name}", flush=True)
        ctx = load_context(source, config)
        run_raw_phase(ctx, detect_interface=True)
        run_displacement_strain(ctx, source="raw")
        out = VIEWS_DIR / label
        if out.exists():
            shutil.rmtree(out)
        written = export_flat_context(
            ctx,
            out,
            save_png=True,
            save_npy=True,
            png_max_pixels=config.output.png_max_pixels,
            only_prefixes=None,
        )
        # Copy the stage records from the separate processing-context folder.
        context_folder = WORKING_DIR / source.stem
        for name in ("metadata.json", "config_used.yaml", "stage_state.json"):
            source_file = context_folder / name
            if source_file.exists() and not (out / name).exists():
                shutil.copy2(source_file, out / name)
        outputs[label] = out
        print(f"  wrote {len(written)} raw-only artifacts: {out}", flush=True)
    return outputs


def _read_view_metadata(folder: Path) -> dict[str, Any]:
    with (folder / "metadata.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_view_arrays(folder: Path) -> dict[str, np.ndarray]:
    path = folder / "raw" / "data.h5"
    if not path.is_file():
        raise FileNotFoundError(f"raw numerical output missing: {path}")
    with h5py.File(path, "r") as handle:
        missing = [name for name in RAW_DATASET_NAMES if name not in handle]
        if missing:
            raise KeyError(f"{path} missing required raw datasets: {missing}")
        return {name: np.asarray(handle[name][...]) for name in RAW_DATASET_NAMES}


def _stack_vertical(view_folders: dict[str, Path], settings: dict[str, Any]) -> Path:
    # NumPy row 0 is top.  The requested physical sequence bottom -> mid -> top
    # therefore maps to this row order: top, mid, bottom.
    ordered_top_to_bottom = ("top", "mid", "bottom")
    metadata = {label: _read_view_metadata(view_folders[label]) for label in ordered_top_to_bottom}
    arrays = {label: _read_view_arrays(view_folders[label]) for label in ordered_top_to_bottom}

    dx_values = [float(metadata[label]["dx_nm"]) for label in ordered_top_to_bottom]
    dy_values = [float(metadata[label]["dy_nm"]) for label in ordered_top_to_bottom]
    if not (
        np.allclose(dx_values, dx_values[0], rtol=1e-8, atol=1e-12)
        and np.allclose(dy_values, dy_values[0], rtol=1e-8, atol=1e-12)
    ):
        raise ValueError(f"vertical stacking requires identical pixel sizes; dx={dx_values}, dy={dy_values}")
    widths = [next(iter(arrays[label].values())).shape[1] for label in ordered_top_to_bottom]
    if len(set(widths)) != 1:
        raise ValueError(f"vertical stacking requires identical widths; got {widths}")

    STITCHED_DIR.mkdir(parents=True, exist_ok=True)
    output = STITCHED_DIR / "raw_vertical_stack.h5"
    output.unlink(missing_ok=True)
    dx_nm, dy_nm = dx_values[0], dy_values[0]
    height_px = sum(next(iter(arrays[label].values())).shape[0] for label in ordered_top_to_bottom)
    width_px = widths[0]
    with h5py.File(output, "w") as handle:
        handle.attrs["format"] = "SiGe raw-only vertical GPA stack"
        handle.attrs["stacking_method"] = "direct vertical concatenation; no registration, interpolation, blending, or correction"
        handle.attrs["physical_order_bottom_to_top"] = json.dumps(["bottom", "mid", "top"])
        handle.attrs["array_row_order_top_to_bottom"] = json.dumps(list(ordered_top_to_bottom))
        handle.attrs["dx_nm"] = dx_nm
        handle.attrs["dy_nm"] = dy_nm
        handle.attrs["extent_nm"] = np.asarray([0.0, width_px * dx_nm, 0.0, height_px * dy_nm], dtype=float)
        handle.attrs["source"] = "raw"
        for name in RAW_DATASET_NAMES:
            stacked = np.vstack([arrays[label][name] for label in ordered_top_to_bottom])
            handle.create_dataset(name, data=stacked, compression="gzip", compression_opts=4, shuffle=True)
        # Names below are the canonical raw-source names accepted by DataAnalysis.
        for component in ("epsilon_xx", "epsilon_yy", "epsilon_xy"):
            source_name = f"strain_{component}"
            handle.create_dataset(
                f"merge_raw_{component}",
                data=np.vstack([arrays[label][source_name] for label in ordered_top_to_bottom]),
                compression="gzip",
                compression_opts=4,
                shuffle=True,
            )
        # The top-view interface becomes the exterior/reference interface of the
        # complete vertical stack.  It is an analysis ROI coordinate only, not a
        # phase or displacement correction.
        interface_file = view_folders["top"] / "raw" / "interface.json"
        if interface_file.exists():
            with interface_file.open("r", encoding="utf-8") as handle_json:
                interface = json.load(handle_json)
            below_top_px = sum(next(iter(arrays[label].values())).shape[0] for label in ("mid", "bottom"))
            handle.attrs["interface_y_nm"] = float(interface["y_nm"]) + below_top_px * dy_nm
            handle.attrs["interface_source"] = "top view raw valid-mask fit, shifted after direct stacking"

    stack_metadata = {
        "status": "COMPLETED",
        "method": "direct vertical concatenation",
        "corrections_applied": [],
        "registration_applied": False,
        "interpolation_applied": False,
        "blending_applied": False,
        "physical_order_bottom_to_top": ["bottom", "mid", "top"],
        "array_row_order_top_to_bottom": list(ordered_top_to_bottom),
        "shape": [height_px, width_px],
        "dx_nm": dx_nm,
        "dy_nm": dy_nm,
        "input_views": {label: str(view_folders[label]) for label in ("bottom", "mid", "top")},
    }
    with (STITCHED_DIR / "stack_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(stack_metadata, handle, ensure_ascii=False, indent=2)
    return output


def _render_stitched_pngs(stitched: Path, max_pixels: int) -> list[Path]:
    """Render PNG previews from the unmodified vertically concatenated arrays."""
    output_dir = STITCHED_DIR / "png"
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with h5py.File(stitched, "r") as handle:
        extent = tuple(float(value) for value in handle.attrs["extent_nm"])
        for name, (title, cmap, vmin, vmax, percentile) in STITCHED_PNG_SPECS.items():
            path = output_dir / f"{name}.png"
            save_heatmap_png(
                path,
                np.asarray(handle[name][...]),
                title=title,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                percentile=percentile,
                max_pixels=max_pixels,
                extent=extent,
                xlabel="x (nm)",
                ylabel="y (nm)",
            )
            written.append(path)
    with (output_dir / "png_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source": str(stitched),
                "method": "PNG preview rendered directly from the raw vertical stack; no registration or correction",
                "outputs": [str(path) for path in written],
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return written


def _run_analysis(stitched: Path, settings: dict[str, Any]) -> list[str]:
    analysis = settings["analysis"]
    reader = H5StrainReader(stitched)
    components = list(analysis["components"])
    modes = set(analysis.get("modes", ("line_scan", "surface_avg", "region_statistic", "window_scan")))
    unsupported = modes - {"line_scan", "surface_avg", "region_statistic", "window_scan"}
    if unsupported:
        raise ValueError(f"unsupported analysis mode(s): {sorted(unsupported)}")
    configured_x_range = analysis.get("x_range_nm", "full")
    written: list[Path] = []
    window_actual_x_nm: dict[str, float] = {}
    for component in components:
        x_min, x_max, y_min, y_max = reader.coordinate_bounds("raw", component)
        if configured_x_range == "full":
            selected_x_min, selected_x_max = x_min, x_max
        elif isinstance(configured_x_range, list) and len(configured_x_range) == 2:
            selected_x_min, selected_x_max = (float(configured_x_range[0]), float(configured_x_range[1]))
        else:
            raise ValueError("analysis.x_range_nm must be 'full' or [x_min_nm, x_max_nm]")
        if selected_x_min > selected_x_max:
            raise ValueError("analysis.x_range_nm requires x_min_nm <= x_max_nm")
        if "line_scan" in modes:
            written += line_scan(
                reader,
                ANALYSIS_DIR,
                "raw_vertical_stack",
                source="raw",
                component=component,
                x1_nm=selected_x_min,
                x2_nm=selected_x_max,
                y1_nm=y_min,
                y2_nm=y_max,
                average_direction="x",
            )
        info = reader.field_info("raw", component)
        if "surface_avg" in modes:
            if info.interface_y_nm is None:
                raise ValueError("SurfaceAvg requires a fitted top-view interface")
            written += surface_avg(
                reader,
                ANALYSIS_DIR,
                "raw_vertical_stack",
                source="raw",
                component=component,
                x1_nm=selected_x_min,
                x2_nm=selected_x_max,
                thickness_nm=float(analysis["thickness_nm"]),
            )
        if "region_statistic" in modes:
            if info.interface_y_nm is None:
                raise ValueError("RegionStatistic requires a fitted top-view interface")
            region_y_min_nm = analysis.get("region_y_min_nm")
            written += region_statistic(
                reader,
                ANALYSIS_DIR,
                "raw_vertical_stack",
                source="raw",
                component=component,
                x1_nm=selected_x_min,
                x2_nm=selected_x_max,
                y1_nm=None if region_y_min_nm is None else float(region_y_min_nm),
                thickness_nm=None if region_y_min_nm is not None else float(analysis["thickness_nm"]),
                direction=str(analysis["region_direction"]),
                k=int(analysis["region_count"]),
                nbin=int(analysis["histogram_bins"]),
            )
        window_settings = analysis.get("window_scan")
        if "window_scan" in modes and window_settings:
            # Convert user-requested x=20 nm to the exact pixel-center position
            # used by H5StrainReader. This selects one vertical pixel column and
            # avoids silently expanding the requested x location into a band.
            x_index = int(np.clip(np.rint((float(window_settings["x_nm"]) - x_min) / info.dx_nm), 0, info.shape[1] - 1))
            x_selected = x_min + x_index * info.dx_nm
            window_actual_x_nm[component] = float(x_selected)
            written += window_scan(
                reader,
                ANALYSIS_DIR,
                "raw_vertical_stack",
                source="raw",
                component=component,
                x1_nm=float(x_selected),
                x2_nm=float(x_selected),
                y1_nm=y_min,
                thickness_nm=None,
                direction="y",
                window_width_nm=float(window_settings["window_width_nm"]),
                step_nm=float(window_settings["step_nm"]),
                nbin=int(analysis["histogram_bins"]),
                criteria_gaussian_sigma_max=float(window_settings["criteria_gaussian_sigma_max"]),
            )
    manifest = ANALYSIS_DIR / "analysis_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "status": "COMPLETED",
                "input": str(stitched),
                "source": "raw",
                "components": components,
                "modes": sorted(modes),
                "x_range_nm": configured_x_range,
                "window_scan_x_nm": (
                    None if not analysis.get("window_scan") else float(analysis["window_scan"]["x_nm"])
                ),
                "window_scan_actual_x_nm": window_actual_x_nm,
                "corrections_applied": [],
                "outputs": [str(path) for path in written],
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return [str(path) for path in written] + [str(manifest)]


def run(config_path: Path, run_dir: Path, *, skip_analysis: bool = False, skip_processing: bool = False) -> int:
    global RESULTS_DIR, VIEWS_DIR, STITCHED_DIR, ANALYSIS_DIR, WORKING_DIR
    RESULTS_DIR = run_dir.resolve()
    VIEWS_DIR = RESULTS_DIR / "views"
    STITCHED_DIR = RESULTS_DIR / "merge"
    ANALYSIS_DIR = RESULTS_DIR / "analysis"
    WORKING_DIR = RESULTS_DIR / "qc"
    settings = _load_yaml(config_path.resolve())
    config = _raw_only_config(settings)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "config": settings,
                "corrections_applied": [],
                "workflow": ["raw_phase", "raw_displacement", "raw_strain", "direct_vertical_stack", "data_analysis"],
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    if skip_processing:
        views = {label: VIEWS_DIR / label for label in ("bottom", "mid", "top")}
        missing = [str(path) for path in views.values() if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"--skip-processing requires existing view outputs: {missing}")
    else:
        views = _process_views(settings, config)
    stitched = _stack_vertical(views, settings)
    png_outputs = _render_stitched_pngs(stitched, config.output.png_max_pixels)
    analysis_outputs = [] if skip_analysis else _run_analysis(stitched, settings)
    print(f"Raw-only vertical stack: {stitched}")
    print(f"Stitched PNG previews: {len(png_outputs)}")
    print(f"Data-analysis artifacts: {len(analysis_outputs)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Raw-only GPA, direct vertical stack, and analysis for the SiGe data set.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--skip-processing", action="store_true", help="Reuse views/{bottom,mid,top} and only rebuild the stack, PNGs, and analysis.")
    args = parser.parse_args()
    return run(args.config, args.run_dir, skip_analysis=args.skip_analysis, skip_processing=args.skip_processing)


if __name__ == "__main__":
    raise SystemExit(main())
