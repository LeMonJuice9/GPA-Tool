"""Raw-only GPA and direct top-aligned merge for TSV Last-20260928.

This dataset has no amorphous region.  Consequently, no interface is fitted,
no phase/background correction is applied, and each view is placed with its
top image row on the same horizontal line.  Per-view results are PNG previews
only; numerical data are written just once to the final merged HDF5.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
JOB_DIR = ROOT
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from analysis import H5StrainReader, region_statistic, surface_avg, window_scan
from core.export import write_json
from core.io_dm import scan_images
from core.models import GPAConfig
from core.pipeline import (
    load_context,
    run_displacement_strain,
    run_fft,
    run_gvector_and_peaks,
    run_masks,
    run_raw_phase,
    export_results,
)


def _config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (JOB_DIR / path).resolve()


def _inputs(config: dict) -> list[Path]:
    paths = scan_images(_resolve(config["sample"]["input_dir"]))
    if len(paths) != 19:
        raise ValueError(f"expected 19 DM3 files, found {len(paths)}")
    return paths


def _root(config: dict) -> Path:
    return Path(config["_runtime"]["run_dir"])


def _views_root(config: dict) -> Path:
    return _root(config) / "views"


def _gpa_config(config: dict) -> GPAConfig:
    processing = config["processing"]
    return GPAConfig.model_validate(
        {
            "input": {"dx_nm": config["sample"].get("dx_nm"), "dy_nm": config["sample"].get("dy_nm")},
            "g_vectors": {
                **config["g_vectors"],
                "mask_center_mode": processing["mask_center_mode"],
                "reference_mode": processing["reference_mode"],
                "refine_peak": True,
                "search_radius_inv_nm": 0.35,
            },
            "phase": {
                "unwrap": True,
                "amplitude_threshold_relative": 0.15,
                "apply_valid_mask_to_unwrapped": False,
            },
            "output": {
                "root": str(_views_root(config)),
                "layout": "flat",
                "save_hdf5": False,
                "save_npy": False,
                "save_png_preview": True,
                "png_max_pixels": 4_000_000,
                "strain_vmin": processing["strain_vmin"],
                "strain_vmax": processing["strain_vmax"],
            },
        }
    )


def _view_folder(config: dict, source: Path) -> Path:
    return _views_root(config) / source.stem


def _merge_cache(folder: Path) -> Path:
    return folder / "_merge_raw_strain.npz"


def _run_view(config: dict, source: Path) -> None:
    """Compute raw-only GPA and leave auditable PNG previews for one view."""
    folder = _view_folder(config, source)
    marker = folder / "raw_top_status.json"
    if marker.exists() and _merge_cache(folder).exists() and json.loads(marker.read_text(encoding="utf-8")).get("raw") == "COMPLETED":
        print(f"skip complete: {source.name}", flush=True)
        return
    ctx = load_context(source, _gpa_config(config))
    run_fft(ctx)
    run_gvector_and_peaks(ctx)
    run_masks(ctx)
    # The dataset contains no amorphous region: do not fit or use an interface.
    run_raw_phase(ctx, detect_interface=False)
    strain = run_displacement_strain(ctx, source="raw")
    # This cache exists only between the per-view calculation and the final
    # merge; it is deleted after the merged HDF5 has been verified.
    np.savez(
        _merge_cache(folder),
        epsilon_xx=np.asarray(strain.epsilon_xx, dtype=np.float32),
        epsilon_yy=np.asarray(strain.epsilon_yy, dtype=np.float32),
        epsilon_xy=np.asarray(strain.epsilon_xy, dtype=np.float32),
    )
    export_results(ctx)
    write_json(
        marker,
        {
            "raw": "COMPLETED",
            "system_correction": "NOT_RUN",
            "relative_detrend": "NOT_RUN",
            "alignment": "top_row_direct",
            "source": str(source),
        },
    )
    print(f"complete: {source.name}", flush=True)


def _datasets(handle: h5py.File, height: int, width: int) -> dict[str, h5py.Dataset]:
    chunks = (min(256, height), min(2048, width))
    fields = ("epsilon_xx", "epsilon_yy", "epsilon_xy")
    return {
        field: handle.create_dataset(
            f"merge_raw_{field}",
            shape=(height, width),
            dtype=np.float32,
            chunks=chunks,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            fillvalue=np.nan,
        )
        for field in fields
    }


def _save_merge_png(path: Path, values: np.ndarray, dx_nm: float, dy_nm: float, field: str, vmin: float, vmax: float) -> None:
    stride = max(1, int(np.ceil(np.sqrt(values.size / 4_000_000))))
    shown = values[::stride, ::stride]
    height, width = values.shape
    fig, axis = plt.subplots(figsize=(16, 3.8), constrained_layout=True)
    image = axis.imshow(
        shown,
        origin="upper",
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        extent=(0.0, width * dx_nm, 0.0, height * dy_nm),
    )
    axis.set(title=f"Top-aligned merged raw {field}", xlabel="x (nm)", ylabel="y (nm)")
    fig.colorbar(image, ax=axis, label="strain")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def merge_and_analyze(config: dict, *, skip_analysis: bool = False) -> None:
    inputs = _inputs(config)
    for source in inputs:
        marker = _view_folder(config, source) / "raw_top_status.json"
        if not marker.exists() or json.loads(marker.read_text(encoding="utf-8")).get("raw") != "COMPLETED":
            raise RuntimeError(f"view is incomplete: {source.name}")

    # All source images share the same field dimensions and scale.  The first
    # raw result is used only to validate the final canvas size.
    first = _view_folder(config, inputs[0])
    with np.load(_merge_cache(first)) as check:
        height, view_width = check["epsilon_xx"].shape
    total_width = view_width * len(inputs)
    merge_dir = _root(config) / "merge"
    merge_dir.mkdir(parents=True, exist_ok=True)
    merged = merge_dir / "merged_raw_top_aligned.h5"
    merged.unlink(missing_ok=True)
    processing = config["processing"]

    # Top-row alignment is direct placement: no mask, registration, shift,
    # interpolation, or nearest-neighbour filling is applied.
    with h5py.File(merged, "w") as handle:
        datasets = _datasets(handle, height, total_width)
        dx_nm = dy_nm = None
        for index, source in enumerate(inputs):
            folder = _view_folder(config, source)
            with np.load(_merge_cache(folder)) as view:
                for field, output in datasets.items():
                    data = np.asarray(view[field], dtype=np.float32)
                    if data.shape != (height, view_width):
                        raise ValueError(f"inconsistent shape in {source.name}: {data.shape}")
                    output[:, index * view_width : (index + 1) * view_width] = data
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            dx = float(metadata["dx_nm"])
            dy = float(metadata["dy_nm"])
            if dx_nm is None:
                dx_nm, dy_nm = dx, dy
            elif not (np.isclose(dx, dx_nm) and np.isclose(dy, dy_nm)):
                raise ValueError(f"pixel scale mismatch in {source.name}")
            print(f"merged {index + 1}/{len(inputs)}: {source.name}", flush=True)

        assert dx_nm is not None and dy_nm is not None
        top_y_nm = (height - 1) * dy_nm
        handle.attrs.update(
            {
                "format": "gpa_phase_tool_merged_raw_top_aligned",
                "sample_id": _resolve(config["sample"]["input_dir"]).name,
                "dx_nm": dx_nm,
                "dy_nm": dy_nm,
                "extent_nm": [0.0, total_width * dx_nm, 0.0, height * dy_nm],
                # Compatibility field for DataAnalysis.  This is explicitly a
                # geometric analysis reference, not an amorphous/crystal interface.
                "interface_y_nm": top_y_nm,
                "analysis_reference_y_nm": top_y_nm,
                "analysis_reference_kind": "common_top_image_row_not_material_interface",
                "alignment_mode": "direct_common_top_row",
                "correction_mode": "raw_only_no_background_correction",
            }
        )

    with h5py.File(merged, "r") as handle:
        for field in ("epsilon_xx", "epsilon_yy", "epsilon_xy"):
            _save_merge_png(
                merge_dir / f"merge_raw_{field}.png",
                np.asarray(handle[f"merge_raw_{field}"]),
                dx_nm,
                dy_nm,
                field,
                float(processing["strain_vmin"]),
                float(processing["strain_vmax"]),
            )

    write_json(
        merge_dir / "merge_metadata.json",
        {
            "ordered_images": [path.name for path in inputs],
            "alignment": {
                "mode": "direct_common_top_row",
                "row_offsets_px": [0] * len(inputs),
                "mask_or_interface_alignment_used": False,
                "interpolation_used": False,
            },
            "phase_source": "raw",
            "background_correction": "not_applied",
            "analysis_reference": {
                "kind": "common_top_image_row_not_material_interface",
                "y_nm": (height - 1) * dy_nm,
                "analysis_band": "top reference downwards 5 nm",
            },
            "numerical_output": str(merged),
        },
    )

    # Do not retain case-level numerical arrays after their values have been
    # written to the one final merged HDF5.  The audit PNGs remain intact.
    for source in inputs:
        _merge_cache(_view_folder(config, source)).unlink(missing_ok=True)

    if skip_analysis:
        return
    target = merged
    analysis = config["analysis"]
    reader = H5StrainReader(target)
    source, component = str(analysis["source"]), str(analysis["component"])
    x1, x2, _y1, _y2 = reader.coordinate_bounds(source, component)
    output = _root(config) / "analysis"
    common = {"reader": reader, "sample_name": _resolve(config["sample"]["input_dir"]).name, "source": source, "component": component}
    surface = surface_avg(**common, output_root=output / "surface_avg", x1_nm=x1, x2_nm=x2, thickness_nm=float(analysis["thickness_nm"]))
    region = region_statistic(**common, output_root=output / "region_statistic", x1_nm=x1, x2_nm=x2, thickness_nm=float(analysis["thickness_nm"]), direction=str(analysis["region_direction"]), k=int(analysis["region_count"]), nbin=int(analysis["histogram_bins"]))
    window = window_scan(**common, output_root=output / "window_scan", x1_nm=x1, x2_nm=x2, thickness_nm=float(analysis["thickness_nm"]), direction=str(analysis["region_direction"]), window_width_nm=float(analysis["window_width_nm"]), step_nm=float(analysis["window_step_nm"]), nbin=int(analysis["histogram_bins"]), criteria_gaussian_sigma_max=float(analysis["criteria_gaussian_sigma_max"]))
    write_json(output / "analysis_manifest.json", {"merged_h5": str(merged), "rawdata_copy": str(target), "source": "raw", "analysis_reference": "common top image row (not a material interface)", "surface_avg": [str(path) for path in surface], "region_statistic": [str(path) for path in region], "window_scan": [str(path) for path in window]})
    print(f"merge and analysis complete: {merged}", flush=True)


def run(config_path: Path, run_dir: Path, *, skip_analysis: bool = False) -> int:
    config = _config(config_path.resolve())
    config["_runtime"] = {"run_dir": str(run_dir.resolve())}
    run_dir.mkdir(parents=True, exist_ok=True)
    for source in _inputs(config):
        _run_view(config, source)
    merge_and_analyze(config, skip_analysis=skip_analysis)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    return run(args.config, args.run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
