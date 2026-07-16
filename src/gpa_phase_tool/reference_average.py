from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .calibration import SystemModel, build_system_model
from .coordinates import real_space_axes
from .flat_export import export_reference_average
from .io_dm import scan_dm3, sha256_file
from .models import GPAConfig
from .pipeline import load_context, run_raw_phase


@dataclass
class ReferenceAverageResult:
    model: SystemModel
    phi1_average: np.ndarray
    phi2_average: np.ndarray
    valid_average: np.ndarray
    reference_paths: list[Path]
    output_folder: Path
    cache_hit: bool = False


def _reference_cache_key(paths: list[Path], config: GPAConfig) -> str:
    payload = {
        "inputs": [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in paths],
        "g_vectors": config.g_vectors.model_dump(),
        "mask": config.mask.model_dump(),
        "phase": config.phase.model_dump(),
        "system_correction": config.system_correction.model_dump(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _load_cached_reference(out: Path, cache_key: str, paths: list[Path]) -> ReferenceAverageResult | None:
    manifest_path = out / "reference_manifest.json"
    cache_path = out / "reference_cache.npz"
    if not manifest_path.exists() or not cache_path.exists():
        return None
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("cache_key") != cache_key:
        return None
    packed = np.load(cache_path)
    model = SystemModel(
        order=int(packed["order"]),
        coeff_ux=np.asarray(packed["coeff_ux"], dtype=float),
        coeff_uy=np.asarray(packed["coeff_uy"], dtype=float),
        x_range=tuple(np.asarray(packed["x_range"], dtype=float)),
        y_range=tuple(np.asarray(packed["y_range"], dtype=float)),
        rms_ux=float(packed["rms_ux"]),
        rms_uy=float(packed["rms_uy"]),
    )
    return ReferenceAverageResult(
        model,
        np.asarray(packed["phi1_average"], dtype=np.float32),
        np.asarray(packed["phi2_average"], dtype=np.float32),
        np.asarray(packed["valid_average"], dtype=bool),
        paths,
        out,
        True,
    )


def _resample_unwrapped_to_base(
    phi: np.ndarray,
    valid: np.ndarray,
    *,
    src_nx: int,
    src_ny: int,
    src_dx_nm: float,
    src_dy_nm: float,
    base_nx: int,
    base_ny: int,
    base_dx_nm: float,
    base_dy_nm: float,
) -> tuple[np.ndarray, np.ndarray]:
    src_x, src_y_desc = real_space_axes(src_nx, src_ny, src_dx_nm, src_dy_nm)
    base_x, base_y_desc = real_space_axes(base_nx, base_ny, base_dx_nm, base_dy_nm)
    src_y = src_y_desc[::-1]
    phi_interp = RegularGridInterpolator((src_y, src_x), np.asarray(phi, dtype=np.float64)[::-1, :], bounds_error=False, fill_value=np.nan)
    valid_interp = RegularGridInterpolator((src_y, src_x), np.asarray(valid, dtype=np.float32)[::-1, :], bounds_error=False, fill_value=0.0)
    bx, by = np.meshgrid(base_x, base_y_desc)
    points = np.column_stack([by.ravel(), bx.ravel()])
    phi_base = phi_interp(points).reshape(base_ny, base_nx).astype(np.float32)
    valid_base = (valid_interp(points).reshape(base_ny, base_nx) > 0.5) & np.isfinite(phi_base)
    return phi_base, valid_base


def build_average_reference_model(
    reference_folder: str | Path,
    config: GPAConfig,
    output_folder: str | Path = "results/reference",
    *,
    pattern: str = "*.dm3",
    recursive: bool = False,
    save_png: bool = True,
    save_npy: bool = False,
    png_max_pixels: int = 4_000_000,
) -> ReferenceAverageResult:
    paths = scan_dm3(reference_folder, pattern=pattern, recursive=recursive)
    if not paths:
        raise FileNotFoundError(f"no reference DM3 files found in {reference_folder}")

    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    cache_key = _reference_cache_key(paths, config)
    cached = _load_cached_reference(out, cache_key, paths)
    if cached is not None:
        return cached

    sum_phi1: np.ndarray | None = None
    sum_phi2: np.ndarray | None = None
    count: np.ndarray | None = None
    first_ctx = None
    base_meta = None
    used: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="gpa_reference_", dir=out) as tmp:
        work_config = config.model_copy(deep=True)
        work_config.output.root = tmp
        work_config.output.layout = "flat"
        work_config.output.save_png_preview = False
        work_config.output.save_npy = False
        work_config.output.save_hdf5 = False
        for path in paths:
            ctx = load_context(path, work_config)
            run_raw_phase(ctx, detect_interface=False)
            if first_ctx is None:
                first_ctx = ctx
                base_meta = ctx.meta
            raw = ctx.data["raw_phase"]
            phi1 = np.asarray(raw["phi1_unwrapped"], dtype=np.float64)
            phi2 = np.asarray(raw["phi2_unwrapped"], dtype=np.float64)
            valid = np.asarray(raw["valid_combined"], dtype=bool) & np.isfinite(phi1) & np.isfinite(phi2)
            if sum_phi1 is None:
                sum_phi1 = np.zeros(phi1.shape, dtype=np.float64)
                sum_phi2 = np.zeros(phi2.shape, dtype=np.float64)
                count = np.zeros(phi1.shape, dtype=np.float32)
            if phi1.shape != sum_phi1.shape:
                print(f"WARNING: resample reference {path} from shape {phi1.shape} to {sum_phi1.shape} on nm grid")
                if base_meta is None:
                    raise RuntimeError("base reference metadata is missing")
                phi1, valid1 = _resample_unwrapped_to_base(
                    phi1,
                    valid,
                    src_nx=ctx.meta.nx,
                    src_ny=ctx.meta.ny,
                    src_dx_nm=ctx.meta.dx_nm,
                    src_dy_nm=ctx.meta.dy_nm,
                    base_nx=base_meta.nx,
                    base_ny=base_meta.ny,
                    base_dx_nm=base_meta.dx_nm,
                    base_dy_nm=base_meta.dy_nm,
                )
                phi2, valid2 = _resample_unwrapped_to_base(
                    phi2,
                    valid,
                    src_nx=ctx.meta.nx,
                    src_ny=ctx.meta.ny,
                    src_dx_nm=ctx.meta.dx_nm,
                    src_dy_nm=ctx.meta.dy_nm,
                    base_nx=base_meta.nx,
                    base_ny=base_meta.ny,
                    base_dx_nm=base_meta.dx_nm,
                    base_dy_nm=base_meta.dy_nm,
                )
                valid = valid1 & valid2
            phi1_centered = phi1.copy()
            phi2_centered = phi2.copy()
            phi1_centered[valid] -= np.nanmedian(phi1_centered[valid])
            phi2_centered[valid] -= np.nanmedian(phi2_centered[valid])
            sum_phi1[valid] += phi1_centered[valid]
            sum_phi2[valid] += phi2_centered[valid]
            count[valid] += 1
            used.append(path)

    if first_ctx is None or sum_phi1 is None or sum_phi2 is None or count is None or not used:
        raise RuntimeError("no usable reference DM3 files")
    valid_avg = count > 0
    phi1_avg = np.full(sum_phi1.shape, np.nan, dtype=np.float32)
    phi2_avg = np.full(sum_phi2.shape, np.nan, dtype=np.float32)
    phi1_avg[valid_avg] = (sum_phi1[valid_avg] / count[valid_avg]).astype(np.float32)
    phi2_avg[valid_avg] = (sum_phi2[valid_avg] / count[valid_avg]).astype(np.float32)

    g = first_ctx.data["g"]
    model = build_system_model(
        phi1_avg,
        phi2_avg,
        valid_avg,
        g["g1_reference"],
        g["g2_reference"],
        first_ctx.meta.dx_nm,
        first_ctx.meta.dy_nm,
        order=config.system_correction.polynomial_order,
        already_unwrapped=True,
    )
    extent = (0.0, first_ctx.meta.fov_x_nm, 0.0, first_ctx.meta.fov_y_nm)
    np.savez(
        out / "reference_cache.npz",
        phi1_average=phi1_avg,
        phi2_average=phi2_avg,
        valid_average=valid_avg,
        order=model.order,
        coeff_ux=model.coeff_ux,
        coeff_uy=model.coeff_uy,
        x_range=model.x_range,
        y_range=model.y_range,
        rms_ux=model.rms_ux,
        rms_uy=model.rms_uy,
    )
    with open(out / "reference_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "cache_key": cache_key,
                "reference_paths": [str(path.resolve()) for path in used],
                "model_order": model.order,
                "model_rms_ux_nm": model.rms_ux,
                "model_rms_uy_nm": model.rms_uy,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    export_reference_average(out, phi1_avg, phi2_avg, valid_avg, config, save_png=save_png, save_npy=save_npy, png_max_pixels=png_max_pixels, extent=extent)
    return ReferenceAverageResult(model, phi1_avg, phi2_avg, valid_avg, used, out, False)
