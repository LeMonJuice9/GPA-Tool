from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import SystemModel, apply_system_correction
from .detrend import DetrendResult, joint_displacement_detrend
from .export import append_log, ensure_result_tree, save_config, save_h5, save_h5_tree, save_metadata, save_png_previews, save_stage_state
from .fft_tools import compute_fft_bundle
from .gvector import expected_gvectors, resolve_gvectors
from .interface import fit_horizontal_interface
from .io_dm import read_image
from .masks import gaussian_reciprocal_mask, mask_overlap_warnings
from .models import GPAConfig, ImageData, StageName, StageState, StageStatus
from .peak_fit import refine_two_peaks
from .phase import bragg_field_from_masked_fft, unwrap_valid_phase
from .quality import combine_valid_masks, default_valid_mask
from .self_correction import SelfReference, apply_self_correction
from .state import default_states, parameter_hash
from .strain import DisplacementStrainResult, compute_displacement_strain


class ProcessingContext:
    def __init__(self, image_data: ImageData, config: GPAConfig):
        self.image_data = image_data
        self.config = config
        self.states = default_states()
        self.folder = ensure_result_tree(config.output.root, image_data.metadata.source_path, layout=config.output.layout)
        self.data: dict[str, Any] = {}

    @property
    def meta(self):
        return self.image_data.metadata

    def save_common(self) -> None:
        save_metadata(self.folder, self.meta)
        save_config(self.folder, self.config)
        save_stage_state(self.folder, self.states)


def _run_stage(ctx: ProcessingContext, stage: StageName, params: object, fn):
    state = ctx.states[stage]
    state.mark_running(parameter_hash(params))
    save_stage_state(ctx.folder, ctx.states)
    try:
        warnings = fn() or []
        state.mark_done(warnings)
    except Exception as exc:
        state.status = StageStatus.FAILED
        state.finished_at = None
        state.error = str(exc)
        state.traceback = traceback.format_exc()
        append_log(ctx.folder, f"{stage.value} failed: {exc}")
        save_stage_state(ctx.folder, ctx.states)
        raise
    save_stage_state(ctx.folder, ctx.states)


def load_context(path: str | Path, config: GPAConfig) -> ProcessingContext:
    image_data = read_image(path, config.input.dx_nm, config.input.dy_nm)
    ctx = ProcessingContext(image_data, config)
    ctx.states[StageName.READ].mark_done()
    ctx.save_common()
    return ctx


def context_from_image(image_data: ImageData, config: GPAConfig) -> ProcessingContext:
    ctx = ProcessingContext(image_data, config)
    ctx.states[StageName.READ].mark_done()
    ctx.save_common()
    return ctx


def run_fft(ctx: ProcessingContext) -> None:
    meta = ctx.meta

    def work():
        ctx.data["fft"] = compute_fft_bundle(ctx.image_data.image, meta.dx_nm, meta.dy_nm)
        return []

    _run_stage(ctx, StageName.FFT, {"dx": meta.dx_nm, "dy": meta.dy_nm, "shape": ctx.image_data.image.shape}, work)


def run_gvector_and_peaks(ctx: ProcessingContext) -> None:
    if "fft" not in ctx.data:
        run_fft(ctx)

    def work():
        cfg = ctx.config.g_vectors
        g1_expected, g2_expected = expected_gvectors(cfg)
        warnings: list[str] = []
        if cfg.refine_peak:
            fits = refine_two_peaks(ctx.data["fft"]["log_power"], ctx.data["fft"]["qx"], ctx.data["fft"]["qy"], g1_expected, g2_expected, cfg.search_radius_inv_nm)
            g1_peak = fits[0].center if fits[0].success else g1_expected
            g2_peak = fits[1].center if fits[1].success else g2_expected
            for idx, fit in enumerate(fits, start=1):
                if not fit.success:
                    warnings.append(f"g{idx} peak fitting fallback to expected: {fit.warning}")
            cfg.g1_peak = (float(g1_peak[0]), float(g1_peak[1]))
            cfg.g2_peak = (float(g2_peak[0]), float(g2_peak[1]))
            ctx.data["peak_fit"] = {"g1": fits[0], "g2": fits[1]}
        ctx.data["g"] = resolve_gvectors(cfg)
        return warnings

    _run_stage(ctx, StageName.GVECTOR, ctx.config.g_vectors.model_dump(), work)


def run_masks(ctx: ProcessingContext) -> None:
    if "g" not in ctx.data:
        run_gvector_and_peaks(ctx)

    def work():
        qx, qy = ctx.data["fft"]["qx"], ctx.data["fft"]["qy"]
        g = ctx.data["g"]
        m1, sigma = gaussian_reciprocal_mask(qx, qy, g["g1_mask"], ctx.config.mask)
        m2, _ = gaussian_reciprocal_mask(qx, qy, g["g2_mask"], ctx.config.mask)
        ctx.data["masks"] = {"g1": m1, "g2": m2, "sigma_q": sigma}
        warnings = mask_overlap_warnings(g["g1_mask"], sigma, ctx.config.mask.truncate_sigma, g["g2_mask"])
        warnings += mask_overlap_warnings(g["g2_mask"], sigma, ctx.config.mask.truncate_sigma, g["g1_mask"])
        return warnings

    _run_stage(ctx, StageName.MASK, ctx.config.mask.model_dump(), work)


def run_raw_phase(ctx: ProcessingContext, *, detect_interface: bool = True) -> None:
    if "masks" not in ctx.data:
        run_masks(ctx)

    def work():
        meta = ctx.meta
        fft = ctx.data["fft"]["fft"]
        g = ctx.data["g"]
        b1 = bragg_field_from_masked_fft(fft, ctx.data["masks"]["g1"], meta.dx_nm, meta.dy_nm, g["g1_reference"])
        b2 = bragg_field_from_masked_fft(fft, ctx.data["masks"]["g2"], meta.dx_nm, meta.dy_nm, g["g2_reference"])
        border_px = int(np.ceil(ctx.config.mask.truncate_sigma * ctx.data["masks"]["sigma_q"] / max(1.0 / meta.fov_x_nm, 1.0 / meta.fov_y_nm)))
        v1 = default_valid_mask(b1["amplitude"], ctx.config.phase.amplitude_threshold_relative, border_px=border_px)
        v2 = default_valid_mask(b2["amplitude"], ctx.config.phase.amplitude_threshold_relative, border_px=border_px)
        combined = combine_valid_masks(v1, v2)
        warnings: list[str] = []
        interface = None
        if detect_interface and ctx.config.interface.enabled:
            try:
                interface = fit_horizontal_interface(
                    combined,
                    meta.dx_nm,
                    meta.dy_nm,
                    x_min_nm=ctx.config.interface.x_min_nm,
                    x_max_nm=ctx.config.interface.x_max_nm,
                    min_column_valid_fraction=ctx.config.interface.min_column_valid_fraction,
                )
            except ValueError as exc:
                warnings.append(f"amorphous/crystal interface fit failed: {exc}")

        phase_valid = None
        if ctx.config.phase.apply_valid_mask_to_unwrapped:
            phase_valid = combined.copy()
            if interface is not None:
                # The lower part of the displayed image is the crystalline
                # sample. Preserve it completely even where amplitude-based
                # valid_combined contains small holes.
                first_crystal_row = int(np.ceil(interface.row_px))
                phase_valid[first_crystal_row:, :] = True
            elif detect_interface:
                warnings.append("phase valid mask used without crystal-region protection because interface fitting failed")
        u1 = unwrap_valid_phase(b1["wrapped"], phase_valid)[0] if ctx.config.phase.unwrap else b1["wrapped"]
        u2 = unwrap_valid_phase(b2["wrapped"], phase_valid)[0] if ctx.config.phase.unwrap else b2["wrapped"]
        ctx.data["raw_phase"] = {
            "g1": b1,
            "g2": b2,
            "phi1_unwrapped": u1,
            "phi2_unwrapped": u2,
            "valid_g1": v1,
            "valid_g2": v2,
            "valid_combined": combined,
            "phase_valid_mask": np.ones_like(combined, dtype=bool) if phase_valid is None else phase_valid,
            "phase_mask_applied": bool(ctx.config.phase.apply_valid_mask_to_unwrapped),
        }
        if interface is not None:
            ctx.data["raw_phase"]["interface"] = interface.to_dict()
        return warnings

    _run_stage(ctx, StageName.RAW_PHASE, ctx.config.phase.model_dump(), work)


def run_system_correction(ctx: ProcessingContext, model: SystemModel) -> None:
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)

    def work():
        g = ctx.data["g"]
        raw = ctx.data["raw_phase"]
        result = apply_system_correction(
            raw["phi1_unwrapped"],
            raw["phi2_unwrapped"],
            g["g1_reference"],
            g["g2_reference"],
            model,
            ctx.meta.dx_nm,
            ctx.meta.dy_nm,
            extrapolation=ctx.config.system_correction.extrapolation,
        )
        ctx.data["system_corrected"] = result
        return result.get("warnings", [])

    _run_stage(ctx, StageName.SYSTEM_CORRECTION, ctx.config.system_correction.model_dump(), work)


def run_self_correction(ctx: ProcessingContext, reference: SelfReference) -> dict[str, Any]:
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)

    def work():
        if reference.phase_source == "system_corrected":
            if "system_corrected" not in ctx.data:
                raise ValueError("system_corrected phase is required by the self reference")
            source = ctx.data["system_corrected"]
            phi1 = source["phi1_system_corrected"]
            phi2 = source["phi2_system_corrected"]
        else:
            phi1 = ctx.data["raw_phase"]["phi1_unwrapped"]
            phi2 = ctx.data["raw_phase"]["phi2_unwrapped"]
        result = apply_self_correction(
            phi1,
            phi2,
            ctx.data["raw_phase"]["valid_combined"],
            ctx.meta.dx_nm,
            ctx.meta.dy_nm,
            reference,
            extrapolation=ctx.config.system_correction.extrapolation,
        )
        ctx.data["self_corrected"] = result
        return result.get("warnings", [])

    _run_stage(ctx, StageName.SELF_CORRECTION, {"reference": reference.source_image, "phase_source": reference.phase_source}, work)
    return ctx.data["self_corrected"]


def run_relative_detrend(ctx: ProcessingContext, roi: np.ndarray | None = None, mode: str | None = None) -> DetrendResult:
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)

    def work():
        g = ctx.data["g"]
        if "system_corrected" in ctx.data:
            phi1 = ctx.data["system_corrected"]["phi1_system_corrected"]
            phi2 = ctx.data["system_corrected"]["phi2_system_corrected"]
        else:
            phi1 = ctx.data["raw_phase"]["phi1_unwrapped"]
            phi2 = ctx.data["raw_phase"]["phi2_unwrapped"]
        result = joint_displacement_detrend(
            phi1,
            phi2,
            g["g1_reference"],
            g["g2_reference"],
            ctx.meta.dx_nm,
            ctx.meta.dy_nm,
            ctx.data["raw_phase"]["valid_combined"],
            roi=roi,
            mode=mode or ctx.config.per_image_detrend.mode,
            robust_loss=ctx.config.per_image_detrend.robust_loss,
        )
        ctx.data["relative_detrended"] = result
        return []

    _run_stage(ctx, StageName.DETREND, {"mode": mode or ctx.config.per_image_detrend.mode}, work)
    return ctx.data["relative_detrended"]


def _phase_pair_for_displacement(ctx: ProcessingContext, source: str = "auto") -> tuple[np.ndarray, np.ndarray, str]:
    if source == "auto":
        if "system_corrected" in ctx.data:
            source = "system_corrected"
        else:
            source = "raw"
    if source == "relative_detrended":
        d = ctx.data["relative_detrended"]
        return d.phi1_relative, d.phi2_relative, source
    if source == "system_corrected":
        s = ctx.data["system_corrected"]
        return s["phi1_system_corrected"], s["phi2_system_corrected"], source
    if source == "self_corrected":
        s = ctx.data["self_corrected"]
        return s["phi1_self_corrected"], s["phi2_self_corrected"], source
    if source == "raw":
        r = ctx.data["raw_phase"]
        return r["phi1_unwrapped"], r["phi2_unwrapped"], source
    raise ValueError(f"unsupported displacement/strain source: {source}")


def run_displacement_strain(ctx: ProcessingContext, source: str = "auto") -> DisplacementStrainResult:
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)

    def work():
        g = ctx.data["g"]
        phi1, phi2, resolved_source = _phase_pair_for_displacement(ctx, source)
        result = compute_displacement_strain(
            phi1,
            phi2,
            g["g1_reference"],
            g["g2_reference"],
            ctx.meta.dx_nm,
            ctx.meta.dy_nm,
            valid=None,
            source=resolved_source,
        )
        ctx.data["displacement_strain"] = result
        return []

    _run_stage(ctx, StageName.DISPLACEMENT_STRAIN, {"source": source}, work)
    return ctx.data["displacement_strain"]


def _compute_displacement_strain_from_pair(ctx: ProcessingContext, phi1: np.ndarray, phi2: np.ndarray, source: str) -> DisplacementStrainResult:
    g = ctx.data["g"]
    return compute_displacement_strain(
        phi1,
        phi2,
        g["g1_reference"],
        g["g2_reference"],
        ctx.meta.dx_nm,
        ctx.meta.dy_nm,
        valid=None,
        source=source,
    )


def run_decomposed_displacement_strain(ctx: ProcessingContext) -> dict[str, DisplacementStrainResult]:
    """Compute displacement/strain maps from each available physical phase source."""
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)

    def work():
        raw = ctx.data["raw_phase"]
        results: dict[str, DisplacementStrainResult] = {
            "raw": _compute_displacement_strain_from_pair(ctx, raw["phi1_unwrapped"], raw["phi2_unwrapped"], "raw_phase"),
        }
        if "system_corrected" in ctx.data:
            syscorr = ctx.data["system_corrected"]
            results["system_corrected"] = _compute_displacement_strain_from_pair(
                ctx,
                syscorr["phi1_system_corrected"],
                syscorr["phi2_system_corrected"],
                "system_corrected_phase",
            )
            results["system_background"] = _compute_displacement_strain_from_pair(
                ctx,
                syscorr["phi1_system"],
                syscorr["phi2_system"],
                "system_background_phase",
            )
        if "self_corrected" in ctx.data:
            selfcorr = ctx.data["self_corrected"]
            results["self_corrected"] = _compute_displacement_strain_from_pair(
                ctx, selfcorr["phi1_self_corrected"], selfcorr["phi2_self_corrected"], "self_corrected_phase"
            )
        if "relative_detrended" in ctx.data:
            relative = ctx.data["relative_detrended"]
            results["relative_detrended"] = _compute_displacement_strain_from_pair(
                ctx, relative.phi1_relative, relative.phi2_relative, "relative_detrended_phase"
            )
        ctx.data["displacement_strain_decomposed"] = results
        return []

    _run_stage(ctx, StageName.DISPLACEMENT_STRAIN, {"source": "raw_and_system_corrected"}, work)
    return ctx.data["displacement_strain_decomposed"]


def _add_displacement_strain_group(values: dict[str, Any], prefix: str, result: DisplacementStrainResult) -> None:
    name = f"{prefix}_" if prefix else ""
    values.update(
        {
            f"{name}ux_nm": result.ux_nm,
            f"{name}uy_nm": result.uy_nm,
            f"{name}epsilon_xx": result.epsilon_xx,
            f"{name}epsilon_yy": result.epsilon_yy,
            f"{name}epsilon_xy": result.epsilon_xy,
            f"{name}rotation_xy": result.rotation_xy,
            f"{name}valid": result.valid,
            f"{name}source": result.source,
        }
    )


def export_results(ctx: ProcessingContext) -> None:
    def work():
        groups: dict[str, dict[str, Any]] = {
            "00_input": {"image": ctx.image_data.image},
        }
        if "fft" in ctx.data:
            groups["01_fft"] = ctx.data["fft"]
        if "masks" in ctx.data:
            groups["01_fft"].update({"mask_g1": ctx.data["masks"]["g1"], "mask_g2": ctx.data["masks"]["g2"], "sigma_q": ctx.data["masks"]["sigma_q"]})
        if "raw_phase" in ctx.data:
            raw = ctx.data["raw_phase"]
            groups["02_raw_phase"] = {
                "g1_field": raw["g1"]["field"],
                "g2_field": raw["g2"]["field"],
                "g1_amplitude": raw["g1"]["amplitude"],
                "g2_amplitude": raw["g2"]["amplitude"],
                "g1_wrapped": raw["g1"]["wrapped"],
                "g2_wrapped": raw["g2"]["wrapped"],
                "g1_unwrapped": raw["phi1_unwrapped"],
                "g2_unwrapped": raw["phi2_unwrapped"],
                "valid_g1": raw["valid_g1"],
                "valid_g2": raw["valid_g2"],
                "valid_combined": raw["valid_combined"],
                "phase_valid_mask": raw["phase_valid_mask"],
                "phase_mask_applied": raw["phase_mask_applied"],
            }
            if "interface" in raw:
                groups["02_raw_phase"]["interface"] = raw["interface"]
        if "system_corrected" in ctx.data:
            groups["03_system_corrected"] = {k: v for k, v in ctx.data["system_corrected"].items() if k != "warnings"}
        if "self_corrected" in ctx.data:
            groups["04_self_corrected"] = {k: v for k, v in ctx.data["self_corrected"].items() if k != "warnings"}
        if "relative_detrended" in ctx.data:
            d = ctx.data["relative_detrended"]
            groups["04_relative_detrended"] = {
                "phi1_relative_detrended": d.phi1_relative,
                "phi2_relative_detrended": d.phi2_relative,
                "phi1_background": d.phi1_bg,
                "phi2_background": d.phi2_bg,
                "ux_background": d.ux_bg,
                "uy_background": d.uy_bg,
                "coeff": d.coeff,
                "rms": d.rms,
                "mode": d.mode,
            }
        if "displacement_strain" in ctx.data:
            s = ctx.data["displacement_strain"]
            groups["05_displacement_strain"] = {}
            _add_displacement_strain_group(groups["05_displacement_strain"], "", s)
        if "displacement_strain_decomposed" in ctx.data:
            groups.setdefault("05_displacement_strain", {})
            for prefix, result in ctx.data["displacement_strain_decomposed"].items():
                _add_displacement_strain_group(groups["05_displacement_strain"], prefix, result)
        if ctx.config.output.save_hdf5:
            save_h5(ctx.folder, groups)
        if ctx.config.output.save_npy:
            save_h5_tree(ctx.folder, groups)
        if ctx.config.output.save_png_preview:
            extent = (0.0, ctx.meta.fov_x_nm, 0.0, ctx.meta.fov_y_nm)
            reciprocal_extent = None
            if "fft" in ctx.data:
                qx = np.asarray(ctx.data["fft"]["qx"], dtype=float)
                qy = np.asarray(ctx.data["fft"]["qy"], dtype=float)
                reciprocal_extent = (float(np.nanmin(qx)), float(np.nanmax(qx)), float(np.nanmin(qy)), float(np.nanmax(qy)))
            ctx.data["png_previews"] = save_png_previews(
                ctx.folder,
                groups,
                max_pixels=ctx.config.output.png_max_pixels,
                extent=extent,
                reciprocal_extent=reciprocal_extent,
                strain_vmin=ctx.config.output.strain_vmin,
                strain_vmax=ctx.config.output.strain_vmax,
            )
        ctx.save_common()
        return []

    _run_stage(ctx, StageName.EXPORT, {"output": ctx.config.output.model_dump()}, work)


def run_raw_pipeline(path: str | Path, config: GPAConfig) -> ProcessingContext:
    ctx = load_context(path, config)
    run_fft(ctx)
    run_gvector_and_peaks(ctx)
    run_masks(ctx)
    run_raw_phase(ctx)
    export_results(ctx)
    return ctx


def run_batch(paths: list[str | Path], config: GPAConfig) -> list[tuple[Path, ProcessingContext | None, str | None]]:
    results = []
    for path in paths:
        try:
            ctx = run_raw_pipeline(path, config)
            results.append((Path(path), ctx, None))
        except Exception as exc:
            results.append((Path(path), None, str(exc)))
    return results
