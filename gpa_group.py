from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gpa_phase_tool.export import write_json
from gpa_phase_tool.flat_export import export_flat_context, flat_image_folder
from gpa_phase_tool.io_dm import scan_dm3
from gpa_phase_tool.merge import merge_displacement_then_strain, merge_sample_results
from gpa_phase_tool.models import GPAConfig
from gpa_phase_tool.pipeline import (
    load_context,
    run_decomposed_displacement_strain,
    run_displacement_strain,
    run_fft,
    run_gvector_and_peaks,
    run_masks,
    run_raw_phase,
    run_relative_detrend,
    run_self_correction,
    run_system_correction,
)
from gpa_phase_tool.reference_average import build_average_reference_model
from gpa_phase_tool.raw_stitch import stitch_raw_dm3
from gpa_phase_tool.self_correction import SelfReference


ACTION_PREFIXES = {
    "stitch_raw": None,
    "read": ("input_",),
    "save_input_png": ("input_",),
    "save_input_npy": ("input_",),
    "fft": ("fft_log",),
    "save_fft_png": ("fft_log",),
    "save_fft_npy": ("fft_log",),
    "mask": ("fft_mask",),
    "save_mask_png": ("fft_mask",),
    "save_mask_npy": ("fft_mask",),
    "raw_phase": ("raw_",),
    "save_raw_phase_png": ("raw_",),
    "save_raw_phase_npy": ("raw_",),
    "system_corrected": ("system_",),
    "save_system_corrected_png": ("system_",),
    "save_system_corrected_npy": ("system_",),
    "self_corrected": ("self_", "strain_self_"),
    "save_self_corrected_png": ("self_", "strain_self_"),
    "save_self_corrected_npy": ("self_", "strain_self_"),
    "relative_detrended": ("relative_",),
    "save_relative_detrended_png": ("relative_",),
    "save_relative_detrended_npy": ("relative_",),
    "displacement_strain": ("strain_",),
    "save_displacement_strain_png": ("strain_",),
    "save_displacement_strain_npy": ("strain_",),
    "merge": None,
    "merge_displacement": None,
    "clean_npy": None,
    "clean_intermediate": None,
    "full": None,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process one GPA sample group from the command line.")
    parser.add_argument("action", choices=sorted(ACTION_PREFIXES), help="Processing/export action, e.g. full, save_fft_png, save_raw_phase_npy.")
    parser.add_argument("sample", help="Sample folder name under --data-root, or a direct folder path.")
    parser.add_argument("--data-root", default="data/raw", help="Root containing sample folders. Use --data-root data with sample=test for data/test.")
    parser.add_argument("--reference-dir", default="data/reference", help="Folder containing reference DM3 files.")
    parser.add_argument("--output-root", default="results", help="Output root. Sample results go under results/<sample>/; reference under results/reference/.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--pattern", default="*.dm3", help="DM3 scan pattern.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan sample/reference folders.")
    parser.add_argument("--export", choices=["png", "npy", "both", "none"], default="png", help="Export format. The legacy 'npy' choice now writes compressed HDF5 numerical data.")
    parser.add_argument("--png-max-pixels", type=int, default=4_000_000)
    parser.add_argument("--stitch-file", action="append", default=None, help="For stitch_raw: include a DM3 whose filename contains this text; repeat to select multiple files.")
    parser.add_argument("--stitch-overlap-nm", type=float, default=10.0, help="Expected adjacent-image overlap width in nm.")
    parser.add_argument("--stitch-overlap-tolerance-nm", type=float, default=2.0, help="Search tolerance around the expected overlap width in nm.")
    parser.add_argument("--stitch-max-vertical-shift-nm", type=float, default=5.0, help="Maximum absolute vertical translation allowed during stitching.")
    parser.add_argument("--stitch-min-correlation", type=float, default=0.65, help="Reject a pair below this normalized overlap correlation.")
    parser.add_argument("--stitch-blend", choices=["cosine", "hard_seam"], default="cosine")
    parser.add_argument("--merge-fill", choices=["nearest", "nan"], default="nearest", help="How to fill missing top areas when views have different pixel heights.")
    parser.add_argument("--merge-alignment", choices=["interface", "bottom"], default="interface", help="Align views by the fitted amorphous/crystal interface (default), or retain legacy bottom alignment.")
    parser.add_argument("--merge-displacement-source", choices=["raw", "system_corrected", "self_corrected", "relative_detrended"], default="system_corrected")
    parser.add_argument("--merge-remove-amorphous", action="store_true", help="Hide the region above the aligned amorphous/crystal interface in merged PNG files only.")
    parser.add_argument("--merge-trim-seams", action="store_true", help="Trim both sides of internal seams before concatenation.")
    parser.add_argument("--merge-seam-trim-nm", type=float, default=3.0, help="Physical width removed on each seam side when --merge-trim-seams is used.")
    parser.add_argument("--merge-strain-only", action="store_true", help="Merge only strain fields; skip the merged input image.")
    parser.add_argument("--reference-order", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--strain-source", choices=["auto", "raw", "system_corrected", "self_corrected", "relative_detrended", "decomposed"], default="decomposed")
    parser.add_argument("--with-relative-detrend", action="store_true", help="Run relative detrend during full/displacement actions. By default relative detrend is only run by relative_* actions.")
    parser.add_argument("--skip-detrend", action="store_true", help="Legacy option; relative detrend is skipped by default unless explicitly requested.")
    parser.add_argument("--skip-displacement-strain", action="store_true")
    self_group = parser.add_mutually_exclusive_group()
    self_group.add_argument("--with-self-correction", action="store_true", help="Enable optional group-middle self correction during full processing.")
    self_group.add_argument("--skip-self-correction", action="store_true", help="Legacy explicit form for keeping optional self correction disabled.")
    parser.add_argument("--self-phase-source", choices=["system_corrected", "raw"], default=None)
    parser.add_argument("--interface-x-min", type=float)
    parser.add_argument("--interface-x-max", type=float)
    parser.add_argument("--strain-vmin", type=float)
    parser.add_argument("--strain-vmax", type=float)
    parser.add_argument("--include-reference-npy", action="store_true", help="For cleanup actions: also remove explicitly exported reference NPY/data.h5 copies; reference_cache.npz is preserved.")
    parser.add_argument("--a", type=float)
    parser.add_argument("--b", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--theta", type=float)
    parser.add_argument("--no-peak-refine", action="store_true")
    parser.add_argument("--search-radius", type=float)
    parser.add_argument("--mask-fwhm", type=float)
    parser.add_argument("--truncate-sigma", type=float)
    phase_mask_group = parser.add_mutually_exclusive_group()
    phase_mask_group.add_argument("--mask-unwrapped-phase", dest="mask_unwrapped_phase", action="store_true", help="Apply valid_combined to unwrapped phase outside the protected crystal region.")
    phase_mask_group.add_argument("--keep-complete-unwrapped", dest="mask_unwrapped_phase", action="store_false", help="Keep complete unwrapped phase (default).")
    parser.set_defaults(mask_unwrapped_phase=None)
    parser.add_argument("--amplitude-threshold", "--valid-mask-threshold", dest="amplitude_threshold", type=float)
    return parser


def configure(args: argparse.Namespace, sample_id: str) -> GPAConfig:
    cfg = GPAConfig.from_yaml(args.config)
    cfg.output.root = str(Path(args.output_root) / sample_id)
    cfg.output.layout = "flat"
    cfg.output.save_png_preview = args.export in {"png", "both"}
    cfg.output.save_npy = args.export in {"npy", "both"}
    cfg.output.save_hdf5 = False
    cfg.output.png_max_pixels = args.png_max_pixels
    cfg.system_correction.polynomial_order = args.reference_order
    cfg.system_correction.extrapolation = "warn"
    if args.a is not None:
        cfg.g_vectors.a_inv_nm = args.a
    if args.b is not None:
        cfg.g_vectors.b_inv_nm = args.b
    if args.gamma is not None:
        cfg.g_vectors.gamma_deg = args.gamma
    if args.theta is not None:
        cfg.g_vectors.theta_deg = args.theta
    if args.no_peak_refine:
        cfg.g_vectors.refine_peak = False
    if args.search_radius is not None:
        cfg.g_vectors.search_radius_inv_nm = args.search_radius
    if args.mask_fwhm is not None:
        cfg.mask.spatial_resolution_fwhm_nm = args.mask_fwhm
    if args.truncate_sigma is not None:
        cfg.mask.truncate_sigma = args.truncate_sigma
    if args.amplitude_threshold is not None:
        cfg.phase.amplitude_threshold_relative = args.amplitude_threshold
    if args.mask_unwrapped_phase is not None:
        cfg.phase.apply_valid_mask_to_unwrapped = args.mask_unwrapped_phase
    if args.self_phase_source is not None:
        cfg.self_correction.phase_source = args.self_phase_source
    if args.interface_x_min is not None:
        cfg.interface.x_min_nm = args.interface_x_min
    if args.interface_x_max is not None:
        cfg.interface.x_max_nm = args.interface_x_max
    if cfg.interface.x_max_nm <= cfg.interface.x_min_nm:
        raise ValueError("--interface-x-max must be greater than --interface-x-min")
    if args.strain_vmin is not None:
        cfg.output.strain_vmin = args.strain_vmin
    if args.strain_vmax is not None:
        cfg.output.strain_vmax = args.strain_vmax
    if cfg.output.strain_vmax <= cfg.output.strain_vmin:
        raise ValueError("--strain-vmax must be greater than --strain-vmin")
    if args.merge_seam_trim_nm <= 0:
        raise ValueError("--merge-seam-trim-nm must be positive")
    return cfg


def resolve_sample_folder(sample: str, data_root: str | Path) -> tuple[str, Path]:
    direct = Path(sample)
    if direct.exists() and direct.is_dir():
        return direct.name, direct
    folder = Path(data_root) / sample
    if folder.exists() and folder.is_dir():
        return sample, folder
    # Helpful fallback for the current repo where data/raw has files directly.
    root = Path(data_root)
    if root.exists() and any(root.glob("*.dm3")):
        return sample, root
    raise FileNotFoundError(f"sample folder not found: {folder}")


def action_formats(action: str, export: str) -> tuple[bool, bool]:
    if action.endswith("_png"):
        return True, False
    if action.endswith("_npy"):
        return False, True
    return export in {"png", "both"}, export in {"npy", "both"}


def needs_reference(action: str) -> bool:
    return action in {
        "full",
        "system_corrected",
        "save_system_corrected_png",
        "save_system_corrected_npy",
        "self_corrected",
        "save_self_corrected_png",
        "save_self_corrected_npy",
        "relative_detrended",
        "save_relative_detrended_png",
        "save_relative_detrended_npy",
        "displacement_strain",
        "save_displacement_strain_png",
        "save_displacement_strain_npy",
    } or action.startswith("save_system") or action.startswith("save_relative")


def run_to_action(ctx, action: str, model=None, args=None, self_reference: SelfReference | None = None) -> None:
    if action in {"read", "save_input_png", "save_input_npy"}:
        return
    if action in {"fft", "save_fft_png", "save_fft_npy"}:
        run_fft(ctx)
        return
    if action in {"mask", "save_mask_png", "save_mask_npy"}:
        run_masks(ctx)
        return
    if "raw_phase" not in ctx.data:
        run_raw_phase(ctx)
    if action in {"raw_phase", "save_raw_phase_png", "save_raw_phase_npy"}:
        return
    if model is not None and "system_corrected" not in ctx.data:
        run_system_correction(ctx, model)
    if action in {"system_corrected", "save_system_corrected_png", "save_system_corrected_npy"}:
        return
    self_requested = action in {"self_corrected", "save_self_corrected_png", "save_self_corrected_npy"}
    should_run_self = self_requested or (
        action == "full" and (args.with_self_correction or ctx.config.self_correction.enabled_by_default) and not args.skip_self_correction
    ) or args.strain_source == "self_corrected"
    if should_run_self:
        if self_reference is None:
            raise ValueError("self correction requires the middle image reference")
        run_self_correction(ctx, self_reference)
        if self_requested or args.strain_source == "self_corrected":
            run_displacement_strain(ctx, source="self_corrected")
    if self_requested:
        return
    relative_requested = action in {"relative_detrended", "save_relative_detrended_png", "save_relative_detrended_npy"}
    should_run_relative = relative_requested or args.with_relative_detrend or args.strain_source == "relative_detrended"
    if should_run_relative and not (args.skip_detrend and not relative_requested):
        run_relative_detrend(ctx, roi=np.asarray(ctx.data["raw_phase"]["valid_combined"], dtype=bool))
    if relative_requested:
        return
    if not args.skip_displacement_strain:
        if args.strain_source == "decomposed":
            run_decomposed_displacement_strain(ctx)
            return
        run_displacement_strain(ctx, source=args.strain_source)


def clean_generated_npy(output_root: str | Path, sample_id: str, *, include_reference: bool = False) -> int:
    root = Path(output_root).resolve()
    targets = [(root / sample_id).resolve()]
    if include_reference:
        targets.append((root / "reference").resolve())
    count = 0
    for target in targets:
        if not target.exists():
            continue
        if target != root and root not in target.parents:
            raise RuntimeError(f"refuse to clean NPY outside output root: {target}")
        for path in target.rglob("*.npy"):
            path.unlink()
            count += 1
    return count


def clean_intermediate_data(output_root: str | Path, sample_id: str, *, include_reference: bool = False) -> int:
    """Remove per-image numerical intermediates while preserving final merged strain HDF5 files."""
    root = Path(output_root).resolve()
    sample_root = (root / sample_id).resolve()
    if sample_root != root and root not in sample_root.parents:
        raise RuntimeError(f"refuse to clean intermediate data outside output root: {sample_root}")
    count = 0
    if sample_root.exists():
        for path in sample_root.rglob("*"):
            if not path.is_file():
                continue
            preserve_final = path.name == "merged_strain.h5" and any(part.startswith("Merge") for part in path.relative_to(sample_root).parts)
            if preserve_final:
                continue
            if path.name in {"data.h5", "results.h5"} or path.suffix == ".npy" or path.name.startswith(".tmp_"):
                path.unlink()
                count += 1
    if include_reference:
        reference_root = (root / "reference").resolve()
        if reference_root.exists():
            for path in reference_root.rglob("*"):
                if path.is_file() and (path.name == "data.h5" or path.suffix == ".npy"):
                    path.unlink()
                    count += 1
    return count


def main() -> int:
    args = build_parser().parse_args()
    if args.action == "stitch_raw":
        sample_id, sample_folder = resolve_sample_folder(args.sample, args.data_root)
        files = scan_dm3(sample_folder, pattern=args.pattern, recursive=args.recursive)
        if args.stitch_file:
            selectors = list(args.stitch_file)
            missing = [selector for selector in selectors if not any(selector in path.name for path in files)]
            if missing:
                raise FileNotFoundError(f"--stitch-file selector(s) matched no DM3: {', '.join(missing)}")
            files = [path for path in files if any(selector in path.name for selector in selectors)]
        if len(files) < 2:
            raise ValueError("stitch_raw requires at least two selected DM3 files")
        print(f"Stitching {len(files)} DM3 image(s): {' -> '.join(path.name for path in files)}", flush=True)
        stitch_folder = Path(args.output_root) / sample_id / "StitchedRaw"
        try:
            result = stitch_raw_dm3(
                files,
                stitch_folder,
                overlap_nm=args.stitch_overlap_nm,
                overlap_tolerance_nm=args.stitch_overlap_tolerance_nm,
                max_vertical_shift_nm=args.stitch_max_vertical_shift_nm,
                min_correlation=args.stitch_min_correlation,
                blend=args.stitch_blend,
                png_max_pixels=args.png_max_pixels,
            )
        except Exception as exc:
            stitch_folder.mkdir(parents=True, exist_ok=True)
            write_json(
                stitch_folder / "stitch_failed.json",
                {
                    "status": "FAILED",
                    "source_images": [str(path) for path in files],
                    "requested_overlap_nm": args.stitch_overlap_nm,
                    "overlap_tolerance_nm": args.stitch_overlap_tolerance_nm,
                    "max_vertical_shift_nm": args.stitch_max_vertical_shift_nm,
                    "min_correlation": args.stitch_min_correlation,
                    "blend": args.stitch_blend,
                    "error": str(exc),
                },
            )
            print(f"  FAILED: {exc}")
            print(f"  QC: {stitch_folder / 'stitch_failed.json'}")
            return 1
        print(f"  OK: {result.tiff_path} shape={result.shape}, pixel={result.dx_nm:.9g} nm")
        print(f"  PNG: {result.png_path}")
        for pair in result.pair_alignments:
            print(
                f"  {pair.left_image} -> {pair.right_image}: overlap={pair.overlap_nm:.4f} nm, "
                f"dy={pair.vertical_shift_nm:.4f} nm, corr={pair.correlation:.5f}"
            )
        return 0
    if args.action in {"merge", "merge_displacement"}:
        if args.merge_seam_trim_nm <= 0:
            raise ValueError("--merge-seam-trim-nm must be positive")
        if args.strain_vmin is not None and args.strain_vmax is not None and args.strain_vmax <= args.strain_vmin:
            raise ValueError("--strain-vmax must be greater than --strain-vmin")
        sample_id = Path(args.sample).name if Path(args.sample).exists() else args.sample
        save_png, save_npy = action_formats(args.action, args.export)
        common = dict(
            save_png=save_png,
            save_npy=save_npy,
            png_max_pixels=args.png_max_pixels,
            fill_missing=args.merge_fill,
            alignment_mode=args.merge_alignment,
            strain_vmin=args.strain_vmin if args.strain_vmin is not None else -0.015,
            strain_vmax=args.strain_vmax if args.strain_vmax is not None else 0.015,
            remove_amorphous_png=args.merge_remove_amorphous,
            seam_trim_nm=args.merge_seam_trim_nm if args.merge_trim_seams else 0.0,
            strain_only=args.merge_strain_only,
        )
        if args.action == "merge_displacement":
            result = merge_displacement_then_strain(args.output_root, sample_id, source=args.merge_displacement_source, **common)
        else:
            result = merge_sample_results(args.output_root, sample_id, **common)
        print(f"Merged {len(result.ordered_images)} image(s): {' -> '.join(result.ordered_images)}")
        print(f"  OK: {result.folder} ({len(result.written)} file(s))")
        for warning in result.warnings:
            print(f"  WARNING: {warning}")
        return 0
    if args.action == "clean_npy":
        sample_id = Path(args.sample).name if Path(args.sample).exists() else args.sample
        count = clean_generated_npy(args.output_root, sample_id, include_reference=args.include_reference_npy)
        print(f"Deleted {count} generated NPY file(s).")
        return 0
    if args.action == "clean_intermediate":
        sample_id = Path(args.sample).name if Path(args.sample).exists() else args.sample
        count = clean_intermediate_data(args.output_root, sample_id, include_reference=args.include_reference_npy)
        print(f"Deleted {count} intermediate numerical file(s); final merged_strain.h5 files were preserved.")
        return 0
    sample_id, sample_folder = resolve_sample_folder(args.sample, args.data_root)
    cfg = configure(args, sample_id)
    save_png, save_npy = action_formats(args.action, args.export)
    files = scan_dm3(sample_folder, pattern=args.pattern, recursive=args.recursive)
    if not files:
        print(f"No DM3 files found in {sample_folder}")
        return 1

    model = None
    if needs_reference(args.action):
        print(f"Building averaged reference from {args.reference_dir} ...", flush=True)
        ref_cfg = configure(args, "reference")
        ref_result = build_average_reference_model(
            args.reference_dir,
            ref_cfg,
            output_folder=Path(args.output_root) / "reference",
            pattern=args.pattern,
            recursive=args.recursive,
            save_png=save_png,
            save_npy=save_npy,
            png_max_pixels=args.png_max_pixels,
        )
        model = ref_result.model
        print(f"Reference average: {len(ref_result.reference_paths)} file(s), output={ref_result.output_folder}")

    prefixes = ACTION_PREFIXES[args.action]
    self_reference = None
    prepared_middle = None
    self_needed = args.action in {"self_corrected", "save_self_corrected_png", "save_self_corrected_npy"} or (
        args.action == "full" and (args.with_self_correction or cfg.self_correction.enabled_by_default) and not args.skip_self_correction
    ) or args.strain_source == "self_corrected"
    if self_needed:
        middle_path = files[len(files) // 2]
        print(f"Preparing group-middle self reference: {middle_path.name} ...", flush=True)
        prepared_middle = load_context(middle_path, cfg)
        run_raw_phase(prepared_middle)
        if cfg.self_correction.phase_source == "system_corrected":
            if model is None:
                raise ValueError("system-corrected self reference requires the shared system model")
            run_system_correction(prepared_middle, model)
            phase_data = prepared_middle.data["system_corrected"]
            phi1 = phase_data["phi1_system_corrected"]
            phi2 = phase_data["phi2_system_corrected"]
        else:
            phase_data = prepared_middle.data["raw_phase"]
            phi1 = phase_data["phi1_unwrapped"]
            phi2 = phase_data["phi2_unwrapped"]
        self_reference = SelfReference(
            phi1=np.asarray(phi1), phi2=np.asarray(phi2), valid=np.asarray(prepared_middle.data["raw_phase"]["valid_combined"], dtype=bool),
            dx_nm=prepared_middle.meta.dx_nm, dy_nm=prepared_middle.meta.dy_nm, source_image=middle_path.name,
            phase_source=cfg.self_correction.phase_source,
        )
    failures = 0
    for path in files:
        try:
            print(f"Processing {path.name} [{args.action}] ...", flush=True)
            ctx = prepared_middle if prepared_middle is not None and path == files[len(files) // 2] else load_context(path, cfg)
            run_to_action(ctx, args.action, model=model, args=args, self_reference=self_reference)
            out_folder = flat_image_folder(args.output_root, sample_id, path)
            written = export_flat_context(
                ctx,
                out_folder,
                save_png=save_png,
                save_npy=save_npy,
                png_max_pixels=args.png_max_pixels,
                only_prefixes=prefixes,
            )
            print(f"  OK: {out_folder} ({len(written)} file(s))")
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {path}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
