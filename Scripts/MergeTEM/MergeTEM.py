"""Stitch ordered TEM tiles horizontally or vertically by verified overlap.

Edit INPUTS, AXIS and OUTPUT below to run directly in Python, or import MergeTEM.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 直接运行或经总入口调用时不写 .pyc。

from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, rotate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts" / "GPA"))
from result_paths import result_path
from core.export import write_json
from core.io_dm import read_image
from core.raw_stitch import (
    _blend_pair, _estimate_alignment, _fit_intensity, _normalized_correlation,
    _overlap_views, _save_preview,
)

INPUTS: list[str] = []  # Ordered left-to-right or top-to-bottom.
AXIS = "horizontal"  # "horizontal" or "vertical"
PROJECT_ID = "example"  # 独立运行时修改为本次项目名。
OUTPUT = ROOT / "Results" / PROJECT_ID / "TEM_merge"
# 独立运行时在这里设置配准参数；总流程从 config.yaml 的 merge_tem 段传参。
MERGE_OPTIONS = {
    "overlap_min_nm": 5.0,
    "overlap_max_nm": 30.0,
    "max_cross_shift_nm": 5.0,
    "rotation_range_deg": 0.0,
    "rotation_step_deg": 0.5,
    "contrast_tolerance": 0.05,
    "force_best_effort": False,
    "dx_nm": None,  # 非 DM3 图像需设正数，单位 nm/px。
    "dy_nm": None,
}


def _structure_score(left: np.ndarray, right: np.ndarray) -> float:
    """Score specimen-scale structure after suppressing atomic lattice peaks."""
    stride = max(1, int(np.ceil(min(left.shape) / 700)))
    a = np.asarray(left[::stride, ::stride], dtype=np.float32)
    b = np.asarray(right[::stride, ::stride], dtype=np.float32)
    a = gaussian_filter(a, 3.0) - gaussian_filter(a, 30.0)
    b = gaussian_filter(b, 3.0) - gaussian_filter(b, 30.0)
    return _normalized_correlation(a, b, stride=1)


def _global_contrast(left: np.ndarray, right: np.ndarray, tolerance: float) -> tuple[float, float, str]:
    """Use robust whole-tile statistics, avoiding a dubious narrow overlap."""
    a = np.percentile(left[::8, ::8], [5, 50, 95])
    b = np.percentile(right[::8, ::8], [5, 50, 95])
    span_a, span_b = a[2] - a[0], b[2] - b[0]
    if span_a <= 0 or span_b <= 0:
        return 1.0, 0.0, "unchanged_flat"
    if abs(span_a / span_b - 1) <= tolerance and abs(a[1] - b[1]) <= tolerance * span_a:
        return 1.0, 0.0, "unchanged_similar"
    gain = float(np.clip(span_a / span_b, 0.5, 2.0))
    offset = float(a[1] - gain * b[1])
    return gain, offset, "matched_global_percentiles"


def MergeTEM(
    paths: list[str | Path], output_folder: str | Path, *,
    axis: str = "horizontal", overlap_min_nm: float = 5.0,
    overlap_max_nm: float = 30.0, max_cross_shift_nm: float = 5.0,
    min_atomic_correlation: float = 0.65,
    min_structure_correlation: float = 0.35,
    blend: str = "cosine", dx_nm: float | None = None,
    dy_nm: float | None = None, png_max_pixels: int = 4_000_000,
    rotation_range_deg: float = 0.0, rotation_step_deg: float = 0.5,
    contrast_tolerance: float = 0.05, force_best_effort: bool = False,
    output_stem: str = "merged_tem",
) -> dict:
    """Read 2-D images and save calibrated float32 TIFF, PNG and alignment QC.

    Input order is explicit. Vertical means first tile on top, last at bottom.
    Optional rigid rotation is searched; no scaling or non-rigid warp is applied.
    """
    if axis not in {"horizontal", "vertical"}:
        raise ValueError("axis must be horizontal or vertical")
    if len(paths) < 2 or not 0 < overlap_min_nm < overlap_max_nm or max_cross_shift_nm < 0:
        raise ValueError("need >=2 images, 0 < min overlap < max overlap and nonnegative cross shift")
    if blend not in {"cosine", "hard_seam"}:
        raise ValueError("blend must be cosine or hard_seam")
    if rotation_range_deg < 0 or rotation_step_deg <= 0 or contrast_tolerance < 0:
        raise ValueError("rotation range, step and contrast tolerance must be valid")
    sources = [Path(p) for p in paths]
    first = read_image(sources[0], dx_nm, dy_nm)
    pixel_x, pixel_y = first.metadata.dx_nm, first.metadata.dy_nm
    along = pixel_x if axis == "horizontal" else pixel_y
    across = pixel_y if axis == "horizontal" else pixel_x
    center_px = round((overlap_min_nm + overlap_max_nm) / (2 * along))
    tolerance_px = round((overlap_max_nm - overlap_min_nm) / (2 * along))
    cross_px = round(max_cross_shift_nm / across)
    canvas = np.asarray(first.image, dtype=np.float32)
    previous_source_image = canvas
    alignments: list[dict] = []
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    qc_path = out / ("merge_tem_qc.json" if output_stem == "merged_tem" else f"{output_stem}_qc.json")
    for source in sources[1:]:
        item = read_image(source, dx_nm, dy_nm)
        if not np.isclose(item.metadata.dx_nm, pixel_x, rtol=1e-4) or not np.isclose(item.metadata.dy_nm, pixel_y, rtol=1e-4):
            raise ValueError(f"pixel scale differs for {source.name}; resampling is not automatic")
        moving = np.asarray(item.image, dtype=np.float32)
        left = canvas if axis == "horizontal" else canvas.T
        try:
            angles = np.arange(-rotation_range_deg, rotation_range_deg + rotation_step_deg * 0.5, rotation_step_deg)
            if not np.any(np.isclose(angles, 0)):
                angles = np.sort(np.append(angles, 0.0))
            candidates = []
            for angle in angles:
                rotated = moving if abs(angle) < 1e-12 else rotate(moving, float(angle), reshape=False, order=1, mode="nearest")
                trial = rotated if axis == "horizontal" else rotated.T
                try:
                    overlap, shift, atomic, margin = _estimate_alignment(
                        left, trial, expected_overlap_px=center_px,
                        overlap_tolerance_px=tolerance_px,
                        max_vertical_shift_px=max(1, cross_px),
                    )
                    a, b = _overlap_views(left, trial, overlap, shift)
                    structure = _structure_score(a, b)
                    candidates.append((0.5 * atomic + 0.5 * structure, float(angle),
                                       overlap, shift, atomic, structure, margin))
                except ValueError:
                    continue
            if not candidates:
                raise ValueError("no valid overlap candidates in requested range")
            _, angle, overlap, shift, atomic, structure, peak_margin = max(candidates)
            rotated = moving if abs(angle) < 1e-12 else rotate(moving, angle, reshape=False, order=1, mode="nearest")
            right = rotated if axis == "horizontal" else rotated.T
            a, b = _overlap_views(left, right, overlap, shift)
            record = {
                "first": sources[0].name if not alignments else sources[len(alignments)].name,
                "second": source.name, "axis": axis,
                "overlap_px": overlap, "overlap_nm": overlap * along,
                "cross_shift_px": shift, "cross_shift_nm": shift * across,
                "atomic_correlation": atomic,
                "structure_correlation": structure,
                "peak_margin": peak_margin,
                "rotation_deg": angle,
            }
            if not force_best_effort and (atomic < min_atomic_correlation or structure < min_structure_correlation):
                raise ValueError(f"ambiguous overlap: atomic={atomic:.3f}, structure={structure:.3f}")
            gain, offset, contrast_action = _global_contrast(previous_source_image, moving, contrast_tolerance)
            rmse = float(np.sqrt(np.mean((a[::4, ::4] - (gain * b[::4, ::4] + offset)) ** 2)))
            joined, seam = _blend_pair(left, right, overlap_px=overlap,
                                        vertical_shift_px=shift, gain=gain, offset=offset, mode=blend)
            record.update(gain=gain, offset=offset, contrast_action=contrast_action,
                          rmse=rmse, seam_px=seam,
                          status="best_effort_unverified" if force_best_effort and
                          (atomic < min_atomic_correlation or structure < min_structure_correlation) else "accepted")
            alignments.append(record)
            canvas = joined if axis == "horizontal" else joined.T
            previous_source_image = moving
            del item, moving, joined
        except Exception as exc:
            write_json(qc_path, {"status": "rejected", "sources": [str(p) for p in sources],
                                 "accepted_pairs": alignments, "failed_pair": source.name, "error": str(exc)})
            raise
    tiff = out / f"{output_stem}.tif"
    png = out / f"{output_stem}.png"
    tifffile.imwrite(tiff, canvas, photometric="minisblack", bigtiff=canvas.nbytes >= 4_000_000_000,
                     resolution=(1 / pixel_x, 1 / pixel_y),
                     metadata={"axes": "YX", "unit": "nm", "dx_nm": pixel_x, "dy_nm": pixel_y})
    _save_preview(png, canvas, png_max_pixels)
    result = {"status": "best_effort_unverified" if force_best_effort else "completed", "axis": axis, "sources": [str(p) for p in sources],
              "shape": list(canvas.shape), "dx_nm": pixel_x, "dy_nm": pixel_y,
              "overlap_range_nm": [overlap_min_nm, overlap_max_nm],
              "min_atomic_correlation": min_atomic_correlation,
              "min_structure_correlation": min_structure_correlation,
              "rotation_range_deg": rotation_range_deg, "contrast_tolerance": contrast_tolerance,
              "pairs": alignments, "tiff": str(tiff), "png": str(png)}
    write_json(qc_path, result)
    return result


def main() -> dict:
    """Run INPUTS and MERGE_OPTIONS set at the top of this file."""
    if len(INPUTS) < 2:
        raise SystemExit("Set INPUTS to at least two image paths, in stitching order")
    return MergeTEM(INPUTS, result_path(OUTPUT), axis=AXIS, **MERGE_OPTIONS)


if __name__ == "__main__":
    print(main())
