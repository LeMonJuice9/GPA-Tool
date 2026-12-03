from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import tifffile
from scipy import ndimage
from skimage.feature import match_template

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .export import write_json
from .io_dm import read_dm3
from .models import ImageData


@dataclass(frozen=True)
class PairAlignment:
    left_image: str
    right_image: str
    overlap_px: int
    overlap_nm: float
    vertical_shift_px: int
    vertical_shift_nm: float
    correlation: float
    peak_margin: float
    gain: float
    offset: float
    rmse_after_intensity_match: float
    seam_column_px: int


@dataclass(frozen=True)
class StitchResult:
    output_folder: Path
    tiff_path: Path
    png_path: Path
    metadata_path: Path
    shape: tuple[int, int]
    dx_nm: float
    dy_nm: float
    pair_alignments: list[PairAlignment]


def _block_mean(array: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(array, dtype=np.float32)
    ny = array.shape[0] // factor * factor
    nx = array.shape[1] // factor * factor
    trimmed = np.asarray(array[:ny, :nx], dtype=np.float32)
    return trimmed.reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3), dtype=np.float32)


def _overlap_views(left: np.ndarray, right: np.ndarray, overlap_px: int, vertical_shift_px: int) -> tuple[np.ndarray, np.ndarray]:
    if overlap_px <= 0 or overlap_px >= min(left.shape[1], right.shape[1]):
        raise ValueError("overlap width must be positive and smaller than both image widths")
    y0 = max(0, vertical_shift_px)
    y1 = min(left.shape[0], vertical_shift_px + right.shape[0])
    if y1 - y0 < 32:
        raise ValueError("vertical shift leaves too little common image height")
    left_view = left[y0:y1, left.shape[1] - overlap_px :]
    right_view = right[y0 - vertical_shift_px : y1 - vertical_shift_px, :overlap_px]
    return left_view, right_view


def _normalized_correlation(left: np.ndarray, right: np.ndarray, stride: int = 3) -> float:
    a = np.asarray(left[::stride, ::stride], dtype=np.float32)
    b = np.asarray(right[::stride, ::stride], dtype=np.float32)
    a_mean = float(np.mean(a, dtype=np.float64))
    b_mean = float(np.mean(b, dtype=np.float64))
    aa = a - a_mean
    bb = b - b_mean
    denominator = float(np.sqrt(np.sum(aa * aa, dtype=np.float64) * np.sum(bb * bb, dtype=np.float64)))
    if denominator <= 0:
        return -1.0
    return float(np.sum(aa * bb, dtype=np.float64) / denominator)


def _estimate_alignment(
    left: np.ndarray,
    right: np.ndarray,
    *,
    expected_overlap_px: int,
    overlap_tolerance_px: int,
    max_vertical_shift_px: int,
    downsample: int = 4,
) -> tuple[int, int, float, float]:
    max_overlap = min(expected_overlap_px + overlap_tolerance_px, left.shape[1] - 2, right.shape[1] - 2)
    min_overlap = max(32, expected_overlap_px - overlap_tolerance_px)
    if min_overlap >= max_overlap:
        raise ValueError("overlap search interval is empty")

    left_edge = left[:, -max_overlap:]
    right_edge = right[:, :max_overlap]
    left_small = _block_mean(left_edge, downsample)
    right_small = _block_mean(right_edge, downsample)
    max_y_small = max(1, int(np.ceil(max_vertical_shift_px / downsample)))
    min_overlap_small = max(8, int(np.floor(min_overlap / downsample)))
    expected_small = max(12, int(round(expected_overlap_px / downsample)))
    template_width = max(12, min(expected_small // 2, min_overlap_small - 2))
    if left_small.shape[0] <= 2 * max_y_small + 16:
        raise ValueError("maximum vertical shift is too large for the image height")
    template = left_small[max_y_small:-max_y_small, -template_width:]

    # Matching uses a gently smoothed copy only. The source atom images are never filtered.
    template_match = ndimage.gaussian_filter(template, sigma=0.7)
    search_match = ndimage.gaussian_filter(right_small, sigma=0.7)
    response = match_template(search_match, template_match, pad_input=False)
    allowed_x0 = max(0, int(np.floor((min_overlap - template_width * downsample) / downsample)))
    allowed_x1 = min(response.shape[1], int(np.ceil((max_overlap - template_width * downsample) / downsample)) + 1)
    if allowed_x0 >= allowed_x1:
        raise ValueError("no valid coarse overlap candidates")
    # A previous pair may have cropped the canvas height. Limit the template
    # peak to shifts that can still be refined within max_vertical_shift_px.
    allowed_y0 = max(0, int(np.floor(max_y_small - max_vertical_shift_px / downsample)))
    allowed_y1 = min(response.shape[0], int(np.ceil(max_y_small + max_vertical_shift_px / downsample)) + 1)
    if allowed_y0 >= allowed_y1:
        raise ValueError("no valid coarse vertical-shift candidates")
    constrained = response[allowed_y0:allowed_y1, allowed_x0:allowed_x1]
    coarse_index = np.unravel_index(int(np.nanargmax(constrained)), constrained.shape)
    coarse_y = int(coarse_index[0] + allowed_y0)
    coarse_x = int(coarse_index[1] + allowed_x0)
    coarse_overlap = int(round((coarse_x + template_width) * downsample))
    coarse_vertical = int(round((max_y_small - coarse_y) * downsample))

    candidates: list[tuple[float, int, int]] = []
    x_radius = max(4, 2 * downsample)
    y_radius = max(8, 6 * downsample)
    for overlap_px in range(max(min_overlap, coarse_overlap - x_radius), min(max_overlap, coarse_overlap + x_radius) + 1):
        for vertical_px in range(
            max(-max_vertical_shift_px, coarse_vertical - y_radius),
            min(max_vertical_shift_px, coarse_vertical + y_radius) + 1,
        ):
            a, b = _overlap_views(left, right, overlap_px, vertical_px)
            # Exclude a narrow image boundary from scoring while keeping the full overlap for blending.
            margin = min(16, max(0, a.shape[0] // 20))
            if margin:
                a = a[margin:-margin]
                b = b[margin:-margin]
            candidates.append((_normalized_correlation(a, b, stride=5), overlap_px, vertical_px))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        raise ValueError("no overlap candidates near coarse estimate within the allowed shift")
    _, wide_overlap, wide_vertical = candidates[0]
    candidates = []
    for overlap_px in range(max(min_overlap, wide_overlap - 3), min(max_overlap, wide_overlap + 3) + 1):
        for vertical_px in range(
            max(-max_vertical_shift_px, wide_vertical - 3),
            min(max_vertical_shift_px, wide_vertical + 3) + 1,
        ):
            a, b = _overlap_views(left, right, overlap_px, vertical_px)
            margin = min(16, max(0, a.shape[0] // 20))
            if margin:
                a = a[margin:-margin]
                b = b[margin:-margin]
            candidates.append((_normalized_correlation(a, b, stride=2), overlap_px, vertical_px))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        raise ValueError("no overlap candidates during fine alignment")
    best_score, best_overlap, best_vertical = candidates[0]
    second_scores = [
        score
        for score, overlap_px, vertical_px in candidates[1:]
        if abs(overlap_px - best_overlap) > 1 or abs(vertical_px - best_vertical) > 1
    ]
    second_score = max(second_scores, default=-1.0)
    return best_overlap, best_vertical, best_score, best_score - second_score


def _fit_intensity(left: np.ndarray, right: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(left[::2, ::2], dtype=np.float32).reshape(-1)
    b = np.asarray(right[::2, ::2], dtype=np.float32).reshape(-1)
    low_a, high_a = np.percentile(a, [1.0, 99.0])
    low_b, high_b = np.percentile(b, [1.0, 99.0])
    keep = (a >= low_a) & (a <= high_a) & (b >= low_b) & (b <= high_b)
    a = a[keep]
    b = b[keep]
    matrix = np.column_stack([b, np.ones_like(b)])
    gain, offset = np.linalg.lstsq(matrix, a, rcond=None)[0]
    gain = float(np.clip(gain, 0.5, 2.0))
    offset = float(offset)
    residual = a - (gain * b + offset)
    rmse = float(np.sqrt(np.mean(residual * residual, dtype=np.float64)))
    return gain, offset, rmse


def _blend_pair(
    left: np.ndarray,
    right: np.ndarray,
    *,
    overlap_px: int,
    vertical_shift_px: int,
    gain: float,
    offset: float,
    mode: str,
) -> tuple[np.ndarray, int]:
    y0 = max(0, vertical_shift_px)
    y1 = min(left.shape[0], vertical_shift_px + right.shape[0])
    left_crop = np.asarray(left[y0:y1], dtype=np.float32)
    right_crop = np.asarray(right[y0 - vertical_shift_px : y1 - vertical_shift_px], dtype=np.float32)
    right_corrected = right_crop * np.float32(gain) + np.float32(offset)
    placement_x = left_crop.shape[1] - overlap_px
    output_width = placement_x + right_corrected.shape[1]
    output = np.empty((left_crop.shape[0], output_width), dtype=np.float32)
    output[:, :placement_x] = left_crop[:, :placement_x]
    if mode == "cosine":
        phase = np.linspace(0.0, np.pi, overlap_px, dtype=np.float32)
        right_weight = (0.5 - 0.5 * np.cos(phase))[None, :]
        output[:, placement_x : left_crop.shape[1]] = (
            left_crop[:, placement_x:] * (1.0 - right_weight) + right_corrected[:, :overlap_px] * right_weight
        )
        seam_column = placement_x + overlap_px // 2
    elif mode == "hard_seam":
        difference = np.mean(np.abs(left_crop[:, placement_x:] - right_corrected[:, :overlap_px]), axis=0)
        seam_local = int(np.argmin(difference))
        output[:, placement_x : placement_x + seam_local] = left_crop[:, placement_x : placement_x + seam_local]
        output[:, placement_x + seam_local : left_crop.shape[1]] = right_corrected[:, seam_local:overlap_px]
        seam_column = placement_x + seam_local
    else:
        raise ValueError(f"unsupported blend mode: {mode}")
    output[:, left_crop.shape[1] :] = right_corrected[:, overlap_px:]
    return output, seam_column


def _append_image(
    stitched: np.ndarray,
    left_name: str,
    item: ImageData,
    *,
    expected_overlap_px: int,
    overlap_tolerance_px: int,
    max_vertical_shift_px: int,
    min_correlation: float,
    blend: str,
    dx_nm: float,
    dy_nm: float,
) -> tuple[np.ndarray, PairAlignment]:
    right = np.asarray(item.image, dtype=np.float32)
    overlap_px, vertical_px, correlation, peak_margin = _estimate_alignment(
        stitched,
        right,
        expected_overlap_px=expected_overlap_px,
        overlap_tolerance_px=overlap_tolerance_px,
        max_vertical_shift_px=max_vertical_shift_px,
    )
    if correlation < min_correlation:
        raise ValueError(
            f"registration rejected for {left_name} -> {item.metadata.filename}: "
            f"correlation {correlation:.4f} < {min_correlation:.4f}; "
            f"best overlap={overlap_px * dx_nm:.4f} nm, "
            f"vertical shift={vertical_px * dy_nm:.4f} nm, peak margin={peak_margin:.4f}"
        )
    left_overlap, right_overlap = _overlap_views(stitched, right, overlap_px, vertical_px)
    gain, offset, rmse = _fit_intensity(left_overlap, right_overlap)
    merged, seam_column = _blend_pair(
        stitched,
        right,
        overlap_px=overlap_px,
        vertical_shift_px=vertical_px,
        gain=gain,
        offset=offset,
        mode=blend,
    )
    alignment = PairAlignment(
        left_image=left_name,
        right_image=item.metadata.filename,
        overlap_px=overlap_px,
        overlap_nm=overlap_px * dx_nm,
        vertical_shift_px=vertical_px,
        vertical_shift_nm=vertical_px * dy_nm,
        correlation=correlation,
        peak_margin=peak_margin,
        gain=gain,
        offset=offset,
        rmse_after_intensity_match=rmse,
        seam_column_px=seam_column,
    )
    return merged, alignment


def stitch_image_data(
    images: Iterable[ImageData],
    *,
    overlap_nm: float,
    overlap_tolerance_nm: float,
    max_vertical_shift_nm: float,
    min_correlation: float,
    blend: str,
) -> tuple[np.ndarray, list[PairAlignment], float, float]:
    items = list(images)
    if len(items) < 2:
        raise ValueError("stitch_raw requires at least two images")
    dx_nm = float(items[0].metadata.dx_nm)
    dy_nm = float(items[0].metadata.dy_nm)
    for item in items[1:]:
        if not np.isclose(item.metadata.dx_nm, dx_nm, rtol=1e-4, atol=1e-8) or not np.isclose(
            item.metadata.dy_nm, dy_nm, rtol=1e-4, atol=1e-8
        ):
            raise ValueError("all stitched images must have matching dx_nm and dy_nm")
    if overlap_nm <= 0 or overlap_tolerance_nm < 0 or max_vertical_shift_nm < 0:
        raise ValueError("stitch overlap must be positive and tolerances must be non-negative")

    expected_overlap_px = max(2, int(round(overlap_nm / dx_nm)))
    overlap_tolerance_px = max(2, int(round(overlap_tolerance_nm / dx_nm)))
    max_vertical_shift_px = max(1, int(round(max_vertical_shift_nm / dy_nm)))
    stitched = np.asarray(items[0].image, dtype=np.float32)
    left_name = items[0].metadata.filename
    alignments: list[PairAlignment] = []
    for item in items[1:]:
        merged, alignment = _append_image(
            stitched,
            left_name,
            item,
            expected_overlap_px=expected_overlap_px,
            overlap_tolerance_px=overlap_tolerance_px,
            max_vertical_shift_px=max_vertical_shift_px,
            min_correlation=min_correlation,
            blend=blend,
            dx_nm=dx_nm,
            dy_nm=dy_nm,
        )
        alignments.append(alignment)
        stitched = merged
        left_name = item.metadata.filename
    return stitched, alignments, dx_nm, dy_nm


def _save_preview(path: Path, image: np.ndarray, max_pixels: int) -> None:
    factor = max(1, int(np.ceil(np.sqrt(image.size / max(1, max_pixels)))))
    preview = np.asarray(image[::factor, ::factor], dtype=np.float32)
    vmin, vmax = np.percentile(preview[np.isfinite(preview)], [0.2, 99.8])
    plt.imsave(path, preview, cmap="gray", vmin=float(vmin), vmax=float(vmax), origin="upper")


def stitch_raw_dm3(
    paths: list[str | Path],
    output_folder: str | Path,
    *,
    overlap_nm: float = 10.0,
    overlap_tolerance_nm: float = 2.0,
    max_vertical_shift_nm: float = 5.0,
    min_correlation: float = 0.65,
    blend: str = "cosine",
    png_max_pixels: int = 4_000_000,
) -> StitchResult:
    sources = [Path(path) for path in paths]
    if len(sources) < 2:
        raise ValueError("stitch_raw requires at least two images")
    if overlap_nm <= 0 or overlap_tolerance_nm < 0 or max_vertical_shift_nm < 0:
        raise ValueError("stitch overlap must be positive and tolerances must be non-negative")
    if not -1.0 <= min_correlation <= 1.0:
        raise ValueError("min_correlation must be in [-1, 1]")
    if overlap_nm <= 0 or overlap_tolerance_nm < 0 or max_vertical_shift_nm < 0:
        raise ValueError("stitch overlap must be positive and tolerances must be non-negative")
    if not -1.0 <= min_correlation <= 1.0:
        raise ValueError("min_correlation must be in [-1, 1]")
    first = read_dm3(sources[0])
    dx_nm = float(first.metadata.dx_nm)
    dy_nm = float(first.metadata.dy_nm)
    expected_overlap_px = max(2, int(round(overlap_nm / dx_nm)))
    overlap_tolerance_px = max(2, int(round(overlap_tolerance_nm / dx_nm)))
    max_vertical_shift_px = max(1, int(round(max_vertical_shift_nm / dy_nm)))
    stitched = np.asarray(first.image, dtype=np.float32)
    left_name = first.metadata.filename
    alignments: list[PairAlignment] = []
    del first
    for source in sources[1:]:
        item = read_dm3(source)
        if not np.isclose(item.metadata.dx_nm, dx_nm, rtol=1e-4, atol=1e-8) or not np.isclose(
            item.metadata.dy_nm, dy_nm, rtol=1e-4, atol=1e-8
        ):
            raise ValueError("all stitched images must have matching dx_nm and dy_nm")
        merged, alignment = _append_image(
            stitched,
            left_name,
            item,
            expected_overlap_px=expected_overlap_px,
            overlap_tolerance_px=overlap_tolerance_px,
            max_vertical_shift_px=max_vertical_shift_px,
            min_correlation=min_correlation,
            blend=blend,
            dx_nm=dx_nm,
            dy_nm=dy_nm,
        )
        alignments.append(alignment)
        stitched = merged
        left_name = item.metadata.filename
        del item, merged
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    tiff_path = out / "stitched_tem.tif"
    png_path = out / "stitched_tem.png"
    metadata_path = out / "stitch_metadata.json"
    tifffile.imwrite(
        tiff_path,
        stitched,
        photometric="minisblack",
        bigtiff=stitched.nbytes >= 4_000_000_000,
        resolution=(1.0 / dx_nm, 1.0 / dy_nm),
        metadata={"axes": "YX", "unit": "nm", "dx_nm": dx_nm, "dy_nm": dy_nm},
    )
    _save_preview(png_path, stitched, png_max_pixels)
    write_json(
        metadata_path,
        {
            "format": "lossless float32 TIFF; native DM3 writing is not supported by RosettaSciIO/ncempy",
            "source_images": [str(path) for path in sources],
            "shape": list(stitched.shape),
            "dtype": str(stitched.dtype),
            "dx_nm": dx_nm,
            "dy_nm": dy_nm,
            "fov_x_nm": stitched.shape[1] * dx_nm,
            "fov_y_nm": stitched.shape[0] * dy_nm,
            "requested_overlap_nm": overlap_nm,
            "overlap_tolerance_nm": overlap_tolerance_nm,
            "max_vertical_shift_nm": max_vertical_shift_nm,
            "min_correlation": min_correlation,
            "blend": blend,
            "pair_alignments": [asdict(item) for item in alignments],
        },
    )
    shape = tuple(int(value) for value in stitched.shape)
    del stitched
    return StitchResult(out, tiff_path, png_path, metadata_path, shape, dx_nm, dy_nm, alignments)
