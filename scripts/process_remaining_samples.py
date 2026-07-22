from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


# =============================================================================
# 用户配置区：通常只需要修改这一段，然后保存并运行脚本。
#
# 1. 选择处理范围：
#    PROCESS_SCOPE = "all"     处理 data/raw 下所有样品文件夹（默认）
#    PROCESS_SCOPE = "single"  只处理 SINGLE_SAMPLE 指定的一个样品
#
# 2. 选择可选功能：把对应变量改成 True 即启用；False 表示使用 GPA 默认行为。
#    当前默认：完整 unwrapped phase、不做 relative detrend、不做 self correction、
#    做常规应变拼接、不做位移优先拼接、不删除非晶区、不裁接缝。
#
# 3. 运行方法（在项目根目录执行）：
#    .\.venv\Scripts\python.exe scripts\process_remaining_samples.py
#    或激活虚拟环境后：python scripts\process_remaining_samples.py
# =============================================================================
PROCESS_SCOPE = "single"  # 只能写 "all" 或 "single"
SINGLE_SAMPLE = "5-20260105-etch-1100nm"
SKIP_SAMPLES: list[str] = []  # 批量模式下不处理的样品名；例如 ["Sample01"]

# GPA 单图/整组处理选项
WITH_RELATIVE_DETREND = True
WITH_SELF_CORRECTION = True
MASK_UNWRAPPED_PHASE = False
VALID_MASK_THRESHOLD = 0.15
STRAIN_VMIN = -0.005
STRAIN_VMAX = 0.015

# 拼接选项
RUN_DIRECT_STRAIN_MERGE = True
RUN_DISPLACEMENT_MERGE = True
DISPLACEMENT_MERGE_SOURCE = "system_corrected"
MERGE_STRAIN_ONLY = True
MERGE_REMOVE_AMORPHOUS = True
MERGE_TRIM_SEAMS = True
MERGE_SEAM_TRIM_NM = 3.0
MERGE_FILL = "nan"

# 输出选项。命令中的 legacy "npy" 表示压缩 HDF5 数值数据，不再生成逐数组 NPY。
# full 必须保留 HDF5 到所有拼接结束；CLEAN_INTERMEDIATE_DATA 会在最后删除单图中间数据。
FULL_EXPORT = "both"
MERGE_EXPORT = "both"
CLEAN_INTERMEDIATE_DATA = True
INCLUDE_REFERENCE_NPY_IN_CLEANUP = False

# 路径通常不需要修改。
DATA_ROOT = "data/raw"
REFERENCE_DIR = "data/reference"
OUTPUT_ROOT = "results"


WORKSPACE = Path(__file__).resolve().parents[1]


def run_command(command: list[str]) -> None:
    print("RUN:", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=WORKSPACE)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}")


def build_parser() -> argparse.ArgumentParser:
    """Command-line overrides are optional; editing the configuration block is the normal workflow."""
    parser = argparse.ArgumentParser(description="Batch-process all GPA samples or one selected sample.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all-samples", action="store_true", help="Override PROCESS_SCOPE and process every sample folder.")
    scope.add_argument("--sample", help="Override PROCESS_SCOPE and process only this sample folder name.")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--reference-dir", default=REFERENCE_DIR)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--skip", action="append", default=None, help="Sample to skip in all-samples mode; repeat as needed.")
    relative_group = parser.add_mutually_exclusive_group()
    relative_group.add_argument("--with-relative-detrend", dest="relative_detrend", action="store_true")
    relative_group.add_argument("--without-relative-detrend", dest="relative_detrend", action="store_false")
    self_group = parser.add_mutually_exclusive_group()
    self_group.add_argument("--with-self-correction", dest="self_correction", action="store_true")
    self_group.add_argument("--without-self-correction", dest="self_correction", action="store_false")
    parser.add_argument("--mask-unwrapped-phase", action="store_true")
    parser.add_argument("--valid-mask-threshold", type=float)
    displacement_group = parser.add_mutually_exclusive_group()
    displacement_group.add_argument("--with-displacement-merge", dest="displacement_merge", action="store_true")
    displacement_group.add_argument("--without-displacement-merge", dest="displacement_merge", action="store_false")
    parser.add_argument("--merge-displacement-source", choices=["raw", "system_corrected", "self_corrected", "relative_detrended"])
    parser.add_argument("--skip-direct-merge", action="store_true")
    parser.add_argument("--merge-remove-amorphous", action="store_true")
    parser.add_argument("--merge-trim-seams", action="store_true")
    parser.add_argument("--merge-seam-trim-nm", type=float)
    parser.add_argument("--strain-vmin", type=float)
    parser.add_argument("--strain-vmax", type=float)
    parser.add_argument("--keep-npy", action="store_true", help="Legacy name: keep per-image intermediate HDF5/NPY data.")
    parser.add_argument("--include-reference-npy", action="store_true")
    parser.set_defaults(relative_detrend=None, self_correction=None, displacement_merge=None)
    return parser


def select_samples(data_root: Path, *, scope: str, single_sample: str, skipped: set[str]) -> list[Path]:
    if scope not in {"all", "single"}:
        raise ValueError('PROCESS_SCOPE must be either "all" or "single"')
    if not data_root.exists():
        raise FileNotFoundError(f"data root not found: {data_root}")
    if scope == "single":
        target = data_root / single_sample
        if not target.is_dir():
            raise FileNotFoundError(f"sample folder not found: {target}")
        return [target]
    return sorted(
        [path for path in data_root.iterdir() if path.is_dir() and path.name not in skipped],
        key=lambda path: path.name,
    )


def validate_settings(
    *,
    with_relative: bool,
    with_self: bool,
    run_direct_merge: bool,
    run_displacement_merge: bool,
    displacement_source: str,
    seam_trim_nm: float,
    strain_vmin: float,
    strain_vmax: float,
) -> None:
    if FULL_EXPORT not in {"npy", "both"} and (run_direct_merge or run_displacement_merge):
        raise ValueError('FULL_EXPORT must be "npy" or "both" when a merge step is enabled')
    if MERGE_EXPORT not in {"png", "npy", "both", "none"}:
        raise ValueError('MERGE_EXPORT must be "png", "npy", "both", or "none"')
    if displacement_source == "self_corrected" and run_displacement_merge and not with_self:
        raise ValueError("self_corrected displacement merge requires WITH_SELF_CORRECTION = True")
    if displacement_source == "relative_detrended" and run_displacement_merge and not with_relative:
        raise ValueError("relative_detrended displacement merge requires WITH_RELATIVE_DETREND = True")
    if seam_trim_nm <= 0:
        raise ValueError("MERGE_SEAM_TRIM_NM must be positive")
    if strain_vmax <= strain_vmin:
        raise ValueError("STRAIN_VMAX must be greater than STRAIN_VMIN")


def main() -> int:
    args = build_parser().parse_args()
    scope = "single" if args.sample else "all" if args.all_samples else PROCESS_SCOPE
    single_sample = args.sample or SINGLE_SAMPLE
    skipped = set(SKIP_SAMPLES)
    if args.skip:
        skipped.update(args.skip)

    with_relative = WITH_RELATIVE_DETREND if args.relative_detrend is None else args.relative_detrend
    with_self = WITH_SELF_CORRECTION if args.self_correction is None else args.self_correction
    mask_phase = MASK_UNWRAPPED_PHASE or args.mask_unwrapped_phase
    valid_threshold = args.valid_mask_threshold if args.valid_mask_threshold is not None else VALID_MASK_THRESHOLD
    run_direct_merge = RUN_DIRECT_STRAIN_MERGE and not args.skip_direct_merge
    run_displacement_merge = RUN_DISPLACEMENT_MERGE if args.displacement_merge is None else args.displacement_merge
    displacement_source = args.merge_displacement_source or DISPLACEMENT_MERGE_SOURCE
    remove_amorphous = MERGE_REMOVE_AMORPHOUS or args.merge_remove_amorphous
    trim_seams = MERGE_TRIM_SEAMS or args.merge_trim_seams
    seam_trim_nm = args.merge_seam_trim_nm if args.merge_seam_trim_nm is not None else MERGE_SEAM_TRIM_NM
    strain_vmin = args.strain_vmin if args.strain_vmin is not None else STRAIN_VMIN
    strain_vmax = args.strain_vmax if args.strain_vmax is not None else STRAIN_VMAX
    clean_intermediate = CLEAN_INTERMEDIATE_DATA and not args.keep_npy

    validate_settings(
        with_relative=with_relative,
        with_self=with_self,
        run_direct_merge=run_direct_merge,
        run_displacement_merge=run_displacement_merge,
        displacement_source=displacement_source,
        seam_trim_nm=seam_trim_nm,
        strain_vmin=strain_vmin,
        strain_vmax=strain_vmax,
    )

    data_root = (WORKSPACE / args.data_root).resolve()
    samples = select_samples(data_root, scope=scope, single_sample=single_sample, skipped=skipped)
    if not samples:
        print(f"No sample folders selected under {data_root}")
        return 0

    print(f"Selected mode: {scope}; samples: {', '.join(path.name for path in samples)}", flush=True)
    failures: list[str] = []
    for sample in samples:
        name = sample.name
        print(f"\n===== Processing sample: {name} =====", flush=True)
        try:
            full_command = [
                sys.executable,
                "gpa_group.py",
                "full",
                name,
                "--data-root",
                args.data_root,
                "--reference-dir",
                args.reference_dir,
                "--output-root",
                args.output_root,
                "--export",
                FULL_EXPORT,
                "--strain-vmin",
                str(strain_vmin),
                "--strain-vmax",
                str(strain_vmax),
            ]
            if with_relative:
                full_command.append("--with-relative-detrend")
            if with_self:
                full_command.append("--with-self-correction")
            if mask_phase:
                full_command.extend(["--mask-unwrapped-phase", "--valid-mask-threshold", str(valid_threshold)])
            run_command(full_command)

            merge_common = [
                "--output-root",
                args.output_root,
                "--export",
                MERGE_EXPORT,
                "--merge-fill",
                MERGE_FILL,
                "--strain-vmin",
                str(strain_vmin),
                "--strain-vmax",
                str(strain_vmax),
            ]
            if remove_amorphous:
                merge_common.append("--merge-remove-amorphous")
            if trim_seams:
                merge_common.extend(["--merge-trim-seams", "--merge-seam-trim-nm", str(seam_trim_nm)])
            if MERGE_STRAIN_ONLY:
                merge_common.append("--merge-strain-only")

            if run_direct_merge:
                run_command([sys.executable, "gpa_group.py", "merge", name, *merge_common])
            if run_displacement_merge:
                run_command(
                    [
                        sys.executable,
                        "gpa_group.py",
                        "merge_displacement",
                        name,
                        "--merge-displacement-source",
                        displacement_source,
                        *merge_common,
                    ]
                )
            if clean_intermediate:
                clean_command = [sys.executable, "gpa_group.py", "clean_intermediate", name, "--output-root", args.output_root]
                if INCLUDE_REFERENCE_NPY_IN_CLEANUP or args.include_reference_npy:
                    clean_command.append("--include-reference-npy")
                run_command(clean_command)
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"FAILED sample {name}: {exc}", flush=True)

    print("\n===== Batch finished =====", flush=True)
    if failures:
        print("Failures:", flush=True)
        for failure in failures:
            print(f"  {failure}", flush=True)
        return 1
    print("All selected samples completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
