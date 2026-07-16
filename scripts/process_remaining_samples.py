from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(args: list[str]) -> None:
    print("RUN:", " ".join(args), flush=True)
    completed = subprocess.run(args)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Process all remaining sample groups and delete per-sample NPY outputs after merge.")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--reference-dir", default="data/reference")
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--skip", action="append", default=["5-20251219-etch-1100nm"])
    parser.add_argument("--with-relative-detrend", action="store_true")
    parser.add_argument("--with-self-correction", action="store_true")
    parser.add_argument("--with-displacement-merge", action="store_true", help="Also merge displacement first and then calculate strain.")
    parser.add_argument("--keep-npy", action="store_true", help="Keep numerical NPY files after merge instead of running clean_npy.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    samples = sorted([path for path in data_root.iterdir() if path.is_dir() and path.name not in set(args.skip)], key=lambda p: p.name)
    if not samples:
        print(f"No remaining samples found under {data_root}")
        return 0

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
                    "both",
                ]
            if args.with_relative_detrend:
                full_command.append("--with-relative-detrend")
            if args.with_self_correction:
                full_command.append("--with-self-correction")
            run_command(full_command)
            run_command(
                [
                    sys.executable,
                    "gpa_group.py",
                    "merge",
                    name,
                    "--output-root",
                    args.output_root,
                    "--merge-fill",
                    "nan",
                ]
            )
            if args.with_displacement_merge:
                run_command(
                    [
                        sys.executable,
                        "gpa_group.py",
                        "merge_displacement",
                        name,
                        "--output-root",
                        args.output_root,
                        "--export",
                        "png",
                        "--merge-fill",
                        "nan",
                    ]
                )
            if not args.keep_npy:
                run_command([sys.executable, "gpa_group.py", "clean_npy", name, "--output-root", args.output_root])
        except Exception as exc:
            message = f"{name}: {exc}"
            failures.append(message)
            print(f"FAILED sample {message}", flush=True)
            continue

    print("\n===== Batch finished =====", flush=True)
    if failures:
        print("Failures:", flush=True)
        for failure in failures:
            print(f"  {failure}", flush=True)
        return 1
    print("All remaining samples completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
