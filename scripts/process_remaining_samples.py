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


def delete_sample_npy(output_root: Path, sample_name: str) -> int:
    results_root = output_root.resolve()
    sample_root = (output_root / sample_name).resolve()
    if not sample_root.exists():
        raise FileNotFoundError(f"sample result folder not found: {sample_root}")
    if results_root not in sample_root.parents and sample_root != results_root:
        raise RuntimeError(f"refuse to delete NPY outside results root: {sample_root}")
    count = 0
    for path in sample_root.rglob("*.npy"):
        if path.is_file():
            path.unlink()
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Process all remaining sample groups and delete per-sample NPY outputs after merge.")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--reference-dir", default="data/reference")
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--skip", action="append", default=["5-20251219-etch-1100nm"])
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
            run_command(
                [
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
            )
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
            deleted = delete_sample_npy(output_root, name)
            print(f"Deleted {deleted} NPY file(s) under {output_root / name}", flush=True)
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
