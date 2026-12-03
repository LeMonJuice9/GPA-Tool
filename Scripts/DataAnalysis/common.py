"""Shared profile/CSV output helpers for HDF5 statistics.

output_root is a directory; sample_name appends one sample folder.
Coordinates are nm and strain is dimensionless.
"""
from __future__ import annotations
import csv
import os
import tempfile
from pathlib import Path
from typing import Literal
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gpatool-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
Direction = Literal["x", "y"]

def _output_folder(root: str | Path, sample_name: str) -> Path:
    # The formal entry already selects Results/<project>/DataAnalysis.
    # Direct calls with a shared output root still get one folder per sample.
    folder = Path(root) if Path(root).name == "DataAnalysis" else Path(root) / sample_name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _save_profile(path: Path, coordinate: np.ndarray, strain: np.ndarray) -> None:
    data = np.column_stack((coordinate, strain))
    np.savetxt(path, data, fmt="%.10g", delimiter="\t", header="coordinate_nm\tstrain")


def _plot_profile(path: Path, coordinate: np.ndarray, strain: np.ndarray, axis_name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.plot(coordinate, strain, linewidth=1.3)
    ax.set(xlabel=f"{axis_name} (nm)", ylabel="Strain", title=title)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, float | str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
