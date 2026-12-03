"""Save lattice images and optional numerical ground truth."""

from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def save_h5(result: dict, path: Path) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["units_length"] = "nm"
        h5.attrs["units_strain"] = "dimensionless"
        h5.attrs["coordinate_convention"] = "+x right, +y up; array rows down"
        h5.attrs["pixel_size_x_nm"] = result["pixel_size_x_nm"]
        h5.attrs["pixel_size_y_nm"] = result["pixel_size_y_nm"]
        for name, value in result.items():
            if isinstance(value, np.ndarray):
                h5.create_dataset(name, data=value, compression="gzip")


def save_png(image: np.ndarray, path: Path) -> None:
    """Save normalized intensity as a 16-bit grayscale PNG without rescaling."""
    pixels = np.rint(np.clip(image, 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(pixels).save(path)
