"""Edit config.yaml and run this file directly to generate Si lattice images."""

import sys
sys.dont_write_bytecode = True  # 防止晶格模块生成项目内 __pycache__。

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.output import save_h5, save_png
from src.si_image import generate_si_image


CONFIG = ROOT / "config.yaml"


def run() -> Path:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a parameter mapping")
    cases = config.pop("cases", None)
    save_truth = bool(config.pop("save_truth", False))
    if cases is None:
        cases = [{"name": "lattice"}]
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    names = [case.get("name") for case in cases if isinstance(case, dict)]
    if len(names) != len(cases) or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
        for name in names
    ) or len(set(names)) != len(cases):
        raise ValueError("case names must be unique and contain only letters, digits, _ or -")

    folder = ROOT.parent / "Results" / "Lattice" / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(CONFIG, folder / "config_used.yaml")
    manifest = {"images": [], "save_truth": save_truth}
    for case in cases:
        name = case["name"]
        settings = {**config, **{key: value for key, value in case.items() if key != "name"}}
        result = generate_si_image(settings, include_truth=save_truth)
        png = folder / f"{name}.png"
        save_png(result["image"], png)
        record = {
            "file": png.name,
            "shape_yx": list(result["image"].shape),
            "pixel_size_x_nm": result["pixel_size_x_nm"],
            "pixel_size_y_nm": result["pixel_size_y_nm"],
            "atom_count": int(len(result["atom_xy_nm"])) if save_truth else result["atom_count"],
        }
        if save_truth:
            h5 = folder / f"{name}.h5"
            save_h5(result, h5)
            record["truth_file"] = h5.name
        manifest["images"].append(record)
        print(png, flush=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


def main() -> Path:
    """Generate the lattice cases selected by CONFIG at the top of this file."""
    return run()


if __name__ == "__main__":
    print("Finished:", main())
