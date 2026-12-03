"""One-off raw GPA of the requested BentSi merged PNG (no corrections/merge)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.flat_export import export_flat_context
from core.export import save_stage_state
from core.models import GPAConfig, StageName
from core.pipeline import load_context, run_displacement_strain, run_raw_phase


def main() -> Path:
    source = ROOT / "Data" / "raw" / "BentSi" / "merged_tem.png"
    output = ROOT / "Results" / "BentSi" / "merged_tem"
    cfg = GPAConfig.from_yaml(ROOT / "configs" / "defaults" / "standard_gpa.yaml")
    cfg.input.dx_nm = 20.0 / 2048.0
    cfg.input.dy_nm = 20.0 / 2048.0
    cfg.interface.enabled = False
    cfg.phase.apply_valid_mask_to_unwrapped = False
    cfg.output.root = str(output.parent)
    cfg.output.layout = "flat"
    cfg.output.save_png_preview = True
    cfg.output.save_npy = True
    cfg.output.save_hdf5 = False
    cfg.output.png_max_pixels = 4_000_000
    print(f"Loading {source}", flush=True)
    ctx = load_context(source, cfg)
    print("Computing FFT, peaks, masks and raw phase", flush=True)
    run_raw_phase(ctx, detect_interface=False)
    print("Computing raw displacement and strain", flush=True)
    run_displacement_strain(ctx, source="raw")
    print("Saving numerical HDF5 and PNG previews", flush=True)
    export_flat_context(ctx, output, save_png=True, save_npy=True,
                        png_max_pixels=cfg.output.png_max_pixels)
    ctx.states[StageName.EXPORT].mark_done()
    save_stage_state(output, ctx.states)
    print(f"Completed: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
