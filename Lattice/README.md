# Si lattice image generator

Edit the sole `config.yaml` and run the sole `run.py` directly in Python or an
IDE. Paths are relative to `run.py`, so the working directory does not matter.
Use the project's shared Python environment and dependencies in `pyproject.toml`.

Set `width_nm`, `height_nm`, and `image_pixels` for the field of view and image
size. `image_pixels: 4096` means 4096 by 4096; `[4096, 2048]` means 4096
columns by 2048 rows. The script computes the x and y pixel scales. Set
`lattice_a_nm`, `zone_axis`, `image_x_axis`, `image_y_axis`,
`thickness_nm`, and `column_sigma_nm` for the crystal and rendering.
Coordinates are in nm; physical +x points right and +y up. Array rows increase
downward. An explicit `image_y_axis` may give a left-handed axis set, as in the
current x=[1,-1,0], y=[001], z=[110] configuration.

Each item under `cases` creates one named PNG. Its `deformations` list can
contain:

- `uniform`: `epsilon_xx`, `epsilon_yy`, `epsilon_xy`, `rotation_deg`;
- `gradient`: `(component, axis)` of `(xx,x)`, `(yy,y)`, `(xy,x)`, or `(xy,y)`,
  plus a strain slope `per_nm`;
- `local_twist`: `center_nm`, `radius_nm`, and peak `angle_deg`.

Operations add their displacement fields. `noise.gaussian_sigma` is a fraction
of the normalized clean peak; `noise.peak_counts` enables Poisson noise, and
`noise.seed` makes either reproducible. A case can omit `deformations` for an
undeformed crystal. To make only one image, omit `cases` and place
`deformations` and `noise` at the top level; the image is named `lattice.png`.

Each run creates `Results/Lattice/<local_timestamp>/` at the project root with 16-bit grayscale PNGs,
`config_used.yaml`, and `manifest.json` containing pixel scales. All PNGs use
the same 0-to-1 intensity scale. Set `save_truth: true` to also save an HDF5 for
each case with float images, atom coordinates, displacement, strain, and
rotation maps. This uses substantial memory for large images. The HDF5 `ux_nm`
and `uy_nm` are sampled on the deformed image grid for GPA comparison;
`ux_reference_nm` and `uy_reference_nm` are on the original grid.

The renderer projects ideal diamond-Si atoms and blurs them into STEM-like
columns. It does not simulate electron scattering or a TEM contrast transfer
function. In the current example, the x-gradient is
`epsilon_xx(x) = -0.0012 * x_nm`, from +3% at x=-25 nm to -3% at x=+25 nm;
the twist angle has a Gaussian profile with 15° at the centre and 1 nm
characteristic radius.
