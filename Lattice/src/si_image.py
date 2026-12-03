"""Projected diamond-Si column images with prescribed, reproducible deformation."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter

_DIAMOND_BASIS = np.array(
    [
        (0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
        (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25),
    ], dtype=float,
)


def _unit(vector, name):
    value = np.asarray(vector, dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain three finite numbers")
    length = np.linalg.norm(value)
    if length == 0:
        raise ValueError(f"{name} must be nonzero")
    return value / length


def projection_axes(zone_axis, image_x_axis=None, image_y_axis=None):
    """Return image x, image y, beam z in cubic crystal coordinates."""
    ez = _unit(zone_axis, "zone_axis")
    if image_x_axis is None:
        candidates = np.eye(3)
        helper = candidates[np.argmin(np.abs(candidates @ ez))]
        ex = np.cross(helper, ez)
    else:
        ex = _unit(image_x_axis, "image_x_axis")
        ex = ex - np.dot(ex, ez) * ez
    ex = _unit(ex, "image_x_axis projected perpendicular to zone_axis")
    if image_y_axis is None:
        ey = np.cross(ez, ex)
    else:
        ey = _unit(image_y_axis, "image_y_axis")
        if abs(np.dot(ey, ex)) > 1e-8 or abs(np.dot(ey, ez)) > 1e-8:
            raise ValueError("image_y_axis must be perpendicular to x and z")
    return np.stack((ex, ey, ez))


def _columns(a_nm, axes, width_nm, height_nm, thickness_nm):
    expected = projection_axes((1, 1, 0), (1, -1, 0), (0, 0, 1))
    if np.allclose(axes, expected, atol=1e-12):
        return _columns_110(a_nm, width_nm, height_nm, thickness_nm)
    # The image is centred on the cubic lattice origin. Extend the source cell
    # bounds by one cell to include every basis atom near a prism boundary.
    corners = np.array(list(product(
        (-width_nm / 2, width_nm / 2),
        (-height_nm / 2, height_nm / 2),
        (-thickness_nm / 2, thickness_nm / 2),
    )))
    cubic_corners = corners @ axes / a_nm
    lo = np.floor(cubic_corners.min(axis=0)).astype(int) - 1
    hi = np.ceil(cubic_corners.max(axis=0)).astype(int) + 1
    counts = hi - lo + 1
    if np.prod(counts, dtype=np.int64) * len(_DIAMOND_BASIS) > 3_000_000:
        raise ValueError("requested crystal exceeds 3 million candidate atoms; reduce FOV or thickness")
    cells = np.stack(np.meshgrid(
        np.arange(lo[0], hi[0] + 1),
        np.arange(lo[1], hi[1] + 1),
        np.arange(lo[2], hi[2] + 1), indexing="ij",
    ), axis=-1).reshape(-1, 3)
    xyz = ((cells[:, None, :] + _DIAMOND_BASIS[None, :, :]) * a_nm).reshape(-1, 3)
    projected = xyz @ axes.T
    keep = (
        (np.abs(projected[:, 0]) < width_nm / 2)
        & (np.abs(projected[:, 1]) < height_nm / 2)
        & (np.abs(projected[:, 2]) < thickness_nm / 2)
    )
    return projected[keep, :2]


def _columns_110(a_nm, width_nm, height_nm, thickness_nm):
    """Enumerate a [110] slab without building a mostly empty cubic bounding box."""
    step = a_nm / np.sqrt(2)
    p_values = np.arange(-int(np.ceil(width_nm / (2 * step))) - 2,
                         int(np.ceil(width_nm / (2 * step))) + 3)
    k_values = np.arange(-int(np.ceil(height_nm / (2 * a_nm))) - 2,
                         int(np.ceil(height_nm / (2 * a_nm))) + 3)
    q_values = np.arange(-int(np.ceil(thickness_nm / (2 * step))) - 2,
                         int(np.ceil(thickness_nm / (2 * step))) + 3)
    groups = []
    for bx, by, bz in _DIAMOND_BASIS:
        ys = a_nm * (k_values + bz)
        ys = ys[np.abs(ys) < height_nm / 2]
        for q in q_values:
            z = step * (q + bx + by)
            if abs(z) >= thickness_nm / 2:
                continue
            ps = p_values[(p_values - q) % 2 == 0]
            xs = step * (ps + bx - by)
            xs = xs[np.abs(xs) < width_nm / 2]
            xx, yy = np.meshgrid(xs, ys)
            groups.append(np.column_stack((xx.ravel(), yy.ravel())))
    return np.concatenate(groups) if groups else np.empty((0, 2))


def _displacement(x, y, operations):
    ux = np.zeros_like(x, dtype=float)
    uy = np.zeros_like(y, dtype=float)
    for op in operations:
        kind = op["type"]
        if kind == "uniform":
            exx = float(op.get("epsilon_xx", 0))
            eyy = float(op.get("epsilon_yy", 0))
            exy = float(op.get("epsilon_xy", 0))
            angle = np.deg2rad(float(op.get("rotation_deg", 0)))
            ux += exx * x + (exy - angle) * y
            uy += (exy + angle) * x + eyy * y
        elif kind == "gradient":
            component = op["component"]
            axis = op["axis"]
            slope = float(op["per_nm"])
            if (component, axis) == ("xx", "x"):
                ux += .5 * slope * x * x
            elif (component, axis) == ("yy", "y"):
                uy += .5 * slope * y * y
            elif (component, axis) == ("xy", "x"):
                uy += slope * x * x
            elif (component, axis) == ("xy", "y"):
                ux += slope * y * y
            else:
                raise ValueError("gradient supports (xx,x), (yy,y), (xy,x), (xy,y)")
        elif kind == "local_twist":
            cx, cy = op.get("center_nm", (0, 0))
            radius = float(op["radius_nm"])
            if radius <= 0:
                raise ValueError("local_twist radius_nm must be positive")
            rx, ry = x - float(cx), y - float(cy)
            theta = np.deg2rad(float(op["angle_deg"])) * np.exp(-(rx * rx + ry * ry) / (2 * radius * radius))
            ux += (np.cos(theta) - 1) * rx - np.sin(theta) * ry
            uy += np.sin(theta) * rx + (np.cos(theta) - 1) * ry
        else:
            raise ValueError(f"unsupported deformation type: {kind}")
    return ux, uy


def _strain(ux, uy, dx_nm, dy_nm):
    dux_dx = np.gradient(ux, dx_nm, axis=1)
    dux_dy = -np.gradient(ux, dy_nm, axis=0)
    duy_dx = np.gradient(uy, dx_nm, axis=1)
    duy_dy = -np.gradient(uy, dy_nm, axis=0)
    return (
        dux_dx.astype(np.float32), duy_dy.astype(np.float32),
        (0.5 * (dux_dy + duy_dx)).astype(np.float32),
        (0.5 * (duy_dx - dux_dy)).astype(np.float32),
    )


def generate_si_image(settings, include_truth=True):
    """Generate a STEM-like column image and physical ground-truth arrays.

    The output is a controlled projection, not a multislice HRTEM simulation.
    """
    a = float(settings["lattice_a_nm"])
    width = float(settings["width_nm"])
    height = float(settings["height_nm"])
    thickness = float(settings["thickness_nm"])
    if "image_pixels" in settings:
        pixels = settings["image_pixels"]
        if isinstance(pixels, int):
            nx = ny = pixels
        elif isinstance(pixels, (list, tuple)) and len(pixels) == 2:
            nx, ny = pixels
        else:
            raise ValueError("image_pixels must be an integer or [nx, ny]")
        if not isinstance(nx, int) or not isinstance(ny, int):
            raise ValueError("image pixel counts must be integers")
        dx, dy = width / nx if nx else 0, height / ny if ny else 0
    else:
        dx = dy = float(settings["pixel_size_nm"])
        if not np.isfinite(dx) or dx <= 0:
            raise ValueError("pixel_size_nm must be positive and finite")
        nx, ny = int(np.ceil(width / dx)), int(np.ceil(height / dy))
    sigma = float(settings.get("column_sigma_nm", .045))
    if not np.all(np.isfinite([a, width, height, thickness, dx, dy, sigma])) or min(a, width, height, thickness, dx, dy, sigma) <= 0:
        raise ValueError("lattice, FOV, thickness, pixel size and column sigma must be positive")
    if min(nx, ny) < 3 or nx * ny > 32_000_000:
        raise ValueError("image dimensions must be at least 3 by 3 and at most 32 million pixels")
    width, height = nx * dx, ny * dy
    axes = projection_axes(settings["zone_axis"], settings.get("image_x_axis"), settings.get("image_y_axis"))
    points = _columns(a, axes, width, height, thickness)
    operations = settings.get("deformations", [])
    ux_atoms, uy_atoms = _displacement(points[:, 0], points[:, 1], operations)
    moved = points + np.column_stack((ux_atoms, uy_atoms))

    # Bilinear subpixel deposition preserves the projected column centre.
    px = (moved[:, 0] + width / 2) / dx - .5
    py = (height / 2 - moved[:, 1]) / dy - .5
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - ix, py - iy
    impulse = np.zeros((ny, nx), dtype=np.float32)
    for ox, oy, weight in (
        (0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy), (1, 1, fx * fy),
    ):
        xx, yy = ix + ox, iy + oy
        inside = (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny)
        np.add.at(impulse, (yy[inside], xx[inside]), weight[inside])
    clean = gaussian_filter(impulse, (sigma / dy, sigma / dx), mode="constant")
    if clean.max() > 0:
        clean /= clean.max()
    noise = settings.get("noise", {})
    rng = np.random.default_rng(noise.get("seed", 0))
    image = clean.copy()
    counts = float(noise.get("peak_counts", 0))
    if counts < 0:
        raise ValueError("noise.peak_counts must be nonnegative")
    if counts > 0:
        image = rng.poisson(np.maximum(image, 0) * counts) / counts
    readout = float(noise.get("gaussian_sigma", 0))
    if readout < 0:
        raise ValueError("noise.gaussian_sigma must be nonnegative")
    if readout > 0:
        image += rng.normal(0, readout, image.shape)

    if not include_truth:
        return {"image": image.astype(np.float32, copy=False),
                "atom_count": len(moved), "pixel_size_x_nm": dx,
                "pixel_size_y_nm": dy,
                "projection_axes": axes}

    x = (np.arange(nx) + .5) * dx - width / 2
    y = height / 2 - (np.arange(ny) + .5) * dy
    xg, yg = np.meshgrid(x, y)
    ux_ref, uy_ref = _displacement(xg, yg, operations)
    # The requested deformation is defined at reference coordinates R, while
    # GPA reports a field on image coordinates r = R + u(R). Fixed-point
    # inversion gives the displacement sampled at each observed image pixel.
    rx, ry = xg.copy(), yg.copy()
    for _ in range(30):
        dux, duy = _displacement(rx, ry, operations)
        next_rx, next_ry = xg - dux, yg - duy
        delta = max(float(np.max(np.abs(next_rx - rx))), float(np.max(np.abs(next_ry - ry))))
        rx, ry = next_rx, next_ry
        if delta < 1e-10:
            break
    else:
        raise ValueError("deformation inverse did not converge; reduce strain or twist")
    ux, uy = _displacement(rx, ry, operations)
    exx, eyy, exy, rotation = _strain(ux, uy, dx, dy)
    return {
        "image": image.astype(np.float32), "clean_image": clean.astype(np.float32),
        "ux_nm": ux.astype(np.float32), "uy_nm": uy.astype(np.float32),
        "ux_reference_nm": ux_ref.astype(np.float32),
        "uy_reference_nm": uy_ref.astype(np.float32),
        "epsilon_xx": exx, "epsilon_yy": eyy, "epsilon_xy": exy,
        "rotation_xy": rotation, "atom_xy_nm": moved.astype(np.float32),
        "projection_axes": axes, "pixel_size_x_nm": dx,
        "pixel_size_y_nm": dy,
    }
