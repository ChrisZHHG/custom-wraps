"""Shared helpers for building wraps on top of a vehicle template."""
import os
import re

import numpy as np
from PIL import Image
from scipy import ndimage

MIN_PANEL_PIXELS = 300
MAX_BYTES = 1_000_000
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\- ]{1,30}$")


def find_panels(template_rgba):
    """Label enclosed white regions and number them top-to-bottom, left-to-right."""
    alpha = template_rgba[..., 3]
    white = (alpha > 200) & (template_rgba[..., :3].astype(int).min(axis=-1) > 200)
    labels, count = ndimage.label(white)
    sizes = ndimage.sum(white, labels, range(1, count + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s > MIN_PANEL_PIXELS]

    def order_key(panel_id):
        ys, xs = np.nonzero(labels == panel_id)
        return (round(ys.mean() / 60), xs.mean())

    keep.sort(key=order_key)
    ordered = np.zeros_like(labels)
    for new_id, old_id in enumerate(keep, start=1):
        ordered[labels == old_id] = new_id
    return ordered, len(keep)


class Template:
    """Template alpha, numbered panels and per-pixel helper fields."""

    def __init__(self, path):
        rgba = np.array(Image.open(path).convert("RGBA"))
        self.alpha = rgba[..., 3]
        self.height, self.width = self.alpha.shape
        core, self.count = find_panels(rgba)
        self.core = core
        _, (iy, ix) = ndimage.distance_transform_edt(core == 0, return_indices=True)
        filled = core[iy, ix]
        filled[self.alpha == 0] = 0
        self.panels = filled
        self.edge_distance = ndimage.distance_transform_edt(core > 0).astype(np.float32)
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        self.y = yy.astype(np.float32)
        self.x = xx.astype(np.float32)

    def mask(self, *panel_ids):
        return np.isin(self.panels, panel_ids)


def fbm(shape, seed, base_cells=4, octaves=6, persistence=0.5):
    """Fractal value noise in [0, 1] built from upsampled random grids."""
    rng = np.random.default_rng(seed)
    height, width = shape
    total = np.zeros(shape, np.float32)
    amplitude, norm, cells = 1.0, 0.0, base_cells
    for _ in range(octaves):
        grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
        layer = Image.fromarray(grid, mode="F").resize((width, height), Image.BICUBIC)
        total += amplitude * np.asarray(layer, np.float32)
        norm += amplitude
        amplitude *= persistence
        cells *= 2
    total /= norm
    return (total - total.min()) / (total.max() - total.min() + 1e-9)


def ridge_1d(n, seed, base_points=5, octaves=5, persistence=0.55):
    """Jagged 1D noise in [0, 1] from linearly interpolated octaves."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n)
    total = np.zeros(n)
    amplitude, norm, points = 1.0, 0.0, base_points
    for _ in range(octaves):
        knots = rng.random(points + 1)
        total += amplitude * np.interp(t, np.linspace(0.0, 1.0, points + 1), knots)
        norm += amplitude
        amplitude *= persistence
        points *= 2
    total /= norm
    return (total - total.min()) / (total.max() - total.min() + 1e-9)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gradient_map(values, stops):
    """Map values in [0, 1] through (position, (r, g, b)) color stops."""
    positions = np.array([p for p, _ in stops])
    colors = np.array([c for _, c in stops], np.float32)
    flat = np.clip(values, 0.0, 1.0).ravel()
    out = np.stack([np.interp(flat, positions, colors[:, k]) for k in range(3)], axis=-1)
    return out.reshape(values.shape + (3,))


def blend(base, color, weight):
    """Linear blend of a color layer into base by a per-pixel weight."""
    weight = np.clip(weight, 0.0, 1.0)[..., None]
    return base * (1.0 - weight) + np.asarray(color, np.float32) * weight


def paste_rgba(canvas, layer):
    """Alpha-composite an RGBA PIL layer onto a float RGB canvas."""
    data = np.asarray(layer, np.float32)
    alpha = data[..., 3:4] / 255.0
    return canvas * (1.0 - alpha) + data[..., :3] * alpha


def save_wrap(rgb, template, path):
    """Apply the template alpha, enforce Tesla's limits and write the PNG."""
    name = os.path.splitext(os.path.basename(path))[0]
    if not NAME_PATTERN.match(name):
        raise ValueError(f"invalid wrap name: {name!r}")
    pixels = np.clip(rgb, 0, 255).astype(np.uint8)
    pixels[template.alpha == 0] = 0
    image = Image.fromarray(np.dstack([pixels, template.alpha]), "RGBA")
    image.save(path, optimize=True)
    if os.path.getsize(path) > MAX_BYTES:
        reduced = image.quantize(colors=256, method=Image.Quantize.FASTOCTREE,
                                 dither=Image.Dither.FLOYDSTEINBERG).convert("RGBA")
        reduced.save(path, optimize=True)
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise ValueError(f"{path} is {size} bytes, over the 1 MB limit")
    print(f"{path}: {image.size[0]}x{image.size[1]}, {size} bytes")
    return image
