"""Wasteland V8: a weathered desert war-car livery for the Model Y 2025+ Standard.

Matte black paint, hot-rod flames from the nose, rust, desert dust,
scratches, chipped paint and riveted patch plates.

Usage: python3 tools/design_wasteland.py [output.png]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

import modely_2025_base as my
from wrap_lib import Template, blend, fbm, gradient_map, paste_rgba, save_wrap, smoothstep

OUTPUT = os.path.join(os.path.dirname(__file__), "..", "my-wraps", "Wraps", "Wasteland_V8.png")

FLAME_STOPS = [
    (0.00, (120, 18, 10)),
    (0.18, (196, 38, 14)),
    (0.42, (240, 104, 22)),
    (0.70, (255, 196, 48)),
    (1.00, (255, 238, 165)),
]
OUTLINE = (150, 24, 12)
RUST_STOPS = [
    (0.00, (62, 30, 16)),
    (0.45, (128, 58, 24)),
    (0.75, (170, 86, 36)),
    (1.00, (196, 120, 60)),
]
SAND_STOPS = [
    (0.00, (150, 118, 80)),
    (0.50, (190, 154, 108)),
    (1.00, (214, 184, 140)),
]


def lowness_field(t, v):
    """How close each pixel sits to the ground, used to place dust and rust."""
    low = np.zeros(t.alpha.shape, np.float32)
    side = t.mask(*my.LEFT_SIDE, *my.RIGHT_SIDE)
    low[side] = v[side]
    bumper = t.mask(my.FRONT_BUMPER)
    low[bumper] = 0.55 + 0.45 * np.clip((95.0 - t.y[bumper]) / 89.0, 0, 1)
    hood = t.mask(my.HOOD)
    low[hood] = 0.12 * np.clip(1.0 - (t.y[hood] - my.HOOD_FRONT_Y) / my.HOOD_LENGTH, 0, 1)
    gate = t.mask(my.LIFTGATE)
    low[gate] = 0.30 + 0.30 * np.clip((t.y[gate] - 769.0) / 165.0, 0, 1)
    rear = t.mask(my.REAR_BUMPER)
    low[rear] = 0.60 + 0.40 * np.clip((t.y[rear] - 940.0) / 77.0, 0, 1)
    return low


def flame_field(s, c, tongues, base_length):
    """Hot-rod flame shape: 1 on a tongue's centerline, 0 at its edge, <0 outside."""
    field = np.clip(1.0 - s / base_length, -1.0, 1.0)
    field = np.where(s >= 0, field, -1.0)
    for start, length, width, bend, phase in tongues:
        k = s / length
        kc = np.clip(k, 0.0, 1.0)
        center = start + bend * kc ** 1.4 + 0.35 * width * np.sin(phase + kc * 5.5) * kc
        half = width * (1.0 - kc) ** 0.6 * (1.0 + 0.3 * np.sin(kc * np.pi))
        value = 1.0 - np.abs(c - center) / np.maximum(half, 1e-4)
        value = np.where((k >= 0) & (k <= 1), value, -1.0)
        field = np.maximum(field, value)
    return field


def paint_flames(rgb, mask, s, c, tongues, base_length, chips):
    """Color the flame field by depth and distance from the nose, then chip it."""
    field = flame_field(s, c, tongues, base_length)
    heat = 0.62 * np.clip(field, 0, 1) + 0.25 * np.clip(1.0 - s, 0, 1)
    colors = gradient_map(heat, FLAME_STOPS)
    edge_soft = smoothstep(0.0, 0.08, field)
    outline = smoothstep(-0.10, -0.03, field) * (1.0 - edge_soft)
    colors = colors * edge_soft[..., None] + np.array(OUTLINE, np.float32) * (1.0 - edge_soft[..., None])
    weight = np.where(mask, np.maximum(edge_soft, 0.85 * outline), 0.0) * (1.0 - chips)
    return rgb * (1 - weight[..., None]) + colors * weight[..., None], weight


def side_tongues():
    return [
        (0.26, 0.88, 0.15, -0.10, 0.0),
        (0.47, 1.00, 0.19, -0.06, 1.3),
        (0.68, 0.76, 0.15, -0.12, 2.1),
        (0.86, 0.50, 0.11, -0.08, 4.2),
        (0.37, 0.56, 0.10, 0.10, 3.0),
        (0.58, 0.44, 0.10, 0.12, 5.1),
    ]


def hood_tongues():
    return [
        (-0.78, 0.66, 0.24, 0.10, 0.4),
        (-0.48, 0.90, 0.28, -0.12, 1.1),
        (-0.16, 0.78, 0.26, 0.10, 2.3),
        (0.16, 0.92, 0.28, -0.10, 3.7),
        (0.48, 0.80, 0.26, 0.12, 4.4),
        (0.78, 0.64, 0.24, -0.10, 5.6),
    ]


def scatter_points(mask, spacing, rng):
    """Pick points from a boolean mask so no two are closer than spacing."""
    ys, xs = np.nonzero(mask)
    order = rng.permutation(len(xs))
    taken = []
    cell = spacing / np.sqrt(2.0)
    grid = {}
    for i in order:
        x, y = xs[i], ys[i]
        gx, gy = int(x / cell), int(y / cell)
        clash = False
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                other = grid.get((gx + dx, gy + dy))
                if other and (other[0] - x) ** 2 + (other[1] - y) ** 2 < spacing ** 2:
                    clash = True
                    break
            if clash:
                break
        if not clash:
            grid[(gx, gy)] = (x, y)
            taken.append((x, y))
    return taken


def draw_rivet(draw, x, y, r=3.2):
    draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=(15, 12, 10, 200))
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(108, 104, 98, 255))
    draw.ellipse([x - r * 0.75, y - r * 0.75, x + r * 0.1, y + r * 0.1], fill=(178, 172, 160, 255))


def matte_black(t):
    """Sun-faded matte black paint with low-frequency tone variation."""
    shape = t.alpha.shape
    tone = fbm(shape, 11, base_cells=6)
    grain = fbm(shape, 12, base_cells=64, octaves=3)
    base = 22.0 + 16.0 * tone + 8.0 * grain
    rgb = np.dstack([base * 1.0, base * 0.96, base * 0.90]).astype(np.float32)
    rgb[t.mask(my.HOOD, my.ROOF_RAIL_L, my.ROOF_RAIL_R)] += 7.0
    return rgb


def weather(rgb, t, low, sides, rng, protect=None, plate_alpha=None, marks_count=300):
    """Rust, rust drips, desert dust, scratches and bullet holes.

    protect (0..1) lowers rust and dust over artwork that must stay readable.
    """
    shape = t.alpha.shape
    protect = np.zeros(shape, np.float32) if protect is None else protect
    plate_alpha = np.zeros(shape, np.float32) if plate_alpha is None else plate_alpha

    rust_noise = fbm(shape, 41, base_cells=10, octaves=6)
    edge_near = np.exp(-t.edge_distance / 22.0)
    mirrors = t.mask(my.MIRROR_L, my.MIRROR_R).astype(np.float32)
    rust_score = rust_noise + 0.15 * edge_near + 0.20 * low + 0.15 * mirrors
    rust_mask = smoothstep(0.90, 0.95, rust_score) * (1.0 - 0.7 * protect)
    rust_mask = np.maximum(rust_mask, smoothstep(0.70, 0.78, rust_score) * plate_alpha)
    rust_color = gradient_map(fbm(shape, 42, base_cells=40, octaves=4), RUST_STOPS)
    pits = (fbm(shape, 43, base_cells=128, octaves=2) > 0.78) & (rust_mask > 0.5)
    rust_color[pits] *= 0.55
    rgb = rgb * (1 - rust_mask[..., None]) + rust_color * rust_mask[..., None]

    streaks = fbm((shape[0], 64), 44, base_cells=8, octaves=4)
    streaks = np.asarray(Image.fromarray(streaks.astype(np.float32), "F").resize((shape[1], shape[0])))
    drip = smoothstep(0.62, 0.80, streaks) * smoothstep(0.35, 0.85, low) * 0.35 * (1.0 - protect)
    rgb = blend(rgb, (120, 60, 26), drip * sides)

    dust_noise = fbm(shape, 51, base_cells=12, octaves=5)
    dust = smoothstep(0.60, 1.0, low + 0.25 * (dust_noise - 0.5)) * (0.55 + 0.45 * dust_noise)
    dust = np.clip(dust, 0.0, 0.75) * (1.0 - 0.6 * protect)
    sand = gradient_map(fbm(shape, 53, base_cells=30, octaves=4), SAND_STOPS)
    rgb = rgb * (1 - dust[..., None]) + sand * dust[..., None]

    marks = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    md = ImageDraw.Draw(marks)
    for _ in range(marks_count):
        x0, y0 = rng.uniform(130, 900), rng.uniform(0, 1024)
        angle = rng.normal(np.pi / 2, 0.5) if rng.random() < 0.7 else rng.uniform(0, np.pi)
        length = rng.uniform(8, 60)
        x1, y1 = x0 + np.cos(angle) * length, y0 + np.sin(angle) * length
        shade = int(rng.uniform(120, 210))
        md.line([x0, y0, x1, y1], fill=(shade, shade - 6, shade - 14, int(rng.uniform(50, 140))), width=1)
    for _ in range(marks_count // 12):
        cx, cy = rng.uniform(150, 880), rng.uniform(100, 1000)
        r = rng.uniform(2.0, 3.6)
        md.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], fill=(150, 140, 125, 120))
        md.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(8, 6, 5, 255))
    return paste_rgba(rgb, marks)


def build(output):
    t = Template(my.TEMPLATE_PATH)
    shape = t.alpha.shape
    rng = np.random.default_rng(1979)
    left, right, u, v = my.side_fields(t)
    low = lowness_field(t, v)
    rgb = matte_black(t)

    chips = smoothstep(0.80, 0.86, fbm(shape, 21, base_cells=24, octaves=4)).astype(np.float32)

    sides = left | right
    side_s = (u - 0.005) / 0.52
    rgb, side_flames = paint_flames(rgb, sides & (u < 0.55), side_s, v, side_tongues(), 0.12, chips)

    a, b = my.hood_fields(t)
    rgb, hood_flames = paint_flames(rgb, t.mask(my.HOOD), a / 0.92, b, hood_tongues(), 0.22, chips)

    bumper = t.mask(my.FRONT_BUMPER)
    nose_s = (95.0 - t.y) / 89.0
    nose = smoothstep(0.55, 0.20, nose_s) * (1.0 - chips)
    nose_colors = gradient_map(0.55 + 0.45 * np.clip(1.0 - nose_s / 0.55, 0, 1), FLAME_STOPS)
    w = np.where(bumper, nose, 0.0)[..., None]
    rgb = rgb * (1 - w) + nose_colors * w
    flame_cover = np.maximum(np.maximum(side_flames, hood_flames), w[..., 0])

    plates = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    pd = ImageDraw.Draw(plates)
    plate_boxes = [(176, 590, 262, 676), (762, 596, 848, 682)]
    plate_tone = fbm(shape, 31, base_cells=16)
    for x0, y0, x1, y1 in plate_boxes:
        pd.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(12, 10, 8, 230))
        pd.rectangle([x0, y0, x1, y1], fill=(84, 82, 78, 255))
    plate_alpha = np.asarray(plates, np.float32)[..., 3] / 255.0
    plate_rgb = np.asarray(plates, np.float32)[..., :3] * (0.75 + 0.5 * plate_tone[..., None])
    rgb = rgb * (1 - plate_alpha[..., None]) + plate_rgb * plate_alpha[..., None]

    rgb = weather(rgb, t, low, sides, rng, protect=flame_cover, plate_alpha=plate_alpha)

    rivets = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rivets)
    border_panels = t.mask(my.FRONT_BUMPER, my.HOOD, my.LIFTGATE, my.REAR_BUMPER)
    ring = border_panels & (t.edge_distance > 7.5) & (t.edge_distance < 9.0)
    for x, y in scatter_points(ring, 34, rng):
        draw_rivet(rd, x, y)
    for x0, y0, x1, y1 in plate_boxes:
        for x, y in [(x0 + 6, y0 + 6), (x1 - 6, y0 + 6), (x0 + 6, y1 - 6), (x1 - 6, y1 - 6),
                     ((x0 + x1) / 2, y0 + 6), ((x0 + x1) / 2, y1 - 6)]:
            draw_rivet(rd, x, y, r=2.6)
    rgb = paste_rgba(rgb, rivets)

    save_wrap(rgb, t, output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUTPUT)
