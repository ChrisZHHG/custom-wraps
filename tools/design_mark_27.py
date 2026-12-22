"""Mark XXVII: a red-and-gold armored-hero livery for the Model Y 2025+ Standard.

The front is a faceplate: the bumper and the nose of the hood are gold, the
headlights become the eye slits and a dark mouth line crosses the bumper.
A glowing chest reactor sits on the hood, gold armor plates run along the
lower sides, and embossed seams, gold mirrors and gold roof rails finish it.

Usage: python3 tools/design_mark_27.py [output.png]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import modely_2025_base as my
from design_witness_me import S, SIDE_H, SIDE_W, apply_side_canvases
from wrap_lib import Template, blend, fbm, gradient_map, save_wrap, smoothstep

OUTPUT = os.path.join(os.path.dirname(__file__), "..", "my-wraps", "Wraps", "Mark_XXVII.png")
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

RED_STOPS = [(0.0, (92, 10, 14)), (0.45, (150, 18, 22)), (0.8, (184, 30, 30)), (1.0, (204, 48, 42))]
GOLD_STOPS = [(0.0, (150, 104, 30)), (0.45, (212, 160, 58)), (0.8, (240, 200, 104)), (1.0, (252, 226, 150))]
SEAM = (48, 6, 8)
GLOW = (120, 232, 255)
GOLD_TEXT = (238, 196, 96)

GOLD_EDGE = [(0, 120), (70, 112), (96, 126), (236, 126), (252, 110), (452, 110), (470, 126),
             (652, 126), (668, 112), (875, 112)]
SIDE_SEAMS = [
    [(18, 22), (150, 52), (236, 52)],
    [(300, 34), (322, 110)],
    [(420, 34), (404, 110)],
    [(540, 34), (560, 126)],
    [(700, 30), (690, 112)],
    [(252, 72), (452, 72)],
    [(470, 80), (652, 80)],
]


def metal(t, stops, seed, shade):
    """Brushed metal: a color ramp driven by lighting plus fine streaks."""
    shape = t.alpha.shape
    streak = fbm((shape[0], 48), seed, base_cells=12, octaves=4)
    streak = np.asarray(Image.fromarray(streak.astype(np.float32), "F").resize((shape[1], shape[0])))
    value = np.clip(shade + 0.12 * (streak - 0.5) + 0.06 * (fbm(shape, seed + 1, base_cells=8) - 0.5), 0, 1)
    return gradient_map(value, stops)


def lighting(t, v):
    """Brighter on top surfaces and the upper sides, darker toward the rocker."""
    light = np.full(t.alpha.shape, 0.62, np.float32)
    sides = t.mask(*my.LEFT_SIDE, *my.RIGHT_SIDE)
    light[sides] = 0.82 - 0.40 * v[sides]
    light[t.mask(my.HOOD)] = 0.78
    light[t.mask(my.ROOF_RAIL_L, my.ROOF_RAIL_R, my.MIRROR_L, my.MIRROR_R)] = 0.80
    light[t.mask(my.FRONT_BUMPER, my.REAR_BUMPER)] = 0.58
    return light


def embossed_line(draw, points, scale, width=1.6):
    pts = [(x * scale, y * scale) for x, y in points]
    shifted = [(x + scale * 0.9, y + scale * 0.9) for x, y in pts]
    draw.line(shifted, fill=(255, 220, 200, 70), width=int(width * scale * 0.7), joint="curve")
    draw.line(pts, fill=SEAM + (230,), width=int(width * scale), joint="curve")


def stencil_text(text, height_px, color, scale=S):
    font = ImageFont.truetype(FONT, int(height_px * scale * 1.35))
    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font)
    image = Image.new("RGBA", (x1 - x0 + 4 * scale, y1 - y0 + 4 * scale), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((2 * scale - x0, 2 * scale - y0), text, font=font, fill=color + (255,))
    return image


def side_canvases():
    """Gold lower armor, embossed seams and the suit mark, in car-side view."""
    w, h = SIDE_W * S, SIDE_H * S
    gold_shade = np.linspace(1.0, 0.25, h)[:, None] * np.ones((1, w))
    gold_rgb = gradient_map(gold_shade, GOLD_STOPS)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(x * S, y * S) for x, y in GOLD_EDGE] + [(w, h), (0, h)], fill=255)
    art = Image.fromarray(np.dstack([gold_rgb, np.asarray(mask, np.float32)]).astype(np.uint8), "RGBA")
    draw = ImageDraw.Draw(art)
    edge = [(x * S, y * S) for x, y in GOLD_EDGE]
    draw.line([(x, y - 1.2 * S) for x, y in edge], fill=(255, 236, 170, 255), width=int(1.2 * S))
    draw.line(edge, fill=SEAM + (255,), width=int(1.6 * S))
    for seam in SIDE_SEAMS:
        embossed_line(draw, seam, S)
    for x in (120, 360, 560, 760):
        embossed_line(draw, [(x, 140), (x + 14, 176)], S, width=1.3)

    left, right = art.copy(), art.transpose(Image.FLIP_LEFT_RIGHT)
    mark = stencil_text("MARK XXVII", 13, GOLD_TEXT)
    left.alpha_composite(mark, (int(476 * S), int(46 * S)))
    right.alpha_composite(mark, (int((SIDE_W - 476) * S - mark.width), int(46 * S)))
    return left, right


def faceplate(rgb, t, gold):
    """Gold nose of the hood with a widow's-peak edge, and a gold bumper with a mouth line."""
    hood = t.mask(my.HOOD)
    a, b = my.hood_fields(t)
    edge = 0.36 + 0.18 * np.clip(1.0 - np.abs(b), 0, 1) ** 2
    face = hood & (a < edge)
    rgb[face] = gold[face]
    rim = hood & (np.abs(a - edge) < 0.012)
    rgb[rim] = SEAM

    bumper = t.mask(my.FRONT_BUMPER)
    rel = np.abs(t.x - my.CENTER_X)
    cheek = 150.0 + 40.0 * np.clip((t.y - 20.0) / 70.0, 0, 1)
    face_b = bumper & (rel < cheek)
    rgb[face_b] = gold[face_b]
    cheek_line = bumper & (np.abs(rel - cheek) < 1.6)
    rgb[cheek_line] = SEAM
    mouth_y = 52.0 - 10.0 * smoothstep(60.0, 110.0, rel)
    mouth = bumper & (rel < 110.0) & (np.abs(t.y - mouth_y) < 2.2)
    rgb[mouth] = (20, 14, 10)
    ridge = (hood | bumper) & (rel < 1.2) & ~face_b
    rgb[ridge & hood & ~face] = SEAM
    return rgb


def reactor(rgb, t):
    """Glowing chest reactor on the rear half of the hood."""
    cx = my.CENTER_X
    cy = my.HOOD_FRONT_Y + 0.74 * my.HOOD_LENGTH
    d = np.hypot(t.x - cx, t.y - cy)
    angle = np.arctan2(t.y - cy, t.x - cx)
    hood = t.mask(my.HOOD)

    d = d / 1.25
    halo = np.exp(-((d - 30.0) / 22.0) ** 2) * 0.55 * hood
    rgb = blend(rgb, GLOW, halo)
    ring = hood & (d > 27) & (d < 33)
    rgb[ring] = (70, 74, 80)
    segments = hood & (d > 17) & (d < 26) & (np.cos(angle * 10) > -0.55)
    rgb[segments] = (196, 246, 255)
    rgb[hood & (d > 17) & (d < 26) & ~segments] = (40, 70, 84)
    core = np.clip(1.0 - d / 16.0, 0, 1) * hood
    rgb = blend(rgb, (255, 255, 255), smoothstep(0.0, 0.35, core))
    rgb = blend(rgb, GLOW, 0.6 * np.exp(-(d / 10.0) ** 2) * hood)
    return rgb


def rear_details(rgb, t, gold):
    gate = t.mask(my.LIFTGATE)
    band = gate & (t.y > 884)
    rgb[band] = gold[band]
    rgb[gate & (np.abs(t.y - 884) < 1.4)] = SEAM
    bumper = t.mask(my.REAR_BUMPER)
    lip = bumper & (t.y > 1000)
    rgb[lip] = gold[lip]

    layer = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    text = stencil_text("MARK XXVII", 18, (110, 14, 16), scale=1)
    layer.alpha_composite(text, (int(my.CENTER_X - text.width / 2), int(910 - text.height / 2)))
    data = np.asarray(layer, np.float32)
    alpha = data[..., 3:4] / 255.0
    return rgb * (1 - alpha) + data[..., :3] * alpha


def build(output):
    t = Template(my.TEMPLATE_PATH)
    shape = t.alpha.shape
    _, _, u, v = my.side_fields(t)
    light = lighting(t, v)
    red = metal(t, RED_STOPS, 301, light)
    gold = metal(t, GOLD_STOPS, 311, light + 0.05)
    rgb = red.copy()

    accents = t.mask(my.MIRROR_L, my.MIRROR_R, my.ROOF_RAIL_L, my.ROOF_RAIL_R)
    rgb[accents] = gold[accents]
    rgb = faceplate(rgb, t, gold)

    hood = t.mask(my.HOOD)
    a, b = my.hood_fields(t)
    for side in (-1, 1):
        line = hood & (np.abs(b - side * 0.55) < 0.012) & (a > 0.45)
        rgb[line] = SEAM

    cover = np.zeros(shape, np.float32)
    left_canvas, right_canvas = side_canvases()
    rgb, _ = apply_side_canvases(rgb, t, cover, left_canvas, right_canvas)
    rgb = reactor(rgb, t)
    rgb = rear_details(rgb, t, gold)
    save_wrap(rgb, t, output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUTPUT)
