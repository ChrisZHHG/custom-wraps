"""Zombie Sled: a bobsled livery in the colors of the Beautiful BC plate.

Sunset sky and layered snowy mountains along the sides, twin bobsled
racing stripes down the centerline, a race roundel on the front doors
and green zombie handprints on the rear where the push team shoves it.

Usage: python3 tools/design_snow_sled.py [output.png]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import modely_2025_base as my
from wrap_lib import (Template, blend, fbm, gradient_map, paste_rgba, ridge_1d,
                      save_wrap, smoothstep)

OUTPUT = os.path.join(os.path.dirname(__file__), "..", "my-wraps", "Wraps", "Zombie_Sled.png")
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RACE_NUMBER = "13"

SKY_STOPS = [
    (0.00, (247, 197, 192)),
    (0.22, (240, 184, 208)),
    (0.42, (200, 180, 234)),
    (0.62, (168, 192, 240)),
    (1.00, (168, 192, 240)),
]
NAVY = (31, 42, 99)
SNOW = (244, 247, 255)
SNOW_SHADE = (214, 224, 246)
SUN = (255, 238, 214)
ZOMBIE_FILL = (125, 179, 67)
ZOMBIE_EDGE = (58, 102, 30)

MOUNTAIN_LAYERS = [
    # (valley v, peak span, ridge color, mist color, seed, snow depth)
    (0.64, 0.36, (160, 168, 222), (190, 196, 236), 101, 0.09),
    (0.76, 0.32, (118, 130, 204), (146, 156, 216), 102, 0.08),
    (0.88, 0.26, (68, 80, 160), (92, 104, 182), 103, 0.06),
]
GROUND_TOP = 0.89
SUN_UV = (0.57, 0.36)


def ridge_profile(p, seed, spacing=95.0, half_width=(45.0, 105.0)):
    """Peak height in [0, 1] along a pixel coordinate p, built from triangular peaks."""
    rng = np.random.default_rng(seed)
    length = float(p.max())
    centers = np.arange(-spacing, length + spacing, spacing)
    centers = centers + rng.uniform(-0.35, 0.35, len(centers)) * spacing
    height = np.zeros_like(p)
    for c in centers:
        h = rng.uniform(0.45, 1.0)
        w = rng.uniform(*half_width)
        height = np.maximum(height, h * np.clip(1.0 - np.abs(p - c) / w, 0.0, 1.0))
    jag_index = np.clip((p / max(length, 1.0) * 1023).astype(int), 0, 1023)
    height += 0.07 * (ridge_1d(1024, seed + 50, base_points=40, octaves=3)[jag_index] - 0.5)
    return np.clip(height, 0.0, 1.0)


def mountain_scene(u, v, shape, px_scale):
    """Sky, setting sun, three mountain ridges and a snowbank in (u, v) space."""
    rgb = gradient_map(v, SKY_STOPS)

    du = (u - SUN_UV[0]) * px_scale[0]
    dv = (v - SUN_UV[1]) * px_scale[1]
    dist = np.sqrt(du ** 2 + dv ** 2)
    rgb = blend(rgb, SUN, 0.55 * np.exp(-(dist / 60.0) ** 2))
    rgb = blend(rgb, SUN, smoothstep(23.0, 20.0, dist))

    p = u * px_scale[0]
    jag = fbm(shape, 110, base_cells=48, octaves=3)
    for valley, span, ridge_color, mist_color, seed, snow_depth in MOUNTAIN_LAYERS:
        peak = ridge_profile(p, seed)
        r = valley - span * peak
        inside = v >= r
        depth = np.clip((v - r) / (1.0 - r + 1e-6), 0.0, 1.0)
        layer = ridge_color + (np.array(mist_color) - ridge_color) * depth[..., None] ** 0.8
        cap = smoothstep(0.50, 0.95, peak)
        snow_line = r + snow_depth * cap * (0.55 + 0.9 * jag)
        snow = inside & (v < snow_line) & (cap > 0.02)
        layer = np.where(snow[..., None], np.array(SNOW, np.float32), layer)
        rgb = np.where(inside[..., None], layer, rgb)

    index = np.clip((u * 1023).astype(int), 0, 1023)
    ground_edge = GROUND_TOP + 0.04 * (ridge_1d(1024, 120, base_points=8, octaves=3)[index] - 0.5)
    ground = v >= ground_edge
    shade = smoothstep(ground_edge + 0.05, ground_edge, v)
    ground_rgb = np.array(SNOW, np.float32) + (np.array(SNOW_SHADE) - np.array(SNOW)) * shade[..., None]
    return np.where(ground[..., None], ground_rgb, rgb)


def make_hand(height, seed, mirror=False):
    """Green zombie handprint, fingers up, with slime drips running down."""
    rng = np.random.default_rng(seed)
    scale = 4
    size = height * scale
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def capsule(x0, y0, x1, y1, w, fill):
        draw.line([x0, y0, x1, y1], fill=fill, width=int(w))
        for x, y in ((x0, y0), (x1, y1)):
            draw.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=fill)

    def shape(fill, grow):
        palm_cx, palm_cy = size * 0.5, size * 0.60
        draw.ellipse([palm_cx - size * 0.20 - grow, palm_cy - size * 0.17 - grow,
                      palm_cx + size * 0.20 + grow, palm_cy + size * 0.19 + grow], fill=fill)
        fingers = [(-17, 0.27), (-6, 0.31), (6, 0.30), (17, 0.24)]
        for i, (angle, length) in enumerate(fingers):
            base_x = palm_cx + (i - 1.5) * size * 0.095
            base_y = palm_cy - size * 0.12
            rad = np.radians(angle)
            tip_x = base_x + np.sin(rad) * length * size
            tip_y = base_y - np.cos(rad) * length * size
            capsule(base_x, base_y, tip_x, tip_y, size * 0.085 + 2 * grow, fill)
        capsule(palm_cx - size * 0.17, palm_cy + size * 0.02,
                palm_cx - size * 0.36, palm_cy - size * 0.13, size * 0.09 + 2 * grow, fill)
        for k in range(3):
            x = palm_cx + (k - 1) * size * 0.11 + rng.uniform(-4, 4) * scale
            length = rng.uniform(0.10, 0.26) * size
            capsule(x, palm_cy + size * 0.12, x, palm_cy + size * 0.12 + length,
                    size * rng.uniform(0.035, 0.055) + 2 * grow, fill)

    state = rng.bit_generator.state
    shape(ZOMBIE_EDGE + (255,), size * 0.018)
    rng.bit_generator.state = state
    shape(ZOMBIE_FILL + (235,), 0)
    for _ in range(14):
        x, y = rng.uniform(0.3, 0.7) * size, rng.uniform(0.35, 0.75) * size
        r = rng.uniform(0.01, 0.03) * size
        draw.ellipse([x - r, y - r, x + r, y + r], fill=ZOMBIE_EDGE + (150,))

    image = image.resize((height, height), Image.LANCZOS)
    if mirror:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    return image


def place(layer, sprite, cx, cy, angle):
    rotated = sprite.rotate(angle, resample=Image.BICUBIC, expand=True)
    layer.alpha_composite(rotated, (int(cx - rotated.width / 2), int(cy - rotated.height / 2)))


def make_roundel(radius, text):
    """White race roundel with a navy ring and number, drawn upright."""
    scale = 4
    size = radius * 2 * scale
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse([0, 0, size - 1, size - 1], fill=NAVY + (255,))
    ring = int(size * 0.07)
    draw.ellipse([ring, ring, size - 1 - ring, size - 1 - ring], fill=SNOW + (255,))
    font = ImageFont.truetype(FONT_PATH, int(size * 0.52))
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    draw.text(((size - (x1 - x0)) / 2 - x0, (size - (y1 - y0)) / 2 - y0), text, font=font, fill=NAVY + (255,))
    return image.resize((radius * 2, radius * 2), Image.LANCZOS)


def build(output):
    t = Template(my.TEMPLATE_PATH)
    shape = t.alpha.shape
    rng = np.random.default_rng(2027)
    left, right, u, v = my.side_fields(t)
    sides = left | right

    rgb = np.zeros(shape + (3,), np.float32)
    scene = mountain_scene(u, v, shape, (my.SIDE_LENGTH, my.SIDE_HEIGHT))
    rgb[sides] = scene[sides]

    gate = t.mask(my.LIFTGATE)
    gate_u = np.clip((t.x - 336.0) / 357.0, 0, 1)
    gate_v = np.clip(0.15 + 0.85 * (t.y - 769.0) / 165.0, 0, 1)
    gate_scene = mountain_scene(gate_u, gate_v, shape, (357.0, 165.0))
    rgb[gate] = gate_scene[gate]

    hood = t.mask(my.HOOD)
    a, b = my.hood_fields(t)
    hood_rgb = gradient_map(np.clip(1.0 - a, 0, 1) * 0.55, SKY_STOPS)
    rgb[hood] = hood_rgb[hood]

    bumper = t.mask(my.FRONT_BUMPER)
    front_low = np.clip((95.0 - t.y) / 89.0, 0, 1)
    bumper_rgb = blend(np.broadcast_to(np.array((58, 69, 150), np.float32), shape + (3,)).copy(),
                       SNOW, smoothstep(0.70, 0.92, front_low + 0.08 * (fbm(shape, 130, 24, 3) - 0.5)))
    rgb[bumper] = bumper_rgb[bumper]

    rear = t.mask(my.REAR_BUMPER)
    rear_low = np.clip((t.y - 940.0) / 77.0, 0, 1)
    rear_rgb = blend(np.broadcast_to(np.array((58, 69, 150), np.float32), shape + (3,)).copy(),
                     SNOW, smoothstep(0.72, 0.94, rear_low + 0.08 * (fbm(shape, 131, 24, 3) - 0.5)))
    rgb[rear] = rear_rgb[rear]

    trim = t.mask(my.MIRROR_L, my.MIRROR_R, my.ROOF_RAIL_L, my.ROOF_RAIL_R)
    rgb[trim] = NAVY
    pin = t.mask(my.ROOF_RAIL_L, my.ROOF_RAIL_R) & (t.edge_distance > 4.5) & (t.edge_distance < 6.0)
    rgb[pin] = SNOW

    centre = t.mask(my.FRONT_BUMPER, my.HOOD, my.LIFTGATE, my.REAR_BUMPER)
    offset = np.abs(t.x - my.CENTER_X)
    stripe = centre & (offset >= 9) & (offset <= 31)
    stripe_edge = centre & (((offset >= 6) & (offset < 9)) | ((offset > 31) & (offset <= 34)))
    rgb[stripe] = SNOW
    rgb[stripe_edge] = NAVY

    sparkle = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sparkle)
    for _ in range(650):
        x, y = rng.uniform(130, 900), rng.uniform(95, 1020)
        r = rng.uniform(0.7, 2.0)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(rng.uniform(110, 230))))
    rgb = paste_rgba(rgb, sparkle)

    decals = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    roundel = make_roundel(34, RACE_NUMBER)
    place(decals, roundel, 232, 450, -90)
    place(decals, roundel, 792, 456, 90)

    hands = [
        (466, 976, 8, False, 50, 1),
        (556, 978, -8, True, 50, 2),
        (428, 903, 12, False, 42, 3),
        (596, 905, -12, True, 42, 4),
        (272, 818, -100, False, 50, 5),
        (752, 824, 100, True, 50, 6),
    ]
    for cx, cy, angle, mirror, height, seed in hands:
        place(decals, make_hand(height, seed, mirror), cx, cy, angle)
    rgb = paste_rgba(rgb, decals)

    save_wrap(rgb, t, output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUTPUT)
