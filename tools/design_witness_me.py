"""Witness Me: a desert war-car livery with signature artwork on every face.

Front doors: a red-suited guitarist strapped in front of a speaker wall,
silhouetted against a huge desert sun, with a flamethrower jet firing
forward out of the guitar. Rear doors: WITNESS ME in chalky war paint.
Hood: skull over crossed pistons. Front bumper: a toothy war grin under
the headlights. Mirrors: chrome. Everything sits on weathered matte black.

Usage: python3 tools/design_witness_me.py [output.png]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

import modely_2025_base as my
from design_wasteland import draw_rivet, lowness_field, matte_black, scatter_points, weather
from wrap_lib import Template, fbm, gradient_map, smoothstep, save_wrap

OUTPUT = os.path.join(os.path.dirname(__file__), "..", "my-wraps", "Wraps", "Witness_Me.png")
TEXT_FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

S = 2
SIDE_W, SIDE_H = int(my.SIDE_LENGTH), int(my.SIDE_HEIGHT)

CHALK = (236, 232, 220)
BONE = (233, 226, 208)
OUTLINE = (12, 10, 9)
SUIT = (150, 22, 18)
SUIT_LIGHT = (196, 44, 30)
MASK = (226, 212, 196)
JET_STOPS = [
    (0.00, (110, 20, 10)),
    (0.25, (200, 45, 15)),
    (0.50, (245, 122, 25)),
    (0.75, (255, 202, 62)),
    (1.00, (255, 246, 205)),
]

SUN_CENTER, SUN_RADIUS = (352, 96), 62
GUITARIST_X = 360
HEADSTOCK = (292, 80)
JET_CONTROL, JET_END = (170, 50), (24, 40)


def scaled(points):
    return [(x * S, y * S) for x, y in points]


def sun_layer():
    """Desert sun: yellow core fading to orange and red at the rim, with a glow."""
    yy, xx = np.mgrid[0:SIDE_H * S, 0:SIDE_W * S].astype(np.float32) / S
    dist = np.hypot(xx - SUN_CENTER[0], yy - SUN_CENTER[1]) / SUN_RADIUS
    color = gradient_map(np.clip(dist, 0, 1), [(0.0, (255, 226, 120)), (0.55, (255, 160, 50)),
                                               (0.9, (240, 92, 28)), (1.0, (205, 60, 22))])
    alpha = smoothstep(1.02, 0.98, dist) + 0.45 * np.exp(-((dist - 1.0) / 0.25) ** 2) * (dist > 1)
    rgba = np.dstack([color, np.clip(alpha, 0, 1) * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def draw_speaker(draw, x, y, size):
    """One cabinet with a chrome-rimmed cone, coordinates in canvas units."""
    x0, y0, x1, y1 = x * S, y * S, (x + size) * S, (y + size) * S
    draw.rectangle([x0, y0, x1, y1], fill=(20, 19, 18, 255), outline=(60, 58, 55, 255), width=S)
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, size * 0.40 * S
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(176, 174, 168, 255))
    r2 = r * 0.82
    draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(36, 35, 34, 255))
    r3 = r * 0.50
    draw.ellipse([cx - r3, cy - r3, cx + r3, cy + r3], fill=(58, 56, 54, 255))
    r4 = r * 0.22
    draw.ellipse([cx - r4, cy - r4, cx + r4, cy + r4], fill=(120, 118, 112, 255))
    hl = r * 0.9
    draw.arc([cx - hl, cy - hl, cx + hl, cy + hl], 200, 250, fill=(235, 235, 230, 255), width=S)


def speaker_wall_layer():
    layer = Image.new("RGBA", (SIDE_W * S, SIDE_H * S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    size = 33
    for row, y in enumerate((110, 143)):
        for col in range(7):
            x = 248 + col * size - (row % 2) * 6
            draw_speaker(draw, x, y, size)
    for hx in (262, 430):
        draw.polygon(scaled([(hx - 4, 110), (hx + 4, 110), (hx + 14, 88), (hx - 14, 88)]),
                     fill=(150, 146, 138, 255), outline=OUTLINE + (255,))
        draw.ellipse(scaled([(hx - 14, 84), (hx + 14, 92)]), fill=(40, 38, 36, 255), outline=(190, 186, 178, 255))
    return layer


def limb(draw, points, width, fill):
    draw.line(scaled(points), fill=fill, width=int(width * S), joint="curve")
    for x, y in points:
        r = width * S / 2
        draw.ellipse([x * S - r, y * S - r, x * S + r, y * S + r], fill=fill)


def guitar_body(angle):
    """Double-cutaway chrome guitar body, neck pointing along +x before rotation."""
    k = S * 2
    body = Image.new("RGBA", (int(48 * k), int(34 * k)), (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    outline = OUTLINE + (255,)
    shapes = [((4, 5, 32, 31), "lower"), ((20, 8, 40, 28), "upper")]
    for grow, color in ((1.6, outline), (0.0, (212, 210, 204, 255))):
        for (x0, y0, x1, y1), _ in shapes:
            d.ellipse([(x0 - grow) * k, (y0 - grow) * k, (x1 + grow) * k, (y1 + grow) * k], fill=color)
        d.polygon([((36 - grow) * k, (6 - grow) * k), ((46 + grow) * k, (2 - grow) * k), ((38 + grow) * k, (14 + grow) * k)], fill=color)
        d.polygon([((36 - grow) * k, (28 + grow) * k), ((46 + grow) * k, (32 + grow) * k), ((38 + grow) * k, (20 - grow) * k)], fill=color)
    d.ellipse([9 * k, 17 * k, 21 * k, 27 * k], fill=(150, 24, 20, 255))
    d.line([(16 * k, 13 * k), (34 * k, 17 * k)], fill=(60, 58, 55, 255), width=int(1.4 * k))
    d.arc([6 * k, 7 * k, 30 * k, 29 * k], 200, 260, fill=(250, 250, 248, 255), width=int(1.2 * k))
    body = body.resize((body.width // 2, body.height // 2), Image.LANCZOS)
    return body.rotate(-angle, resample=Image.BICUBIC, expand=True)


def guitarist_layer():
    """Red-suited guitarist facing the front of the car, harnessed by bungee cords."""
    layer = Image.new("RGBA", (SIDE_W * S, SIDE_H * S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    gx = GUITARIST_X
    for sx, top_x in ((gx - 11, gx - 26), (gx + 11, gx + 28)):
        draw.line(scaled([(sx, 76), (top_x, 30)]), fill=(80, 78, 72, 255), width=int(1.8 * S))

    outline = OUTLINE + (255,)
    suit = SUIT + (255,)
    front_leg = [(gx - 5, 108), (gx - 13, 138), (gx - 19, 165)]
    back_leg = [(gx + 6, 108), (gx + 15, 138), (gx + 22, 165)]
    for width, color in ((12.5, outline), (9.5, suit)):
        limb(draw, front_leg, width, color)
        limb(draw, back_leg, width, color)
    draw.polygon(scaled([(gx - 29, 163), (gx - 13, 163), (gx - 12, 172), (gx - 31, 172)]), fill=outline)
    draw.polygon(scaled([(gx + 16, 163), (gx + 32, 163), (gx + 34, 172), (gx + 16, 172)]), fill=outline)

    torso = [(gx - 15, 72), (gx + 15, 72), (gx + 11, 112), (gx - 11, 112)]
    draw.polygon(scaled(torso), fill=suit, outline=outline, width=int(1.8 * S))
    draw.line(scaled([(gx - 10, 78), (gx - 5, 108)]), fill=SUIT_LIGHT + (255,), width=int(2.5 * S))
    draw.line(scaled([(gx - 15, 74), (gx + 15, 92)]), fill=(60, 50, 44, 255), width=int(2 * S))

    back_arm = [(gx + 12, 77), (gx + 19, 95), (gx + 5, 105)]
    for width, color in ((10, outline), (7, suit)):
        limb(draw, back_arm, width, color)

    body_center = (gx + 1, 104)
    neck_dir = np.array([HEADSTOCK[0] - body_center[0], HEADSTOCK[1] - body_center[1]], np.float64)
    angle = np.degrees(np.arctan2(neck_dir[1], neck_dir[0]))
    neck_dir /= np.linalg.norm(neck_dir)
    normal = np.array([-neck_dir[1], neck_dir[0]])
    for offset in (-3.4, 3.4):
        start = np.array(body_center) + normal * offset
        end = np.array(HEADSTOCK) + normal * offset
        draw.line(scaled([tuple(start), tuple(end)]), fill=outline, width=int(4.6 * S))
        draw.line(scaled([tuple(start), tuple(end)]), fill=(118, 74, 38, 255), width=int(2.6 * S))
    head_block = [tuple(np.array(HEADSTOCK) + normal * k + neck_dir * dd) for k, dd in
                  ((-7, 0), (7, 0), (7, 8), (-7, 8))]
    draw.polygon(scaled(head_block), fill=(205, 203, 196, 255), outline=outline)

    body = guitar_body(angle)
    layer.alpha_composite(body, (int(body_center[0] * S - body.width / 2), int(body_center[1] * S - body.height / 2)))

    front_arm = [(gx - 12, 77), (gx - 24, 89), (gx - 38, 91)]
    for width, color in ((10, outline), (7, suit)):
        limb(draw, front_arm, width, color)

    draw.ellipse(scaled([(gx - 8, 56), (gx + 8, 73)]), fill=outline)
    draw.ellipse(scaled([(gx - 6.5, 57.5), (gx + 6.5, 71.5)]), fill=MASK + (255,))
    draw.polygon(scaled([(gx - 6, 62), (gx - 1, 63), (gx - 2, 67), (gx - 6, 66)]), fill=outline)
    draw.polygon(scaled([(gx + 6, 62), (gx + 1, 63), (gx + 2, 67), (gx + 6, 66)]), fill=outline)
    draw.arc(scaled([(gx - 9, 54), (gx + 9, 75)]), 180, 360, fill=SUIT + (255,), width=int(2.5 * S))
    return layer


def jet_layer(seed):
    """Flamethrower jet from the headstock toward the front, ending in smoke."""
    width, height = SIDE_W * S, SIDE_H * S
    t_path = np.linspace(0, 1, 400)
    p0, p1, p2 = (np.array(p, np.float64) for p in (HEADSTOCK, JET_CONTROL, JET_END))
    path = ((1 - t_path) ** 2)[:, None] * p0 + (2 * (1 - t_path) * t_path)[:, None] * p1 + (t_path ** 2)[:, None] * p2
    tree = cKDTree(path * S)
    yy, xx = np.mgrid[0:height, 0:width]
    dist, idx = tree.query(np.column_stack([xx.ravel(), yy.ravel()]))
    dist = dist.reshape(height, width) / S
    t = t_path[idx].reshape(height, width)
    turb = fbm((height, width), seed, base_cells=24, octaves=4)
    half = (2.5 + 26.0 * t ** 0.85) * (0.8 + 0.5 * turb)
    inner = 1.0 - dist / half
    heat = np.clip(0.85 * inner + 0.40 * (1.0 - t), 0, 1)
    color = gradient_map(heat, JET_STOPS)
    alpha = smoothstep(0.0, 0.18, inner) * (1.0 - smoothstep(0.80, 1.0, t))
    smoke_zone = smoothstep(0.70, 1.0, t) * smoothstep(-0.6, 0.3, inner)
    smoke = smoke_zone * smoothstep(0.45, 0.75, fbm((height, width), seed + 1, base_cells=16, octaves=4))
    color = color * (1 - smoke[..., None]) + np.array((40, 36, 34), np.float32) * smoke[..., None]
    alpha = np.maximum(alpha, smoke * 0.85)
    bloom = np.exp(-((xx / S - HEADSTOCK[0]) ** 2 + (yy / S - HEADSTOCK[1]) ** 2) / 30.0)
    color = color * (1 - bloom[..., None]) + np.array((255, 250, 225), np.float32) * bloom[..., None]
    alpha = np.maximum(alpha, bloom)
    rgba = np.dstack([np.clip(color, 0, 255), np.clip(alpha, 0, 1) * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def painted_text(text, box_w, box_h, seed, color=CHALK, drips=10, tilt=-3.0):
    """Chalky hand-painted lettering with rough edges, brush streaks and drips."""
    rng = np.random.default_rng(seed)
    font = ImageFont.truetype(TEXT_FONT, 240)
    probe = Image.new("L", (10, 10))
    x0, y0, x1, y1 = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    mask = Image.new("L", (x1 - x0 + 40, y1 - y0 + 40), 0)
    ImageDraw.Draw(mask).text((20 - x0, 20 - y0), text, font=font, fill=255)
    w, h = int(box_w * S), int(box_h * S)
    text_h = int(h * 0.78)
    mask = mask.resize((w, text_h), Image.LANCZOS)
    canvas = Image.new("L", (w, h), 0)
    canvas.paste(mask, (0, 0))
    m = np.asarray(canvas.filter(ImageFilter.GaussianBlur(1.2 * S)), np.float32) / 255.0
    rough = fbm((h, w), seed, base_cells=max(4, w // 12), octaves=3)
    solid = smoothstep(0.42, 0.58, m + 0.45 * (rough - 0.5))

    cols = np.nonzero(solid[: text_h].max(axis=0) > 0.5)[0]
    drip_layer = Image.new("L", (w, h), 0)
    dd = ImageDraw.Draw(drip_layer)
    for x in rng.choice(cols, size=min(drips, len(cols)), replace=False):
        rows = np.nonzero(solid[:, x] > 0.5)[0]
        if not len(rows):
            continue
        y_start = rows.max()
        length = rng.uniform(0.08, 0.22) * h
        dw = rng.uniform(1.2, 2.2) * S
        dd.line([x, y_start, x, y_start + length], fill=255, width=int(dw))
        dd.ellipse([x - dw, y_start + length - dw, x + dw, y_start + length + dw], fill=255)
    solid = np.maximum(solid, np.asarray(drip_layer, np.float32) / 255.0)

    streak = fbm((h, w // 6 + 1), seed + 7, base_cells=8, octaves=3)
    streak = np.asarray(Image.fromarray(streak.astype(np.float32), "F").resize((w, h)))
    dry = 0.78 + 0.22 * fbm((h, w), seed + 9, base_cells=max(4, w // 4), octaves=2)
    alpha = solid * dry * (1.0 - 0.25 * smoothstep(0.75, 0.92, streak))
    rgba = np.dstack([np.full((h, w), c, np.float32) for c in color] + [alpha * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA").rotate(tilt, resample=Image.BICUBIC, expand=True)


def side_canvases():
    """Left and right side artwork in car-side view, plus the side lettering."""
    art = Image.new("RGBA", (SIDE_W * S, SIDE_H * S), (0, 0, 0, 0))
    for layer in (sun_layer(), speaker_wall_layer(), guitarist_layer(), jet_layer(61)):
        art.alpha_composite(layer)
    left = art.copy()
    right = art.transpose(Image.FLIP_LEFT_RIGHT)
    line1 = painted_text("WITNESS", 172, 50, seed=71, drips=7)
    line2 = painted_text("ME!", 104, 64, seed=72, drips=4)
    left.alpha_composite(line1, (int(470 * S), int(36 * S)))
    left.alpha_composite(line2, (int(500 * S), int(84 * S)))
    right.alpha_composite(line1, (int(234 * S), int(36 * S)))
    right.alpha_composite(line2, (int(268 * S), int(84 * S)))
    return left, right


def sample_canvas(canvas, rows, cols):
    """Bilinear sample of a premultiplied RGBA canvas at canvas-pixel coordinates."""
    data = np.asarray(canvas, np.float32) / 255.0
    alpha = data[..., 3]
    premul = data[..., :3] * alpha[..., None]
    coords = [rows, cols]
    a = ndimage.map_coordinates(alpha, coords, order=1, mode="constant")
    rgb = np.stack([ndimage.map_coordinates(premul[..., c], coords, order=1, mode="constant")
                    for c in range(3)], axis=-1)
    return rgb * 255.0, a


def apply_side_art(rgb, t, cover):
    left_canvas, right_canvas = side_canvases()
    return apply_side_canvases(rgb, t, cover, left_canvas, right_canvas)


def apply_side_canvases(rgb, t, cover, left_canvas, right_canvas):
    """Map car-side-view canvases (front at left / front at right) onto both sides."""
    left_mask, right_mask, u, v = my.side_fields(t)
    for mask, canvas, flip in ((left_mask, left_canvas, False), (right_mask, right_canvas, True)):
        ys, xs = np.nonzero(mask)
        cu = (1.0 - u[ys, xs]) if flip else u[ys, xs]
        rows = v[ys, xs] * SIDE_H * S
        cols = cu * SIDE_W * S
        premul, a = sample_canvas(canvas, rows, cols)
        rgb[ys, xs] = rgb[ys, xs] * (1 - a[:, None]) + premul
        cover[ys, xs] = np.maximum(cover[ys, xs], a)
    return rgb, cover


def skull_emblem(size=(240, 210)):
    """Skull over crossed pistons, drawn upright."""
    w, h = size[0] * S * 2, size[1] * S * 2
    k = S * 2
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    outline = OUTLINE + (255,)

    piston = Image.new("RGBA", (int(46 * k), int(170 * k)), (0, 0, 0, 0))
    pd = ImageDraw.Draw(piston)
    pd.rectangle([18 * k, 30 * k, 28 * k, 165 * k], fill=(110, 108, 104, 255), outline=outline, width=int(2 * k))
    pd.rounded_rectangle([3 * k, 2 * k, 43 * k, 40 * k], radius=5 * k, fill=(150, 148, 142, 255),
                         outline=outline, width=int(2.5 * k))
    for gy in (10, 16, 22):
        pd.line([5 * k, gy * k, 41 * k, gy * k], fill=(60, 58, 55, 255), width=int(1.5 * k))
    pd.ellipse([17 * k, 26 * k, 29 * k, 38 * k], fill=(70, 68, 64, 255), outline=outline)
    pd.ellipse([13 * k, 152 * k, 33 * k, 168 * k], fill=(110, 108, 104, 255), outline=outline, width=int(2 * k))
    for angle in (35, -35):
        rotated = piston.rotate(angle, resample=Image.BICUBIC, expand=True)
        image.alpha_composite(rotated, (int(w / 2 - rotated.width / 2), int(h * 0.52 - rotated.height / 2)))

    d = ImageDraw.Draw(image)
    cx = size[0] / 2

    def pts(points):
        return [(x * k, y * k) for x, y in points]

    d.ellipse(pts([(cx - 56, 24), (cx + 56, 130)]), fill=outline)
    d.polygon(pts([(cx - 50, 100), (cx + 50, 100), (cx + 40, 150), (cx - 40, 150)]), fill=outline)
    d.rounded_rectangle(pts([(cx - 34, 140), (cx + 34, 186)]), radius=10 * k, fill=outline)
    d.ellipse(pts([(cx - 52, 28), (cx + 52, 126)]), fill=BONE + (255,))
    d.polygon(pts([(cx - 46, 100), (cx + 46, 100), (cx + 37, 146), (cx - 37, 146)]), fill=BONE + (255,))
    d.rounded_rectangle(pts([(cx - 30, 143), (cx + 30, 182)]), radius=8 * k, fill=BONE + (255,))
    d.polygon(pts([(cx - 40, 86), (cx - 10, 94), (cx - 10, 118), (cx - 34, 114)]), fill=outline)
    d.polygon(pts([(cx + 40, 86), (cx + 10, 94), (cx + 10, 118), (cx + 34, 114)]), fill=outline)
    d.polygon(pts([(cx - 7, 124), (cx + 7, 124), (cx, 138)]), fill=outline)
    for i in range(-3, 4):
        x = cx + i * 8.5
        d.line(pts([(x, 150), (x, 176)]), fill=outline, width=int(2.2 * k))
    d.line(pts([(cx - 30, 162), (cx + 30, 162)]), fill=outline, width=int(2.2 * k))
    d.line(pts([(cx + 12, 32), (cx + 6, 48), (cx + 16, 58), (cx + 8, 74)]), fill=outline, width=int(2 * k))
    d.line(pts([(cx - 20, 36), (cx - 26, 52)]), fill=outline, width=int(1.6 * k))
    return image.resize((size[0] * S, size[1] * S), Image.LANCZOS)


def place_on_template(rgb, cover, layer, center, angle, scale_to=None):
    """Rotate and paste an RGBA layer (canvas units = S) onto the template canvas."""
    if scale_to:
        layer = layer.resize(scale_to, Image.LANCZOS)
    else:
        layer = layer.resize((layer.width // S, layer.height // S), Image.LANCZOS)
    layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    full = Image.new("RGBA", (rgb.shape[1], rgb.shape[0]), (0, 0, 0, 0))
    full.alpha_composite(layer, (int(center[0] - layer.width / 2), int(center[1] - layer.height / 2)))
    data = np.asarray(full, np.float32)
    a = data[..., 3] / 255.0
    rgb = rgb * (1 - a[..., None]) + data[..., :3] * a[..., None]
    return rgb, np.maximum(cover, a)


def war_grin(rgb, t, cover):
    """Dark mouth with bone teeth across the front bumper, corners curling up."""
    mask = t.mask(my.FRONT_BUMPER)
    half = 196.0
    rel = (t.x - my.CENTER_X) / half
    lower = 28.0 + 46.0 * rel ** 2
    upper = 84.0 - 6.0 * rel ** 2
    mouth = mask & (np.abs(rel) < 1.0) & (t.y > lower) & (t.y < upper)
    rgb[mouth] = (44, 10, 8)

    layer = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fill, edge = BONE + (255,), OUTLINE + (255,)
    for i in range(-6, 7):
        x = my.CENTER_X + i * 28.0
        r = (x - my.CENTER_X) / half
        if abs(r) > 0.92:
            continue
        top = 84.0 - 6.0 * r ** 2
        bot = 28.0 + 46.0 * r ** 2
        gap = top - bot
        d.polygon([(x - 12, top), (x + 12, top), (x, top - min(22, gap * 0.48))], fill=fill, outline=edge)
        xl = x + 14
        rl = (xl - my.CENTER_X) / half
        if abs(rl) < 0.88:
            bl = 28.0 + 46.0 * rl ** 2
            tl = 84.0 - 6.0 * rl ** 2
            d.polygon([(xl - 11, bl), (xl + 11, bl), (xl, bl + min(18, (tl - bl) * 0.42))], fill=fill, outline=edge)
    data = np.asarray(layer, np.float32)
    a = data[..., 3] / 255.0 * mask
    rgb = rgb * (1 - a[..., None]) + data[..., :3] * a[..., None]
    lips = mask & (np.abs(rel) < 1.02) & ((np.abs(t.y - lower) < 1.6) | (np.abs(t.y - upper) < 1.6))
    rgb[lips] = OUTLINE
    cover = np.maximum(cover, np.where(mouth, 1.0, 0.0))
    return rgb, np.maximum(cover, a)


def chrome(rgb, t):
    """Mirror caps in polished chrome bands."""
    for panel in (my.MIRROR_L, my.MIRROR_R):
        mask = t.mask(panel)
        ys = t.y[mask]
        f = (ys - ys.min()) / max(ys.max() - ys.min(), 1)
        value = gradient_map(f, [(0.0, (238, 240, 244)), (0.40, (170, 176, 186)), (0.48, (60, 62, 68)),
                                 (0.62, (120, 124, 132)), (1.0, (214, 218, 226))])
        rgb[mask] = value
    return rgb


def build(output):
    t = Template(my.TEMPLATE_PATH)
    shape = t.alpha.shape
    rng = np.random.default_rng(2015)
    left, right, u, v = my.side_fields(t)
    low = lowness_field(t, v)
    rgb = matte_black(t)
    cover = np.zeros(shape, np.float32)

    rgb, cover = apply_side_art(rgb, t, cover)
    rgb, cover = place_on_template(rgb, cover, skull_emblem(), (my.CENTER_X, 203), 180, scale_to=(200, 175))
    rgb, cover = war_grin(rgb, t, cover)
    rgb, cover = place_on_template(rgb, cover, painted_text("V8", 60, 44, seed=81, drips=4, tilt=0),
                                   (my.CENTER_X, 912), 0)
    rgb, cover = place_on_template(rgb, cover, painted_text("WITNESS ME", 170, 40, seed=82, drips=6, tilt=0),
                                   (my.CENTER_X, 974), 0)
    cover *= (t.panels > 0)

    rgb = weather(rgb, t, low, left | right, rng, protect=cover, marks_count=200)
    rgb = chrome(rgb, t)

    rivets = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rivets)
    ring = t.mask(my.HOOD, my.LIFTGATE) & (t.edge_distance > 7.5) & (t.edge_distance < 9.0)
    for x, y in scatter_points(ring, 38, rng):
        draw_rivet(rd, x, y)
    data = np.asarray(rivets, np.float32)
    a = data[..., 3:4] / 255.0
    rgb = rgb * (1 - a) + data[..., :3] * a

    save_wrap(rgb, t, output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUTPUT)
