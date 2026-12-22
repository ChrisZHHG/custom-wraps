"""Witness Me: a desert war-car livery built around the flame-guitar warrior.

Hood: a full mural of a red-suited guitarist on bungee cords in front of a
speaker wall, silhouetted against a huge desert sun, firing a flamethrower
jet out of a double-neck guitar. Front bumper: a chrome-sprayed grin of
crooked, chipped teeth with overspray and drips. Front doors: WITNESS ME!
in chalky war paint. Rear doors: skull over crossed pistons. Wheel arches:
rings of chrome spikes. Mirrors: matte black with a mist of chrome overspray.
Rear: V8 and WITNESS ME. Everything else is weathered matte black.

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

HS = 3
HOOD_W, HOOD_H = 280, 210
HOOD_ORIGIN = (371, 100)

BUMPER_W, BUMPER_H = 400, 86
BUMPER_ORIGIN = (311, 4)
BK = 4

FRONT_ARCH = ((137.0, 163.0), 84.5, (-100.0, -24.0))
REAR_ARCH = ((665.5, 194.5), 96.0, (-160.0, -22.0))

CHALK = (236, 232, 220)
BONE = (233, 226, 208)
OUTLINE = (12, 10, 9)
SUIT = (158, 22, 18)
SUIT_LIGHT = (214, 52, 34)
SUIT_DARK = (92, 12, 10)
MASK = (232, 218, 200)
MASK_SHADE = (170, 148, 130)
STRAP = (56, 38, 26)
JET_STOPS = [
    (0.00, (110, 20, 10)),
    (0.25, (200, 45, 15)),
    (0.50, (245, 122, 25)),
    (0.75, (255, 202, 62)),
    (1.00, (255, 246, 205)),
]
SKY_STOPS = [
    (0.00, (22, 9, 7)),
    (0.30, (78, 26, 12)),
    (0.60, (176, 70, 24)),
    (0.85, (240, 140, 48)),
    (1.00, (255, 192, 92)),
]
CHROME_STOPS = [
    (0.00, (118, 124, 136)),
    (0.16, (226, 230, 238)),
    (0.34, (255, 255, 255)),
    (0.48, (160, 166, 178)),
    (0.56, (54, 58, 70)),
    (0.70, (112, 118, 132)),
    (0.88, (214, 218, 228)),
    (1.00, (150, 156, 168)),
]
SUN_STOPS = [
    (0.00, (255, 246, 196)),
    (0.55, (255, 204, 88)),
    (0.85, (250, 146, 44)),
    (1.00, (232, 98, 30)),
]

SUN, SUN_R = (110, 70), 62
GUITAR_BODY = (116, 126)
HEADSTOCK = (202, 56)
NECK_GAP = 5.5
LEG_LEFT = [(122, 136, 19.0), (97, 165, 14.5), (78, 192, 11.5)]
LEG_RIGHT = [(148, 134, 19.0), (175, 159, 14.5), (197, 192, 11.5)]
TORSO = [(96, 79), (118, 72), (152, 70), (158, 84), (154, 108), (152, 136), (146, 146), (118, 148),
         (112, 130), (104, 104)]
HEAD = (117, 49)
STRUM_ARM = [(101, 84, 14.0), (78, 113, 11.5), (106, 131, 9.0)]
FRET_ARM = [(152, 78, 14.0), (176, 108, 11.5), (168, 84, 9.0)]
CORDS = [((106, 86), (50, -4)), ((148, 82), (188, -4)), ((120, 138), (16, 94)), ((152, 136), (264, 94))]
JET_CONTROL, JET_END = (230, 36), (236, 22)
FIREBALL = (234, 34)


def pts(points, k):
    return [(x * k, y * k) for x, y in points]


def limb(draw, points, width, fill, k):
    """Thick jointed stroke through canvas-unit points."""
    draw.line(pts(points, k), fill=fill, width=int(width * k), joint="curve")
    r = width * k / 2
    for x, y in points:
        draw.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=fill)


def tapered(draw, joints, grow, fill, k):
    """Limb whose width changes from joint to joint: (x, y, width) per joint."""
    for (x0, y0, w0), (x1, y1, w1) in zip(joints[:-1], joints[1:]):
        d = np.array([x1 - x0, y1 - y0], np.float64)
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        r0, r1 = (w0 + grow) / 2, (w1 + grow) / 2
        quad = [(x0 + n[0] * r0, y0 + n[1] * r0), (x1 + n[0] * r1, y1 + n[1] * r1),
                (x1 - n[0] * r1, y1 - n[1] * r1), (x0 - n[0] * r0, y0 - n[1] * r0)]
        draw.polygon(pts(quad, k), fill=fill)
    for x, y, w in joints:
        r = (w + grow) / 2
        draw.ellipse(pts([(x - r, y - r), (x + r, y + r)], k), fill=fill)


def outlined_limb(draw, joints, k, fill=SUIT, light=SUIT_LIGHT, dark=SUIT_DARK):
    """Cartoon limb: dark outline, flat suit color, a shadow side and a highlight stroke."""
    tapered(draw, joints, 3.4, OUTLINE + (255,), k)
    tapered(draw, joints, 0.0, fill + (255,), k)
    shade = [(x + w * 0.22, y + w * 0.10, w * 0.45) for x, y, w in joints]
    tapered(draw, shade, 0.0, dark + (255,), k)
    shine = [(x - w * 0.24, y - w * 0.12) for x, y, w in joints]
    draw.line(pts(shine, k), fill=light + (255,), width=max(1, int(joints[0][2] * 0.2 * k)), joint="curve")


def neck_frame():
    """Unit vector along the guitar neck and its normal."""
    direction = np.array(HEADSTOCK, np.float64) - np.array(GUITAR_BODY, np.float64)
    direction /= np.linalg.norm(direction)
    return direction, np.array([-direction[1], direction[0]])


def nozzle():
    """Muzzle of the flamethrower at the end of the upper neck."""
    direction, normal = neck_frame()
    return tuple(np.array(HEADSTOCK) - normal * NECK_GAP + direction * 9.0)


def sky_layer():
    """Dust-hazed dusk sky glowing around a huge desert sun."""
    h, w = HOOD_H * HS, HOOD_W * HS
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / HS
    dist = np.hypot(xx - SUN[0], yy - SUN[1])
    glow = np.exp(-(dist / 118.0) ** 2)
    haze = fbm((h, w), 301, base_cells=6, octaves=5)
    bands = fbm((h, w // 12 + 1), 302, base_cells=10, octaves=4)
    bands = np.asarray(Image.fromarray(bands.astype(np.float32), "F").resize((w, h), Image.BILINEAR))
    sky = gradient_map(np.clip(0.82 * glow + 0.12 * haze + 0.10 * (bands - 0.5), 0, 1), SKY_STOPS)

    rel = np.clip(dist / SUN_R, 0, 1)
    sun = gradient_map(rel, SUN_STOPS)
    sun_bands = smoothstep(0.55, 0.62, bands) * smoothstep(0.35, 0.9, (yy - SUN[1]) / SUN_R) * 0.35
    sun = sun * (1 - sun_bands[..., None]) + np.array((214, 84, 28), np.float32) * sun_bands[..., None]
    disc = smoothstep(1.01, 0.985, dist / SUN_R)
    rgb = sky * (1 - disc[..., None]) + sun * disc[..., None]
    rgba = np.dstack([np.clip(rgb, 0, 255), np.full((h, w), 255.0)]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def draw_speaker(draw, x, y, size, k):
    """One cabinet with a chrome-rimmed cone and a warm rim light on top."""
    x0, y0, x1, y1 = x * k, y * k, (x + size) * k, (y + size) * k
    draw.rectangle([x0, y0, x1, y1], fill=(20, 19, 18, 255), outline=(74, 70, 64, 255), width=k)
    draw.line([x0 + k, y0 + k, x1 - k, y0 + k], fill=(196, 106, 48, 255), width=k)
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, size * 0.40 * k
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(182, 178, 170, 255))
    r2 = r * 0.82
    draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(36, 35, 34, 255))
    r3 = r * 0.50
    draw.ellipse([cx - r3, cy - r3, cx + r3, cy + r3], fill=(60, 58, 56, 255))
    r4 = r * 0.22
    draw.ellipse([cx - r4, cy - r4, cx + r4, cy + r4], fill=(124, 120, 114, 255))
    hl = r * 0.9
    draw.arc([cx - hl, cy - hl, cx + hl, cy + hl], 200, 250, fill=(240, 236, 228, 255), width=k)


def draw_horn(draw, cx, base_y, k):
    """Flared trumpet horn standing on top of a speaker tower."""
    outline = OUTLINE + (255,)
    draw.polygon(pts([(cx - 4, base_y), (cx + 4, base_y), (cx + 14, base_y - 22), (cx - 14, base_y - 22)], k),
                 fill=(156, 150, 140, 255), outline=outline)
    draw.line(pts([(cx - 2, base_y - 2), (cx - 9, base_y - 20)], k), fill=(226, 222, 214, 255), width=k)
    draw.ellipse(pts([(cx - 15, base_y - 27), (cx + 15, base_y - 18)], k), fill=(34, 32, 30, 255),
                 outline=(204, 198, 188, 255), width=k)


def speaker_wall_layer():
    """Stepped wall of speaker towers with horns on the tallest stacks."""
    layer = Image.new("RGBA", (HOOD_W * HS, HOOD_H * HS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    size, bottom = 30, 204
    heights = (4, 4, 3, 2, 1, 2, 3, 4, 4)
    for col, rows in enumerate(heights):
        x = 5 + col * size
        for row in range(rows):
            draw_speaker(draw, x, bottom - (row + 1) * size, size, HS)
    for col in (0, 1, 7, 8):
        draw_horn(draw, 5 + col * size + size / 2, bottom - 4 * size, HS)
    return layer


def smooth_closed(points, samples=12):
    """Closed Catmull-Rom curve through the given points."""
    p = np.array(points, np.float64)
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        for s in np.linspace(0, 1, samples, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
    return [tuple(q) for q in out]


GUITAR_OUTLINE = smooth_closed([
    (-27, 0), (-25, -15), (-16, -24), (-3, -25), (7, -20), (16, -23), (27, -31), (25, -21),
    (19, -13), (19, 13), (25, 21), (27, 31), (16, 23), (7, 20), (-3, 25), (-16, 24), (-25, 15),
])


def guitar_body(angle, k, scale):
    """Twin-horn double-neck guitar body in chrome, neck pointing along +x before rotation."""
    q = k * scale * 2
    size = (int(64 * q), int(70 * q))
    body = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    ox, oy = 30 * q, 35 * q

    def bp(points, grow=0.0):
        out = []
        for x, y in points:
            r = np.hypot(x, y) + 1e-9
            out.append((ox + (x + grow * x / r) * q, oy + (y + grow * y / r) * q))
        return out

    d.polygon(bp(GUITAR_OUTLINE, 1.6), fill=OUTLINE + (255,))
    d.polygon(bp(GUITAR_OUTLINE), fill=(204, 204, 200, 255))
    d.polygon(bp([(x * 0.9 - 1.5, y * 0.9 - 1.5) for x, y in GUITAR_OUTLINE[60:150]]), fill=(236, 236, 232, 255))
    d.polygon(bp([(-14, -14), (2, -12), (6, 12), (-10, 16), (-18, 6)]), fill=(150, 24, 20, 255),
              outline=OUTLINE + (255,))
    for neck_y in (-NECK_GAP, NECK_GAP):
        for px in (-2, 8):
            d.rounded_rectangle(bp([(px - 2.4, neck_y - 2.6), (px + 2.4, neck_y + 2.6)]), radius=q,
                                fill=(36, 34, 32, 255))
        d.line(bp([(-12, neck_y - 2.4), (-12, neck_y + 2.4)]), fill=(70, 68, 64, 255), width=int(1.4 * q))
        d.line(bp([(-12, neck_y), (19, neck_y)]), fill=(214, 206, 190, 255), width=max(1, int(0.4 * q)))
    for kx, ky in ((-20, 10), (-15, 16), (-9, 19)):
        d.ellipse(bp([(kx - 1.6, ky - 1.6), (kx + 1.6, ky + 1.6)]), fill=(232, 228, 220, 255),
                  outline=OUTLINE + (255,))
    body = body.resize((size[0] // 2, size[1] // 2), Image.LANCZOS)
    return body.rotate(-angle, resample=Image.BICUBIC, expand=True)


def draw_guitar(layer, k):
    """Double-neck flame guitar held across the hips, necks raised toward the sky."""
    draw = ImageDraw.Draw(layer)
    outline = OUTLINE + (255,)
    direction, normal = neck_frame()
    angle = np.degrees(np.arctan2(direction[1], direction[0]))
    for offset in (-NECK_GAP, NECK_GAP):
        start = np.array(GUITAR_BODY) + normal * offset
        end = np.array(HEADSTOCK) + normal * offset
        draw.line(pts([tuple(start), tuple(end)], k), fill=outline, width=int(6.2 * k))
        draw.line(pts([tuple(start), tuple(end)], k), fill=(122, 76, 38, 255), width=int(3.8 * k))
        for f in np.linspace(0.25, 0.95, 9):
            p = start + (end - start) * f
            a, b = p + normal * 1.8, p - normal * 1.8
            draw.line(pts([tuple(a), tuple(b)], k), fill=(214, 206, 190, 255), width=max(1, int(0.5 * k)))
        block = [tuple(end + normal * n + direction * dd) for n, dd in ((-4.5, -1), (4.5, -1), (4.5, 9), (-4.5, 9))]
        draw.polygon(pts(block, k), fill=(212, 208, 200, 255), outline=outline)
        for f in (2.0, 5.0, 8.0):
            for side in (-1, 1):
                peg = end + direction * f + normal * side * 5.6
                draw.ellipse(pts([tuple(peg - 1.2), tuple(peg + 1.2)], k), fill=(232, 228, 220, 255), outline=outline)
    tip = np.array(HEADSTOCK) - normal * NECK_GAP + direction * 9.0
    base = tip - direction * 3.0
    tube = [tuple(base + normal * 2.4), tuple(tip + normal * 2.0), tuple(tip - normal * 2.0), tuple(base - normal * 2.4)]
    draw.polygon(pts(tube, k), fill=(64, 62, 58, 255), outline=outline)

    body = guitar_body(angle, k, 1.12)
    layer.alpha_composite(body, (int(GUITAR_BODY[0] * k - body.width / 2), int(GUITAR_BODY[1] * k - body.height / 2)))


def draw_head(draw, k):
    """Red hood around a pale stretched face mask with hollow eyes and a screaming mouth."""
    outline = OUTLINE + (255,)
    hx, hy = HEAD
    draw.ellipse(pts([(hx - 17.5, hy - 19.5), (hx + 17.5, hy + 18.5)], k), fill=outline)
    draw.ellipse(pts([(hx - 15.5, hy - 17.5), (hx + 15.5, hy + 16.5)], k), fill=SUIT + (255,))
    draw.chord(pts([(hx - 15.5, hy - 17.5), (hx + 15.5, hy + 16.5)], k), 300, 80, fill=SUIT_DARK + (255,))
    draw.arc(pts([(hx - 13, hy - 15), (hx + 9, hy + 10)], k), 160, 250, fill=SUIT_LIGHT + (255,), width=int(1.6 * k))
    draw.ellipse(pts([(hx - 11.5, hy - 12.5), (hx + 11.5, hy + 15.0)], k), fill=(54, 14, 12, 255))
    draw.ellipse(pts([(hx - 10.0, hy - 11.0), (hx + 10.0, hy + 13.5)], k), fill=MASK + (255,))
    draw.chord(pts([(hx - 10.0, hy - 11.0), (hx + 10.0, hy + 13.5)], k), 290, 70, fill=MASK_SHADE + (255,))
    for side in (-1, 1):
        cx = hx + side * 4.6
        draw.ellipse(pts([(cx - 3.6, hy - 5.2), (cx + 3.6, hy + 1.6)], k), fill=(70, 44, 40, 255))
        draw.ellipse(pts([(cx - 2.9, hy - 4.4), (cx + 2.9, hy + 1.2)], k), fill=outline)
        draw.arc(pts([(cx - 4.0, hy - 1.0), (cx + 4.0, hy + 4.6)], k), 20, 160, fill=MASK_SHADE + (255,),
                 width=max(1, int(0.7 * k)))
        draw.line(pts([(cx - side * 0.2, hy + 1.6), (cx + side * 0.6, hy + 4.4)], k), fill=(60, 34, 30, 255),
                  width=max(1, int(0.8 * k)))
    draw.line(pts([(hx, hy - 2.5), (hx - 0.6, hy + 4.4)], k), fill=MASK_SHADE + (255,), width=max(1, int(1.0 * k)))
    for side in (-1, 1):
        draw.ellipse(pts([(hx + side * 1.6 - 0.8, hy + 4.4), (hx + side * 1.6 + 0.8, hy + 5.6)], k), fill=outline)
    draw.ellipse(pts([(hx - 5.4, hy + 6.6), (hx + 5.4, hy + 13.4)], k), fill=(196, 140, 128, 255), outline=outline)
    draw.ellipse(pts([(hx - 4.0, hy + 7.6), (hx + 4.0, hy + 12.6)], k), fill=(36, 6, 6, 255))
    draw.chord(pts([(hx - 4.0, hy + 7.6), (hx + 4.0, hy + 12.6)], k), 200, 340, fill=(120, 30, 26, 255))
    for y0 in (-9.0, -7.0):
        draw.arc(pts([(hx - 6.5, hy + y0), (hx + 6.5, hy + y0 + 4)], k), 200, 340, fill=MASK_SHADE + (255,),
                 width=max(1, int(0.6 * k)))


def guitarist_layer():
    """Front view of the warrior: power stance, bungee harness, guitar raised to fire."""
    k = HS
    layer = Image.new("RGBA", (HOOD_W * k, HOOD_H * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    outline = OUTLINE + (255,)

    for start, end in CORDS:
        draw.line(pts([start, end], k), fill=outline, width=int(3.4 * k))
        draw.line(pts([start, end], k), fill=(132, 126, 112, 255), width=int(1.6 * k))

    for leg in (LEG_LEFT, LEG_RIGHT):
        outlined_limb(draw, leg, k)
    for boot in ([(62, 188), (92, 186), (98, 205), (56, 207)], [(184, 186), (214, 188), (222, 207), (180, 205)]):
        draw.polygon(pts(boot, k), fill=(28, 24, 22, 255), outline=outline)
        draw.line(pts([boot[0], boot[1]], k), fill=(96, 90, 82, 255), width=k)
        draw.line(pts([boot[3], boot[2]], k), fill=(70, 64, 58, 255), width=int(1.5 * k))

    tapered(draw, [(118, 60, 10.0), (124, 76, 12.0)], 3.4, outline, k)
    tapered(draw, [(118, 60, 10.0), (124, 76, 12.0)], 0.0, SUIT + (255,), k)
    torso = smooth_closed(TORSO, 8)
    draw.polygon(pts(torso, k), fill=outline)
    inner = [(x + (134 - x) * 0.05, y + (108 - y) * 0.04) for x, y in torso]
    draw.polygon(pts(inner, k), fill=SUIT + (255,))
    draw.polygon(pts([(140, 74), (152, 72), (156, 86), (152, 110), (150, 136), (144, 144), (138, 144)], k),
                 fill=SUIT_DARK + (255,))
    draw.line(pts([(104, 86), (110, 108), (118, 134)], k), fill=SUIT_LIGHT + (255,), width=int(3.2 * k), joint="curve")
    draw.line(pts([(110, 98), (130, 100), (146, 96)], k), fill=SUIT_DARK + (255,), width=int(1.2 * k), joint="curve")
    for strap in ([(104, 80), (150, 140)], [(150, 76), (118, 142)], [(113, 134), (152, 131)]):
        draw.line(pts(strap, k), fill=outline, width=int(5.6 * k))
        draw.line(pts(strap, k), fill=STRAP + (255,), width=int(3.8 * k))
    for cx, cy in ((131, 106), (106, 86), (148, 82), (120, 138), (152, 136)):
        draw.ellipse(pts([(cx - 2.8, cy - 2.8), (cx + 2.8, cy + 2.8)], k), fill=(196, 192, 184, 255), outline=outline)

    draw_head(draw, k)
    draw_guitar(layer, k)
    draw = ImageDraw.Draw(layer)

    outlined_limb(draw, STRUM_ARM, k)
    outlined_limb(draw, FRET_ARM, k)
    for x, y, _ in (STRUM_ARM[-1], FRET_ARM[-1]):
        draw.ellipse(pts([(x - 6.4, y - 6.4), (x + 6.4, y + 6.4)], k), fill=outline)
        draw.ellipse(pts([(x - 5.0, y - 5.0), (x + 5.0, y + 5.0)], k), fill=(40, 34, 30, 255))
        draw.arc(pts([(x - 3.8, y - 3.8), (x + 3.8, y + 3.8)], k), 190, 260, fill=(120, 110, 100, 255), width=k)
    return layer


def jet_layer(width, height, k, p0, p1, p2, seed, max_half=30.0):
    """Flamethrower jet along a quadratic curve, widening into a smoky fireball."""
    w, h = width * k, height * k
    t_path = np.linspace(0, 1, 500)
    a, b, c = (np.array(p, np.float64) for p in (p0, p1, p2))
    path = ((1 - t_path) ** 2)[:, None] * a + (2 * (1 - t_path) * t_path)[:, None] * b + (t_path ** 2)[:, None] * c
    tree = cKDTree(path * k)
    yy, xx = np.mgrid[0:h, 0:w]
    dist, idx = tree.query(np.column_stack([xx.ravel(), yy.ravel()]))
    dist = dist.reshape(h, w) / k
    t = t_path[idx].reshape(h, w)
    turb = fbm((h, w), seed, base_cells=20, octaves=5)
    half = (4.0 + max_half * t ** 0.6) * (0.75 + 0.6 * turb)
    inner = 1.0 - dist / half
    heat = np.clip(0.85 * inner + 0.45 * (1.0 - t), 0, 1)
    color = gradient_map(heat, JET_STOPS)
    alpha = smoothstep(0.0, 0.2, inner) * (1.0 - smoothstep(0.85, 1.0, t))
    smoke_zone = smoothstep(0.65, 1.0, t) * smoothstep(-0.7, 0.2, inner)
    smoke = smoke_zone * smoothstep(0.45, 0.75, fbm((h, w), seed + 1, base_cells=14, octaves=4))
    color = color * (1 - smoke[..., None]) + np.array((44, 36, 32), np.float32) * smoke[..., None]
    alpha = np.maximum(alpha, smoke * 0.8)
    bloom = np.exp(-((xx / k - a[0]) ** 2 + (yy / k - a[1]) ** 2) / 40.0)
    color = color * (1 - bloom[..., None]) + np.array((255, 252, 230), np.float32) * bloom[..., None]
    alpha = np.maximum(alpha, bloom)
    rgba = np.dstack([np.clip(color, 0, 255), np.clip(alpha, 0, 1) * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def fireball_layer(center, radius, seed):
    """Billowing fireball: hot core, turbulent orange body and a sooty rim."""
    h, w = HOOD_H * HS, HOOD_W * HS
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / HS
    dist = np.hypot(xx - center[0], yy - center[1]) / radius
    turb = fbm((h, w), seed, base_cells=10, octaves=5)
    shape = dist - 0.55 * (turb - 0.5)
    heat = np.clip(1.15 - shape, 0, 1)
    color = gradient_map(heat, JET_STOPS)
    soot = smoothstep(0.75, 1.0, shape) * smoothstep(1.25, 1.0, shape)
    color = color * (1 - 0.7 * soot[..., None]) + np.array((40, 30, 26), np.float32) * 0.7 * soot[..., None]
    alpha = smoothstep(1.25, 1.05, shape)
    rgba = np.dstack([np.clip(color, 0, 255), alpha * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def embers_layer(seed, around, spread, count):
    """Glowing sparks scattered around the flame."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (HOOD_W * HS, HOOD_H * HS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(count):
        x = around[0] + rng.normal(0, spread[0])
        y = around[1] + rng.normal(0, spread[1])
        r = rng.uniform(0.5, 1.6) * HS
        color = (255, int(rng.uniform(150, 235)), int(rng.uniform(40, 120)), 255)
        draw.ellipse([x * HS - r, y * HS - r, x * HS + r, y * HS + r], fill=color)
    return layer.filter(ImageFilter.GaussianBlur(0.3 * HS))


def canvas_field(field, origin, size):
    """Template field seen in an upright canvas that is placed rotated by 180 degrees."""
    x0, y0 = origin
    w, h = size
    return field[y0:y0 + h, x0:x0 + w][::-1, ::-1]


def hood_mural(t):
    """Upright hood mural (top = windshield) at HS samples per template pixel."""
    art = sky_layer()
    for layer in (speaker_wall_layer(), guitarist_layer()):
        art.alpha_composite(layer)
    art.alpha_composite(fireball_layer(FIREBALL, 36.0, 63))
    art.alpha_composite(jet_layer(HOOD_W, HOOD_H, HS, nozzle(), JET_CONTROL, JET_END, 61, max_half=16.0))
    art.alpha_composite(embers_layer(62, (222, 36), (30, 24), 70))

    rgb = np.asarray(art.convert("RGB"), np.float32)
    edge = canvas_field(t.edge_distance, HOOD_ORIGIN, (HOOD_W, HOOD_H))
    edge = np.asarray(Image.fromarray(edge.astype(np.float32), "F").resize(art.size, Image.BILINEAR))
    rough = fbm(edge.shape, 303, base_cells=14, octaves=4)
    burn = 1.0 - smoothstep(2.0, 11.0, edge + 7.0 * (rough - 0.5))
    rgb = rgb * (1 - burn[..., None]) + np.array((16, 12, 10), np.float32) * burn[..., None]
    grime = 0.86 + 0.14 * fbm(edge.shape, 304, base_cells=40, octaves=4)
    rgb *= grime[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def place_upright(rgb, cover, t, image, origin, size, panel):
    """Downsample an upright canvas, turn it 180 degrees and paint it onto one panel."""
    small = image.resize(size, Image.LANCZOS).transpose(Image.ROTATE_180)
    data = np.asarray(small.convert("RGBA"), np.float32)
    x0, y0 = origin
    w, h = size
    region = t.mask(panel)[y0:y0 + h, x0:x0 + w]
    a = data[..., 3] / 255.0 * region
    patch = rgb[y0:y0 + h, x0:x0 + w]
    rgb[y0:y0 + h, x0:x0 + w] = patch * (1 - a[..., None]) + data[..., :3] * a[..., None]
    cover[y0:y0 + h, x0:x0 + w] = np.maximum(cover[y0:y0 + h, x0:x0 + w], a)
    return rgb, cover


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

    def sp(points):
        return [(x * k, y * k) for x, y in points]

    d.ellipse(sp([(cx - 56, 24), (cx + 56, 130)]), fill=outline)
    d.polygon(sp([(cx - 50, 100), (cx + 50, 100), (cx + 40, 150), (cx - 40, 150)]), fill=outline)
    d.rounded_rectangle(sp([(cx - 34, 140), (cx + 34, 186)]), radius=10 * k, fill=outline)
    d.ellipse(sp([(cx - 52, 28), (cx + 52, 126)]), fill=BONE + (255,))
    d.polygon(sp([(cx - 46, 100), (cx + 46, 100), (cx + 37, 146), (cx - 37, 146)]), fill=BONE + (255,))
    d.rounded_rectangle(sp([(cx - 30, 143), (cx + 30, 182)]), radius=8 * k, fill=BONE + (255,))
    d.polygon(sp([(cx - 40, 86), (cx - 10, 94), (cx - 10, 118), (cx - 34, 114)]), fill=outline)
    d.polygon(sp([(cx + 40, 86), (cx + 10, 94), (cx + 10, 118), (cx + 34, 114)]), fill=outline)
    d.polygon(sp([(cx - 7, 124), (cx + 7, 124), (cx, 138)]), fill=outline)
    for i in range(-3, 4):
        x = cx + i * 8.5
        d.line(sp([(x, 150), (x, 176)]), fill=outline, width=int(2.2 * k))
    d.line(sp([(cx - 30, 162), (cx + 30, 162)]), fill=outline, width=int(2.2 * k))
    d.line(sp([(cx + 12, 32), (cx + 6, 48), (cx + 16, 58), (cx + 8, 74)]), fill=outline, width=int(2 * k))
    d.line(sp([(cx - 20, 36), (cx - 26, 52)]), fill=outline, width=int(1.6 * k))
    return image.resize((size[0] * S, size[1] * S), Image.LANCZOS)


def side_canvases():
    """Left and right side lettering, emblems and arch spikes in car-side view."""
    left = Image.new("RGBA", (SIDE_W * S, SIDE_H * S), (0, 0, 0, 0))
    right = left.copy()
    line1 = painted_text("WITNESS", 182, 56, seed=71, drips=7)
    line2 = painted_text("ME!", 112, 70, seed=72, drips=4)
    skull = skull_emblem().resize((100 * S, 88 * S), Image.LANCZOS)
    for canvas, x1, x2, xs in ((left, 254, 291, 486), (right, 875 - 254 - 182, 875 - 291 - 112, 875 - 486 - 100)):
        canvas.alpha_composite(line1, (int(x1 * S), int(48 * S)))
        canvas.alpha_composite(line2, (int(x2 * S), int(100 * S)))
        canvas.alpha_composite(skull, (int(xs * S), int(46 * S)))
    for canvas, mirrored in ((left, False), (right, True)):
        draw = ImageDraw.Draw(canvas)
        for center, radius, angles in (FRONT_ARCH, REAR_ARCH):
            spike_ring(draw, center, radius, angles, S, mirrored)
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


def iridescence(phase, strength):
    """Oil-slick tint that shifts hue with phase, added on top of chrome."""
    angle = 2 * np.pi * phase
    return strength * np.stack([np.cos(angle), np.cos(angle + 2.1), np.cos(angle + 4.2)], axis=-1)


def tooth_polygon(x0, x1, root, tip, tilt, chip):
    """Tooth outline from root to biting edge with rounded corners and an optional chipped corner."""
    sign = 1.0 if tip > root else -1.0
    length = abs(tip - root)
    rr = min((x1 - x0) * 0.3, length * 0.4)
    left_tip = [(x0 + tilt, tip - sign * rr), (x0 + tilt + rr * 0.3, tip - sign * rr * 0.3), (x0 + tilt + rr, tip)]
    right_tip = [(x1 + tilt - rr, tip), (x1 + tilt - rr * 0.3, tip - sign * rr * 0.3), (x1 + tilt, tip - sign * rr)]
    if chip == "left":
        left_tip = [(x0 + tilt, tip - sign * length * 0.30), (x0 + tilt + (x1 - x0) * 0.18, tip - sign * length * 0.12),
                    (x0 + tilt + (x1 - x0) * 0.36, tip)]
    elif chip == "right":
        right_tip = [(x1 + tilt - (x1 - x0) * 0.36, tip), (x1 + tilt - (x1 - x0) * 0.16, tip - sign * length * 0.14),
                     (x1 + tilt, tip - sign * length * 0.30)]
    return [(x0, root)] + left_tip + right_tip + [(x1, root)]


def chrome_grin(seed=91):
    """Upright bumper canvas: War-Boy grin with crooked, chipped teeth sprayed in chrome paint."""
    k = BK
    w, h = BUMPER_W * k, BUMPER_H * k
    rng = np.random.default_rng(seed)
    cx, half = BUMPER_W / 2, 178.0

    def top(r):
        return 10.0 - 4.0 * r ** 2

    def bottom(r):
        return 56.0 - 34.0 * r ** 2

    def bite(r):
        return top(r) + 0.58 * (bottom(r) - top(r))

    rel = np.linspace(-1, 1, 241)
    mouth_poly = [(cx + r * half, top(r)) for r in rel] + [(cx + r * half, bottom(r)) for r in rel[::-1]]
    mouth_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mouth_img).polygon(pts(mouth_poly, k), fill=255)
    mouth = np.asarray(mouth_img, np.float32) / 255.0

    ids = Image.new("I", (w, h), 0)
    id_draw = ImageDraw.Draw(ids)
    edges_img = Image.new("L", (w, h), 0)
    edge_draw = ImageDraw.Draw(edges_img)
    teeth = []
    for upper in (True, False):
        x, edges = cx, [cx]
        while True:
            r = (x - cx) / half
            width = 17.5 * (1.0 - 0.45 * r ** 2)
            if x + width > cx + half - 5:
                break
            x += width
            edges.append(x)
        spans = list(zip(edges[:-1], edges[1:]))
        spans += [(2 * cx - b, 2 * cx - a) for a, b in spans]
        for a, b in spans:
            teeth.append((upper, a, b))
    missing = {4}
    for index, (upper, a, b) in enumerate(teeth):
        if index in missing:
            continue
        r = ((a + b) / 2 - cx) / half
        gap = 0.35
        root = top(r) - 2.0 if upper else bottom(r) + 2.0
        tip = bite(r) + (-0.2 if upper else 0.2)
        tip += rng.uniform(-0.9, 0.4) * (1 if upper else -1)
        if index in (21,):
            tip = root + (tip - root) * 0.55
        chip = rng.choice(["none", "none", "none", "none", "left", "right"])
        tilt = rng.uniform(-1.1, 1.1)
        poly = tooth_polygon(a + gap, b - gap, root, tip, tilt, chip)
        id_draw.polygon(pts(poly, k), fill=index + 1)
        edge_draw.line(pts(poly + [poly[0]], k), fill=255, width=max(1, int(0.7 * k)))
        teeth[index] = (upper, a + gap, b - gap, root, tip)

    id_map = np.asarray(ids, np.int32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / k
    lookup_root = np.zeros(len(teeth) + 1, np.float32)
    lookup_tip = np.ones(len(teeth) + 1, np.float32)
    lookup_x0 = np.zeros(len(teeth) + 1, np.float32)
    lookup_x1 = np.ones(len(teeth) + 1, np.float32)
    for index, tooth in enumerate(teeth):
        if len(tooth) == 5:
            _, x0, x1, root, tip = tooth
            lookup_root[index + 1], lookup_tip[index + 1] = root, tip
            lookup_x0[index + 1], lookup_x1[index + 1] = x0, x1
    f = np.clip((yy - lookup_root[id_map]) / (lookup_tip[id_map] - lookup_root[id_map]), 0, 1)
    g = np.clip((xx - lookup_x0[id_map]) / (lookup_x1[id_map] - lookup_x0[id_map]), 0, 1)
    spray = fbm((h, w), seed + 1, base_cells=60, octaves=3)
    tooth_rgb = gradient_map(np.clip(f + 0.08 * (spray - 0.5), 0, 1), CHROME_STOPS)
    tooth_rgb *= (0.72 + 0.36 * np.clip(np.sin(np.pi * g), 0, 1) ** 0.6)[..., None]
    tooth_rgb += iridescence(f * 1.4 + xx / 60.0, 9.0)
    tooth_rgb *= (0.90 + 0.18 * spray)[..., None]
    teeth_mask = (id_map > 0).astype(np.float32)
    edges = np.asarray(edges_img, np.float32) / 255.0

    outside = ndimage.distance_transform_edt(mouth < 0.5) / k
    lip_noise = fbm((h, w), seed + 2, base_cells=30, octaves=4)
    lip_width = 5.0 + 2.6 * (lip_noise - 0.5)
    lips = ((outside > 0) & (outside < lip_width)).astype(np.float32)
    lip_f = np.clip(outside / np.maximum(lip_width, 0.5), 0, 1)
    lip_rgb = gradient_map(np.clip(0.50 - 0.36 * lip_f + 0.15 * (spray - 0.5), 0, 1), CHROME_STOPS)
    lip_rgb += iridescence(lip_f + xx / 45.0, 8.0)

    halo_d = np.maximum(outside - lip_width, 0)
    halo = 0.42 * np.exp(-halo_d / 2.6) * smoothstep(0.25, 0.75, fbm((h, w), seed + 3, base_cells=24, octaves=4))
    halo *= (outside >= lip_width)
    speck = (rng.random((h, w)) < 0.010 * np.exp(-halo_d / 4.0)) & (outside >= lip_width)
    speck = ndimage.binary_dilation(speck, iterations=1)
    halo = np.maximum(halo, speck * 0.9)

    drips_img = Image.new("L", (w, h), 0)
    dd = ImageDraw.Draw(drips_img)
    for r in rng.uniform(-0.8, 0.8, 9):
        x = cx + r * half
        y0 = bottom(r) + 2.5
        length = rng.uniform(6, 22)
        dw = rng.uniform(1.0, 1.8)
        dd.line(pts([(x, y0), (x, y0 + length)], k), fill=255, width=int(dw * k))
        dd.ellipse(pts([(x - dw * 0.8, y0 + length - dw * 0.8), (x + dw * 0.8, y0 + length + dw * 0.8)], k), fill=255)
    drips = np.asarray(drips_img, np.float32) / 255.0

    interior = np.array((14, 9, 9), np.float32) + np.array((40, 8, 6), np.float32) * \
        np.exp(-((yy - 34) / 14) ** 2)[..., None] * 0.6
    rgb = interior * mouth[..., None]
    alpha = mouth.copy()
    rgb = rgb * (1 - teeth_mask[..., None]) + tooth_rgb * teeth_mask[..., None]
    rgb = rgb * (1 - edges[..., None] * teeth_mask[..., None]) + np.array(OUTLINE, np.float32) * \
        (edges * teeth_mask)[..., None]
    silver = np.array((204, 208, 218), np.float32) + iridescence(xx / 50.0, 6.0)
    for layer, color in ((halo, silver), (drips, silver), (lips, lip_rgb)):
        rgb = rgb * (1 - layer[..., None]) + color * layer[..., None]
        alpha = np.maximum(alpha, layer)
    rgb = rgb / np.maximum(alpha, 1e-3)[..., None] * (alpha[..., None] > 0)
    rgba = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
    image = Image.fromarray(rgba, "RGBA")

    glint = ImageDraw.Draw(image)
    present = [tooth for tooth in teeth if len(tooth) == 5]
    for _ in range(7):
        _, x0, x1, root, tip = present[int(rng.integers(len(present)))]
        gx = rng.uniform(x0 + 2, x1 - 2)
        gy = root + (tip - root) * rng.uniform(0.25, 0.45)
        s = rng.uniform(1.6, 2.6)
        glint.line(pts([(gx - s, gy), (gx + s, gy)], k), fill=(255, 255, 255, 255), width=max(1, int(0.4 * k)))
        glint.line(pts([(gx, gy - s), (gx, gy + s)], k), fill=(255, 255, 255, 255), width=max(1, int(0.4 * k)))
    return image


def spike_ring(draw, center, radius, angles, k, mirrored, length=22.0, base=12.5):
    """Chrome spikes standing out of the body around a wheel arch."""
    outline = OUTLINE + (255,)
    step = np.degrees((base + 3.0) / radius)
    for deg in np.arange(angles[0], angles[1] + 0.1, step):
        a = np.radians(deg)
        radial = np.array([np.cos(a), np.sin(a)])
        tangent = np.array([-radial[1], radial[0]])
        root = np.array(center) + radial * (radius + 1.5)
        tip = root + radial * length
        left, right = root + tangent * base / 2, root - tangent * base / 2
        if mirrored:
            left, right, root, tip = (np.array([SIDE_W - p[0], p[1]]) for p in (left, right, root, tip))
        draw.polygon(pts([tuple(left), tuple(tip), tuple(right)], k), fill=outline)
        shrink = 0.80
        mid = root + (tip - root) * 0.1
        l2, r2 = mid + (left - root) * shrink, mid + (right - root) * shrink
        t2 = root + (tip - root) * 0.93
        draw.polygon(pts([tuple(l2), tuple(t2), tuple(mid)], k), fill=(236, 238, 244, 255))
        draw.polygon(pts([tuple(mid), tuple(t2), tuple(r2)], k), fill=(108, 114, 126, 255))
        base_l, base_r = root + (left - root) * 1.15, root + (right - root) * 1.15
        draw.line(pts([tuple(base_l), tuple(base_r)], k), fill=(60, 58, 56, 255), width=int(2.4 * k))


def sprayed_mirrors(rgb, t, seed):
    """Matte black mirror caps with a faint mist of chrome overspray and speckles."""
    rng = np.random.default_rng(seed)
    for panel, flip in ((my.MIRROR_L, False), (my.MIRROR_R, True)):
        mask = t.mask(panel)
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        h, w = y1 - y0 + 1, x1 - x0 + 1
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = 1.0 - xx / w if flip else xx / w
        v = yy / h
        band = np.exp(-(((u + 0.7 * v) - 0.85) / 0.13) ** 2)
        noise = fbm((h, w), seed + panel, base_cells=6, octaves=4)
        alpha = smoothstep(0.30, 0.65, band * (0.55 + 0.9 * noise)) * 0.30
        speck = rng.random((h, w)) < 0.06 * np.exp(-(((u + 0.7 * v) - 0.85) / 0.35) ** 2)
        alpha = np.maximum(alpha, speck * 0.7)
        color = gradient_map(np.clip(0.45 + 0.3 * v + 0.25 * (noise - 0.5), 0, 1), CHROME_STOPS)
        a = alpha * mask[y0:y1 + 1, x0:x1 + 1]
        patch = rgb[y0:y1 + 1, x0:x1 + 1]
        rgb[y0:y1 + 1, x0:x1 + 1] = patch * (1 - a[..., None]) + color * a[..., None]
    return rgb


def build(output):
    t = Template(my.TEMPLATE_PATH)
    shape = t.alpha.shape
    rng = np.random.default_rng(2015)
    left, right, u, v = my.side_fields(t)
    low = lowness_field(t, v)
    rgb = matte_black(t)
    cover = np.zeros(shape, np.float32)

    left_canvas, right_canvas = side_canvases()
    rgb, cover = apply_side_canvases(rgb, t, cover, left_canvas, right_canvas)
    rgb, cover = place_upright(rgb, cover, t, hood_mural(t), HOOD_ORIGIN, (HOOD_W, HOOD_H), my.HOOD)
    rgb, cover = place_upright(rgb, cover, t, chrome_grin(), BUMPER_ORIGIN, (BUMPER_W, BUMPER_H), my.FRONT_BUMPER)
    rgb, cover = place_on_template(rgb, cover, painted_text("V8", 60, 44, seed=81, drips=4, tilt=0),
                                   (my.CENTER_X, 912), 0)
    rgb, cover = place_on_template(rgb, cover, painted_text("WITNESS ME", 170, 40, seed=82, drips=6, tilt=0),
                                   (my.CENTER_X, 974), 0)
    cover *= (t.panels > 0)

    rgb = weather(rgb, t, low, left | right, rng, protect=cover, marks_count=200)
    rgb = sprayed_mirrors(rgb, t, 95)

    rivets = Image.new("RGBA", (t.width, t.height), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rivets)
    ring = t.mask(my.HOOD, my.LIFTGATE) & (t.edge_distance > 4.5) & (t.edge_distance < 6.0)
    for x, y in scatter_points(ring, 34, rng):
        draw_rivet(rd, x, y, r=2.6)
    data = np.asarray(rivets, np.float32)
    a = data[..., 3:4] / 255.0
    rgb = rgb * (1 - a) + data[..., :3] * a

    save_wrap(rgb, t, output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUTPUT)
