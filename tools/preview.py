"""Render a wrap onto the official Model Y Standard picture for a 3/4 preview.

Each visible body part is projected from the template onto
vehicle_image.png with a thin-plate-spline fitted to hand-placed control
points, and the original white paint provides the lighting.

Usage: python3 tools/preview.py <wrap.png> <preview.png>
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

import modely_2025_base as my
from wrap_lib import Template

HERE = os.path.dirname(__file__)
VEHICLE_PATH = os.path.join(HERE, "..", "modely-2025-base", "vehicle_image.png")
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
TEMPLATE_WIDTH = 1024

# Control points for the front-left 3/4 view: (template x, y) -> (image x, y).
SIDE_POINTS = [
    ((330, 106), (198, 657)), ((322, 180), (280, 614)), ((315, 260), (368, 568)),
    ((305, 338), (455, 522)), ((273, 183), (318, 640)), ((255, 222), (336, 628)),
    ((252, 261), (380, 614)), ((229, 300), (440, 624)), ((190, 325), (463, 652)),
    ((160, 336), (472, 684)),
    ((293, 352), (463, 524)), ((158, 352), (476, 684)), ((293, 450), (553, 490)),
    ((156, 450), (553, 642)), ((292, 553), (639, 454)), ((155, 550), (630, 606)),
    ((295, 562), (642, 452)), ((152, 562), (632, 605)), ((300, 650), (690, 423)),
    ((151, 675), (720, 566)), ((178, 684), (724, 530)), ((222, 716), (738, 490)),
    ((276, 748), (762, 456)), ((302, 743), (740, 393)),
    ((311, 773), (745, 392)), ((237, 770), (768, 455)), ((230, 798), (790, 451)),
    ((217, 822), (812, 456)), ((207, 847), (830, 472)), ((209, 871), (840, 500)),
    ((330, 830), (792, 346)), ((325, 860), (825, 372)), ((300, 885), (839, 420)),
]
HOOD_POINTS = [
    ((421, 130), (197, 655)), ((600, 121), (58, 577)), ((379, 292), (452, 521)),
    ((641, 300), (222, 444)), ((511, 104), (118, 628)), ((510, 290), (330, 503)),
    ((400, 210), (325, 588)), ((622, 210), (110, 500)), ((511, 200), (225, 555)),
]
BUMPER_POINTS = [
    ((430, 90), (190, 662)), ((595, 90), (60, 582)), ((510, 89), (118, 632)),
    ((290, 82), (318, 652)), ((272, 80), (334, 690)), ((740, 82), (42, 600)),
    ((320, 24), (315, 762)), ((510, 26), (165, 716)), ((700, 24), (48, 662)),
    ((420, 28), (235, 742)), ((600, 28), (95, 692)),
]
MIRROR_POINTS = [
    ((313, 384), (499, 503)), ((372, 384), (550, 508)),
    ((340, 369), (520, 488)), ((345, 400), (525, 518)),
]
RAIL_LINE = [(462, 518), (500, 445), (540, 390), (605, 342), (665, 325), (720, 322), (770, 335)]
RAIL_TEMPLATE = [(388, 340), (395, 403), (405, 460), (412, 530), (412, 600), (406, 680), (401, 750)]

HOOD_POLY = [(58, 577), (85, 608), (130, 632), (197, 657), (325, 588), (452, 521),
             (330, 503), (222, 444), (155, 470), (100, 505), (65, 550)]
BUMPER_POLY = [(36, 560), (58, 577), (85, 608), (130, 632), (197, 657), (325, 634),
               (338, 636), (334, 700), (322, 770), (280, 760), (180, 726), (60, 680), (34, 640)]
SIDE_POLY = [(197, 657), (325, 588), (452, 521), (462, 518), (500, 445), (540, 390),
             (605, 342), (665, 325), (720, 322), (770, 335), (835, 338), (850, 440),
             (852, 515), (840, 500), (826, 474), (806, 458), (780, 456), (752, 474),
             (736, 508), (736, 542), (730, 578), (590, 640), (478, 704), (462, 700),
             (458, 668), (432, 650), (382, 642), (350, 654), (344, 700), (330, 702),
             (322, 650)]
MIRROR_POLY = [(494, 500), (505, 485), (530, 482), (552, 490), (556, 512), (545, 522), (500, 515)]
FAR_MIRROR_POINTS = [
    ((712, 384), (243, 405)), ((660, 384), (259, 389)),
    ((684, 369), (250, 384)), ((680, 399), (248, 409)),
]
EXTRA_BODY_POLYS = [
    [(428, 522), (470, 526), (516, 440), (522, 408), (500, 410), (440, 470)],
    [(698, 338), (700, 294), (816, 294), (816, 338)],
    [(216, 446), (218, 412), (258, 412), (258, 446)],
]
FAR_FENDER_POINTS = [
    ((712, 330), (222, 444)), ((705, 260), (155, 470)), ((702, 185), (100, 505)),
    ((697, 110), (58, 577)), ((730, 330), (212, 438)), ((725, 260), (147, 462)),
    ((722, 185), (92, 500)), ((715, 110), (48, 570)),
]
FAR_FENDER_POLY = [(36, 560), (58, 577), (65, 550), (100, 505), (155, 470), (222, 444),
                   (214, 436), (150, 460), (90, 498), (50, 545)]
FAR_MIRROR_POLY = [(238, 402), (244, 384), (256, 380), (264, 390), (258, 410), (246, 414)]


def fill_transparent(wrap_rgba):
    """Extend every panel's color into the transparent gaps around it."""
    alpha = wrap_rgba[..., 3]
    _, (iy, ix) = ndimage.distance_transform_edt(alpha < 128, return_indices=True)
    return wrap_rgba[iy, ix, :3].astype(np.float32)


def polygon_mask(points, shape):
    image = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(image).polygon(points, fill=255)
    return np.asarray(image) > 0


def polyline_mask(points, shape, width):
    image = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(image).line(points, fill=255, width=width, joint="curve")
    return np.asarray(image) > 0


def densify(src, dst, steps=8):
    """Add interpolated correspondences along a polyline pair."""
    src_out, dst_out = [], []
    for i in range(len(src) - 1):
        for k in range(steps):
            f = k / steps
            src_out.append(tuple(np.add(src[i], np.subtract(src[i + 1], src[i]) * f)))
            dst_out.append(tuple(np.add(dst[i], np.subtract(dst[i + 1], dst[i]) * f)))
    src_out.append(src[-1])
    dst_out.append(dst[-1])
    return list(zip(src_out, dst_out))


def sample(texture, tx, ty):
    """Bilinear lookup of texture at template coordinates."""
    coords = [np.clip(ty, 0, texture.shape[0] - 1), np.clip(tx, 0, texture.shape[1] - 1)]
    return np.stack([ndimage.map_coordinates(texture[..., c], coords, order=1)
                     for c in range(3)], axis=-1)


def project(points, mask, texture, smoothing=1.0):
    """Fit image->template thin-plate spline on the points and sample the wrap."""
    template_pts = np.array([p[0] for p in points], np.float64)
    image_pts = np.array([p[1] for p in points], np.float64)
    spline = RBFInterpolator(image_pts, template_pts, kernel="thin_plate_spline", smoothing=smoothing)
    ys, xs = np.nonzero(mask)
    mapped = spline(np.column_stack([xs, ys]).astype(np.float64))
    return ys, xs, sample(texture, mapped[:, 0], mapped[:, 1])


def render_left(wrap_rgba, vehicle_rgb):
    """Project the wrap onto the front-left 3/4 picture."""
    texture = fill_transparent(wrap_rgba)
    shape = vehicle_rgb.shape[:2]
    lum = vehicle_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    paint = (lum > 46) & (np.arange(shape[0])[:, None] < 775)

    colored = np.zeros(shape + (3,), np.float32)
    claimed = np.zeros(shape, bool)
    rail_points = densify(RAIL_TEMPLATE, RAIL_LINE)
    parts = [
        (FAR_MIRROR_POINTS, polygon_mask(FAR_MIRROR_POLY, shape)),
        (MIRROR_POINTS, polygon_mask(MIRROR_POLY, shape)),
        (rail_points, polyline_mask(RAIL_LINE, shape, 9)),
        (HOOD_POINTS, polygon_mask(HOOD_POLY, shape)),
        (BUMPER_POINTS, polygon_mask(BUMPER_POLY, shape)),
        (FAR_FENDER_POINTS, polygon_mask(FAR_FENDER_POLY, shape)),
        (SIDE_POINTS, polygon_mask(SIDE_POLY, shape)),
    ]
    body = np.zeros(shape, bool)
    for _, region in parts:
        body |= region
    for poly in EXTRA_BODY_POLYS:
        body |= polygon_mask(poly, shape)
    body = ndimage.binary_dilation(body, iterations=3)
    paint &= body
    for points, region in parts:
        mask = region & paint & ~claimed
        if not mask.any():
            continue
        ys, xs, rgb = project(points, mask, texture)
        colored[ys, xs] = rgb
        claimed |= mask

    leftover = paint & ~claimed
    if leftover.any() and claimed.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~claimed, return_indices=True)
        colored[leftover] = colored[iy[leftover], ix[leftover]]

    base_level = 205.0
    shade = np.clip(lum / base_level, 0.0, 1.0)[..., None]
    highlight = np.clip((lum - 212.0) / 40.0, 0.0, 1.0)[..., None]
    lit = colored * shade + (255.0 - colored * shade) * highlight * 0.45
    weight = np.clip((lum - 36.0) / 22.0, 0.0, 1.0)
    weight = np.where(ndimage.binary_dilation(paint, iterations=1) & body, weight, 0.0)[..., None]
    out = vehicle_rgb.astype(np.float32) * (1 - weight) + lit * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def render_views(wrap_path):
    """Front-left and front-right 3/4 previews as PIL images."""
    wrap = np.asarray(Image.open(wrap_path).convert("RGBA"))
    vehicle = np.asarray(Image.open(VEHICLE_PATH).convert("RGB"))
    left = render_left(wrap, vehicle)
    right = render_left(wrap[:, ::-1], vehicle)[:, ::-1]
    return Image.fromarray(left), Image.fromarray(right)


def rear_card(wrap_path, scale=1.55):
    """Flat rear view: liftgate and rear bumper with dark glass and a light bar."""
    wrap = np.asarray(Image.open(wrap_path).convert("RGBA"))
    texture = fill_transparent(wrap)
    rear_parts = Template(my.TEMPLATE_PATH).mask(my.LIFTGATE, my.REAR_BUMPER)
    x0, y0, x1, y1 = 330, 760, 700, 1022
    alpha = np.where(rear_parts, wrap[..., 3], 0)[y0:y1, x0:x1].astype(np.float32) / 255.0
    rgb = texture[y0:y1, x0:x1].copy()
    height, width = alpha.shape

    glass = np.zeros_like(alpha, bool)
    bar = np.zeros_like(alpha, bool)
    for row in range(0, 125):
        cols = np.nonzero(alpha[row] > 0.5)[0]
        if len(cols) < 2:
            continue
        gaps = np.nonzero(np.diff(cols) > 1)[0]
        if len(gaps):
            left_edge, right_edge = cols[gaps[0]], cols[gaps[-1] + 1]
            glass[row, left_edge + 1:right_edge] = True
    glass_rows = np.nonzero(glass.any(axis=1))[0]
    if len(glass_rows):
        bar_row = glass_rows.max() + 3
        bar[bar_row:bar_row + 4, :] = True

    yy = np.linspace(0, 1, height)[:, None]
    light = (1.06 - 0.22 * yy)[..., None]
    rgb = rgb * light
    glass_rgb = np.array([24, 27, 33], np.float32) + 22 * (1 - yy[..., None])
    rgb = np.where(glass[..., None], glass_rgb, rgb)
    alpha = np.where(glass, 1.0, alpha)
    rgb = np.where(bar[..., None] & (alpha[..., None] > 0.5), np.array([210, 24, 40], np.float32), rgb)

    background = np.array([18, 18, 20], np.float32)
    out = background * (1 - alpha[..., None]) + rgb * alpha[..., None]
    image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)


def front_card(wrap_path, scale=1.5):
    """Flat front view: hood and front bumper turned upright as seen from in front of the car."""
    wrap = np.asarray(Image.open(wrap_path).convert("RGBA"))
    texture = fill_transparent(wrap)
    front_parts = Template(my.TEMPLATE_PATH).mask(my.HOOD, my.FRONT_BUMPER)
    x0, y0, x1, y1 = 258, 0, 766, 312
    alpha = np.where(front_parts, wrap[..., 3], 0)[y0:y1, x0:x1].astype(np.float32) / 255.0
    rgb = texture[y0:y1, x0:x1].astype(np.float32)
    rgb, alpha = rgb[::-1, ::-1], alpha[::-1, ::-1]
    height, width = alpha.shape
    yy = np.linspace(0, 1, height)[:, None]
    rgb = rgb * (0.90 + 0.14 * yy)[..., None]
    background = np.array([18, 18, 20], np.float32)
    out = background * (1 - alpha[..., None]) + rgb * alpha[..., None]
    image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)


def build_sheet(wrap_path, output_path, title=None):
    left, right = render_views(wrap_path)
    crop = (20, 250, 880, 800)
    left, right = left.crop(crop), right.crop(crop)
    rear = rear_card(wrap_path)
    front = front_card(wrap_path)
    pad, label_h = 24, 40
    header = 70 if title else 0
    width = left.width * 2 + pad * 3
    bottom_h = max(front.height, rear.height)
    height = header + label_h + left.height + pad + label_h + bottom_h + pad * 2
    sheet = Image.new("RGB", (width, height), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(FONT_PATH, 26)
    if title:
        draw.text((pad, 20), title, font=ImageFont.truetype(FONT_PATH, 38), fill=(240, 240, 240))
    top = header
    draw.text((pad, top + 6), "左前方", font=label_font, fill=(170, 170, 175))
    draw.text((left.width + pad * 2, top + 6), "右前方", font=label_font, fill=(170, 170, 175))
    sheet.paste(left, (pad, top + label_h))
    sheet.paste(right, (left.width + pad * 2, top + label_h))
    row_top = top + label_h + left.height + pad
    half = width // 2
    front_x = (half - front.width) // 2
    rear_x = half + (half - rear.width) // 2
    draw.text((front_x, row_top + 6), "车头（引擎盖 + 前保险杠，站在车前看）", font=label_font, fill=(170, 170, 175))
    draw.text((rear_x, row_top + 6), "车尾（尾门 + 后保险杠，平面示意）", font=label_font, fill=(170, 170, 175))
    sheet.paste(front, (front_x, row_top + label_h))
    sheet.paste(rear, (rear_x, row_top + label_h))
    sheet.save(output_path, optimize=True)
    print(f"{output_path}: {sheet.size[0]}x{sheet.size[1]}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    build_sheet(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
