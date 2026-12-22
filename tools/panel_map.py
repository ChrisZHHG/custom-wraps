"""Build a calibration wrap that colors and labels every panel of a template.

Usage: python3 tools/panel_map.py <template.png> <output.png>
"""
import colorsys
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MIN_PANEL_PIXELS = 300
MAX_BYTES = 1_000_000


def find_panels(template_rgba):
    """Label each enclosed white region of the template as one panel."""
    alpha = template_rgba[..., 3]
    rgb = template_rgba[..., :3].astype(int)
    white = (alpha > 200) & (rgb.min(axis=-1) > 200)
    labels, count = ndimage.label(white)
    sizes = ndimage.sum(white, labels, range(1, count + 1))
    panels = [i + 1 for i, s in enumerate(sizes) if s > MIN_PANEL_PIXELS]
    return labels, panels


def panel_order_key(labels, panel_id):
    """Sort panels top-to-bottom, then left-to-right, by centroid."""
    ys, xs = np.nonzero(labels == panel_id)
    return (round(ys.mean() / 60), xs.mean())


def distinct_color(index, total):
    """Spread hues evenly and alternate lightness so neighbors differ."""
    hue = (index * 0.618034) % 1.0
    light = 0.55 if index % 2 == 0 else 0.42
    r, g, b = colorsys.hls_to_rgb(hue, light, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def label_spot(mask):
    """Pick the pixel deepest inside the panel so the label stays on it."""
    depth = ndimage.distance_transform_edt(mask)
    y, x = np.unravel_index(np.argmax(depth), depth.shape)
    return int(x), int(y), float(depth[y, x])


def draw_label(draw, x, y, radius, text):
    """Draw an up-arrow and the panel number centered on (x, y)."""
    size = int(max(10, min(48, radius * 1.1)))
    font = ImageFont.truetype(FONT_PATH, size)
    arrow_h = size
    arrow_w = size * 0.6
    tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = tx1 - tx0, ty1 - ty0
    total_w = arrow_w + size * 0.2 + text_w
    left = x - total_w / 2
    top = y - arrow_h / 2
    draw.polygon(
        [
            (left + arrow_w / 2, top),
            (left, top + arrow_h * 0.5),
            (left + arrow_w * 0.32, top + arrow_h * 0.5),
            (left + arrow_w * 0.32, top + arrow_h),
            (left + arrow_w * 0.68, top + arrow_h),
            (left + arrow_w * 0.68, top + arrow_h * 0.5),
            (left + arrow_w, top + arrow_h * 0.5),
        ],
        fill="white",
        outline="black",
    )
    text_x = left + arrow_w + size * 0.2 - tx0
    text_y = y - text_h / 2 - ty0
    draw.text((text_x, text_y), text, font=font, fill="white",
              stroke_width=max(1, size // 12), stroke_fill="black")


def build(template_path, output_path):
    template = np.array(Image.open(template_path).convert("RGBA"))
    labels, panels = find_panels(template)
    panels.sort(key=lambda p: panel_order_key(labels, p))

    canvas = np.zeros_like(template)
    canvas[..., 3] = template[..., 3]
    for index, panel_id in enumerate(panels):
        grown = ndimage.binary_dilation(labels == panel_id, iterations=4)
        canvas[grown & (template[..., 3] > 0), :3] = distinct_color(index, len(panels))

    image = Image.fromarray(canvas, "RGBA")
    draw = ImageDraw.Draw(image)
    for index, panel_id in enumerate(panels):
        x, y, radius = label_spot(labels == panel_id)
        draw_label(draw, x, y, radius, str(index + 1))

    image.putalpha(Image.fromarray(template[..., 3]))
    image.save(output_path, optimize=True)
    size = os.path.getsize(output_path)
    print(f"{output_path}: {image.size[0]}x{image.size[1]}, {len(panels)} panels, {size} bytes")
    if size > MAX_BYTES:
        sys.exit("output exceeds 1 MB limit")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2])
