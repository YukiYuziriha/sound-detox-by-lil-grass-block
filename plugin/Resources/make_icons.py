"""Rebuild the Sound Detox raster logo assets from the Detox D geometry.

    python plugin/Resources/make_icons.py

Writes next to this script:
    app-icon.png        1024 px app icon (mark on a rounded #090D17 square)
    app-icon.ico        16/24/32/48/64/128/256 px, for Windows
    lockup-light.png    horizontal logo for light backgrounds (transparent)
    lockup-dark.png     horizontal logo for dark backgrounds (transparent)

Needs only Pillow (`pip install pillow`). The geometry matches logo-mark.svg / app-icon.svg
and the C++ drawing in plugin/Source/SFLogo.h; change all three together.
"""

from math import hypot
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"

PLATE = "#090D17"
BORDER = "#2B3A53"
OUTLINE = "#F1F5FF"
PULSE = "#FF4CA0"
TEXT_LIGHT_BG = ((9, 13, 23), (43, 58, 83))
TEXT_DARK_BG = ((241, 245, 255), (160, 163, 173))

SS = 4  # supersampling factor for anti-aliasing


D_POINTS = ((17, 13), (37, 13), (49, 25), (49, 39), (37, 51), (17, 51))
PULSE_POINTS = ((17, 33), (26, 33), (29, 24), (34, 41), (38, 33), (49, 33))


def _stroke(draw, points, width, colour, place, *, closed=False):
    """Use offset-line intersections for SVG-style miter joins and butt caps."""
    n = len(points)
    segments = n if closed else n - 1
    normals = []
    for i in range(segments):
        x, y = points[i]
        nx, ny = points[(i + 1) % n]
        dx, dy = nx - x, ny - y
        length = hypot(dx, dy)
        normals.append((-dy / length, dx / length))

    left, right = [], []
    for i, (x, y) in enumerate(points):
        ax, ay = normals[max(i - 1, 0) if not closed else i - 1]
        bx, by = normals[min(i, segments - 1)]
        r = (width / 2) / (1 + ax * bx + ay * by)
        dx, dy = (ax + bx) * r, (ay + by) * r
        left.append(place(x + dx, y + dy))
        right.append(place(x - dx, y - dy))

    for i in range(segments):
        j = (i + 1) % n
        draw.polygon((left[i], left[j], right[j], right[i]), fill=colour)


def draw_plate(img, ox, oy, side):
    """Draw app-icon.svg in a square at (ox, oy)."""
    s = side / 64
    draw = ImageDraw.Draw(img)

    def place(x, y):
        return ox + x * s, oy + y * s

    draw.rounded_rectangle((place(0, 0), place(64, 64)), radius=9 * s, fill=BORDER)
    draw.rounded_rectangle((place(2, 2), place(62, 62)), radius=7 * s, fill=PLATE)
    _stroke(draw, D_POINTS, 4, OUTLINE, place, closed=True)
    _stroke(draw, PULSE_POINTS, 3.7, PULSE, place)


def _downsample(img, size):
    # resample premultiplied, or transparent pixels bleed a dark fringe into the edges
    return img.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")


def app_icon(px=1024):
    big = px * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw_plate(img, 0, 0, big)
    return _downsample(img, (px, px))


def _tracked_text(img, x, baseline, text, font, tracking, colour):
    """Draw text with extra letter spacing, keeping the font's kerning between pairs.
    Glyphs go through a coverage mask: drawing anti-aliased text straight onto transparent
    pixels would blend its edges towards black and leave a dark fringe."""
    mask = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(mask)
    for i, ch in enumerate(text):
        dx = font.getlength(text[:i]) + tracking * i
        d.text((x + dx, baseline), ch, font=font, fill=255, anchor="ls")
    layer = Image.new("RGBA", img.size, colour + (0,))
    layer.putalpha(mask)
    img.alpha_composite(layer)


def lockup(text_colours, scale=2.0, pad=16):
    """Horizontal Sound Detox / By Lil Grass Block lockup."""
    s = scale * SS
    title_font = ImageFont.truetype(str(FONTS / "Unbounded-ExtraBold.ttf"), round(80 * s))
    sub_font = ImageFont.truetype(str(FONTS / "Unbounded-Medium.ttf"), round(30 * s))
    title, sub = "SOUND DETOX", "BY LIL GRASS BLOCK"
    t_track, s_track = -0.04 * 80 * s, 0.18 * 30 * s

    title_w = title_font.getlength(title) + t_track * (len(title) - 1)
    sub_w = sub_font.getlength(sub) + s_track * (len(sub) - 1)
    plate, gap, line_gap, p = 200 * s, 44 * s, 10 * s, pad * s
    w = round(p * 2 + plate + gap + max(title_w, sub_w))
    h = round(p * 2 + plate)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_plate(img, p, p, plate)

    # Centre the ink of both lines on the plate.
    _, t1, _, b1 = title_font.getbbox(title, anchor="ls")
    _, t2, _, b2 = sub_font.getbbox(sub, anchor="ls")
    block = (b1 - t1) + line_gap + (b2 - t2)
    top = p + plate / 2 - block / 2
    x = p + plate + gap
    _tracked_text(img, x, top - t1, title, title_font, t_track, text_colours[0])
    _tracked_text(img, x, top + (b1 - t1) + line_gap - t2, sub, sub_font, s_track, text_colours[1])
    return _downsample(img, (round(w / SS), round(h / SS)))


def main():
    icon = app_icon(1024)
    icon.save(HERE / "app-icon.png", optimize=True)
    icon.save(HERE / "app-icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    lockup(TEXT_LIGHT_BG).save(HERE / "lockup-light.png", optimize=True)
    lockup(TEXT_DARK_BG).save(HERE / "lockup-dark.png", optimize=True)
    for name in ("app-icon.png", "app-icon.ico", "lockup-light.png", "lockup-dark.png"):
        print(f"{name}: {(HERE / name).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
