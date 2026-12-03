"""Rebuild the Serum Finder raster logo assets from the mark's geometry.

    python plugin/Resources/make_icons.py

Writes next to this script:
    app-icon.png        1024 px app icon (mark on a rounded #0E0F13 square)
    app-icon.ico        16/24/32/48/64/128/256 px, for Windows
    lockup-light.png    horizontal logo for light backgrounds (transparent)
    lockup-dark.png     horizontal logo for dark backgrounds (transparent)

Needs only Pillow (`pip install pillow`). The geometry matches logo-mark.svg / app-icon.svg
and the C++ drawing in plugin/Source/SFLogo.h; change all three together.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"

PLATE = (0x0E, 0x0F, 0x13, 255)
LIME = (0xC6, 0xF4, 0x32, 255)
WAVE = (0xF4, 0xF4, 0xF0, 255)
TEXT_LIGHT_BG = ((0x0E, 0x0F, 0x13, 255), (0x4A, 0x4D, 0x57, 255))  # SERUM, PRESET FINDER
TEXT_DARK_BG = ((0xF4, 0xF4, 0xF0, 255), (0xA0, 0xA3, 0xAD, 255))

SS = 4  # supersampling factor for anti-aliasing


def _cubic(p0, p1, p2, p3, steps=48):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        pts.append((
            u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
            u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1],
        ))
    return pts


# M26 50 C31 30, 37 30, 42 50 S53 70, 58 50 S67 36, 74 50  (S control points reflected)
WAVE_POINTS = (
    _cubic((26, 50), (31, 30), (37, 30), (42, 50))
    + _cubic((42, 50), (47, 70), (53, 70), (58, 50))[1:]
    + _cubic((58, 50), (63, 30), (67, 36), (74, 50))[1:]
)


def _round_line(draw, pts, width, colour):
    """Round-capped, round-joined stroke: stamp discs densely along the polyline
    (Pillow's own wide-line joints leave spikes on tight curves)."""
    r = width / 2
    step = max(0.5, r / 6)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] or pts):
        n = max(1, int(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / step))
        for i in range(n + 1):
            x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)


def draw_mark(draw, ox, oy, size):
    """The 120x120 mark scaled into a size x size square at (ox, oy)."""
    s = size / 120.0
    P = lambda x, y: (ox + x * s, oy + y * s)
    # ring: circle r=36, stroke 10
    cx, cy = P(50, 50)
    ro, ri = 41 * s, 31 * s
    draw.ellipse((cx - ro, cy - ro, cx + ro, cy + ro), fill=LIME)
    draw.ellipse((cx - ri, cy - ri, cx + ri, cy + ri), fill=(0, 0, 0, 0))
    _round_line(draw, [P(x, y) for x, y in WAVE_POINTS], 5 * s, WAVE)
    _round_line(draw, [P(77, 77), P(106, 106)], 14 * s, LIME)


def draw_plate(img, ox, oy, side, radius, mark):
    """Rounded #0E0F13 square with the mark centred on it."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((ox, oy, ox + side, oy + side), radius=radius, fill=PLATE)
    off = (side - mark) / 2
    # the ring's hole must show the plate, so draw the mark on its own layer and composite
    mark_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_mark(ImageDraw.Draw(mark_layer), ox + off, oy + off, mark)
    layer.alpha_composite(mark_layer)
    img.alpha_composite(layer)


def _downsample(img, size):
    # resample premultiplied, or transparent pixels bleed a dark fringe into the edges
    return img.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")


def app_icon(px=1024):
    big = px * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    k = big / 360.0  # design: 360 side, radius 84, mark 260
    draw_plate(img, 0, 0, big, 84 * k, 260 * k)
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
    layer = Image.new("RGBA", img.size, colour[:3] + (0,))
    layer.putalpha(mask)
    img.alpha_composite(layer)


def lockup(text_colours, scale=2.0, pad=16):
    """Horizontal lockup: plate 200 (radius 48, mark 148), gap 44, SERUM 112 / PRESET FINDER 30."""
    s = scale * SS
    title_font = ImageFont.truetype(str(FONTS / "Unbounded-ExtraBold.ttf"), round(112 * s))
    sub_font = ImageFont.truetype(str(FONTS / "Unbounded-Medium.ttf"), round(30 * s))
    title, sub = "SERUM", "PRESET FINDER"
    t_track, s_track = -0.04 * 112 * s, 0.5 * 30 * s

    title_w = title_font.getlength(title) + t_track * (len(title) - 1)
    sub_w = sub_font.getlength(sub) + s_track * (len(sub) - 1)
    plate, gap, line_gap, p = 200 * s, 44 * s, 10 * s, pad * s
    w = round(p * 2 + plate + gap + max(title_w, sub_w))
    h = round(p * 2 + plate)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_plate(img, p, p, plate, 48 * s, 148 * s)

    # centre the ink of both lines (cap top of SERUM .. baseline of PRESET FINDER) on the plate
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
