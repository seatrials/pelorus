"""The chart: a north-up raster with depth tints and symbols, plus its printed labels as numbers.

The boat's position is never on it. The departure and the destination are.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .marks import BUOYS, KINDS, LIGHTS, rhythm
from .world import MAX_MARKS, SAFE_DEPTH

LAND, SHOAL, SHALLOW, DEEP = (238, 214, 140), (115, 175, 220), (190, 220, 240), (252, 252, 250)
SHALLOW_DEPTH = 6.0
MAGENTA, INK = (190, 30, 140), (30, 30, 35)

# Columns of the label table (`mark_table`), one row per mark, zeros for an empty row.
MARK_FIELDS = (("charted", "x", "y") + tuple(f"is_{k}" for k in KINDS)
               + ("height", "top_r", "top_g", "top_b", "bottom_r", "bottom_g", "bottom_b",
                  "flashes", "period", "quick", "fixed", "composite", "light_r", "light_g", "light_b", "range"))


def mark_table(world):
    """The printed labels. x and y are fractions of the chart, height is above water in units of 10 m,
    colours are 0-1, flashes is in units of 3, period of 15 s and the nominal range of 10 nautical miles."""
    table = np.zeros((MAX_MARKS, len(MARK_FIELDS)), np.float32)
    for row, m in zip(table, world.marks):
        period, flashes = rhythm(m.code, m.period)
        lit = bool(m.code)
        row[:] = ([1, m.x / world.size, m.y / world.size] + [m.kind == k for k in KINDS]
                  + [m.top / 10] + [c / 255 for c in m.bands[0] + m.bands[-1]]
                  + [len(flashes) / 3, period / 15 if lit else 0, "Q" in m.code, m.code == "F", "+" in m.code]
                  + ([c / 255 for c in LIGHTS[m.colour]] + [m.range / 10] if lit else [0, 0, 0, 0]))
    return table


def tints(world, px):
    """Depth and land tints alone, [px, px, 3], row 0 = north. The least depth in a pixel wins."""
    h = world.shoalest(px)[::-1]
    out = np.empty((px, px, 3), np.uint8)
    out[:] = DEEP
    out[h > -SHALLOW_DEPTH] = SHALLOW
    out[h > -SAFE_DEPTH] = SHOAL
    out[h > 0] = LAND
    return out


def draw_chart(world, passage, px=128, show_start=True):
    """The agent's chart, [px, px, 3] uint8."""
    im = Image.fromarray(tints(world, px))
    d = ImageDraw.Draw(im)
    k = px / world.size
    for m in world.marks:
        x, y = int(m.x * k), px - 1 - int(m.y * k)
        if m.kind == "light":
            d.rectangle([x - 2, y - 2, x + 2, y + 2], fill=MAGENTA)
        elif m.kind == "tower":
            d.rectangle([x - 2, y - 2, x + 2, y + 2], fill=INK)
        if m.kind == "summit":
            d.line([x - 1, y, x + 1, y], fill=INK)
            d.line([x, y - 1, x, y + 1], fill=INK)
            continue
        for dy in (-1, 0, 1):
            d.line([x - 1, y + dy, x + 1, y + dy], fill=m.bands[(dy + 1) * len(m.bands) // 3])
    r = max(2, px // 42)
    if show_start:
        x, y = passage.start[0] * k, px - passage.start[1] * k
        d.ellipse([x - r, y - r, x + r, y + r], outline=MAGENTA)
    x, y = passage.goal[0] * k, px - passage.goal[1] * k
    d.line([x - r, y - r, x + r, y + r], fill=MAGENTA)
    d.line([x - r, y + r, x + r, y - r], fill=MAGENTA)
    return np.asarray(im)


def draw_large(world, passage, px=720, show_start=True, arrival=100.0):
    """The same chart for people: smooth coast, names, light characteristics, compass rose, scale."""
    c = (np.arange(px) + 0.5) * world.size / px
    x, y = np.meshgrid(c, c[::-1])
    h = world.height_at(x, y)
    a = np.empty((px, px, 3), np.uint8)
    a[:] = DEEP
    a[h > -SHALLOW_DEPTH] = SHALLOW
    a[h > -SAFE_DEPTH] = SHOAL
    a[h > 0] = LAND
    land = h > 0
    edge = land & ~(np.roll(land, 1, 0) & np.roll(land, -1, 0) & np.roll(land, 1, 1) & np.roll(land, -1, 1))
    a[edge] = INK
    im = Image.fromarray(a)
    d, k = ImageDraw.Draw(im), px / world.size
    font = ImageFont.load_default(max(10, px // 58))
    for m in world.marks:
        x, y = m.x * k, px - m.y * k
        s = px / 130
        if m.kind == "summit":
            d.polygon([(x, y - 0.9 * s), (x - 0.8 * s, y + 0.6 * s), (x + 0.8 * s, y + 0.6 * s)], fill=INK)
            d.text((x + 1.5 * s, y - 1.2 * s), m.name, fill=INK, font=font)
            continue
        if m.kind == "light":
            d.ellipse([x - 1.7 * s, y - 1.7 * s, x + 1.7 * s, y + 1.7 * s], fill=MAGENTA)
        n = len(m.bands)
        for b, colour in enumerate(m.bands):
            d.rectangle([x - 0.7 * s, y - s + 2 * s * b / n, x + 0.7 * s, y - s + 2 * s * (b + 1) / n], fill=colour)
        d.rectangle([x - 0.7 * s, y - s, x + 0.7 * s, y + s], outline=INK)
        name = m.name.replace(" light buoy", "").replace(" Sector Light", "")
        name = name[-4:].strip() if m.kind in BUOYS and world.name == "gulf_islands" else name
        text = f"{name}\n{m.characteristic()}" + (f" {m.top:.0f}m" if m.kind == "light" else "") if m.code else name
        right = x > 0.85 * px
        d.multiline_text((x - 2.2 * s if right else x + 2.2 * s, y - 1.5 * s), text, anchor="ra" if right else "la", fill=INK, font=font, spacing=1,
                         stroke_width=1, stroke_fill=DEEP)
    if show_start:
        x, y, r = passage.start[0] * k, px - passage.start[1] * k, px / 90
        d.ellipse([x - r, y - r, x + r, y + r], outline=MAGENTA, width=2)
        d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=MAGENTA)
    x, y, r = passage.goal[0] * k, px - passage.goal[1] * k, arrival * k
    d.ellipse([x - r, y - r, x + r, y + r], outline=MAGENTA, width=2)
    d.line([x - r / 2, y - r / 2, x + r / 2, y + r / 2], fill=MAGENTA, width=2)
    d.line([x - r / 2, y + r / 2, x + r / 2, y - r / 2], fill=MAGENTA, width=2)
    _rose(d, px * 0.9, px * 0.1, px * 0.07, world.variation, font)
    bar = 500 * k
    d.line([px * 0.03, px * 0.97, px * 0.03 + bar, px * 0.97], fill=INK, width=3)
    d.text((px * 0.03, px * 0.97 - px // 40), "500 m", fill=INK, font=font)
    return im


def _rose(d, x, y, r, variation, font):
    d.ellipse([x - r, y - r, x + r, y + r], outline=MAGENTA)
    for deg in range(0, 360, 10):
        a = np.radians(deg) + variation
        q = r * (0.82 if deg % 30 == 0 else 0.91)
        d.line([x + q * np.sin(a), y - q * np.cos(a), x + r * np.sin(a), y - r * np.cos(a)], fill=MAGENTA)
    d.line([x, y + 0.6 * r, x, y - 0.6 * r], fill=INK)
    d.text((x - r * 0.08, y - 0.82 * r), "N", fill=INK, font=font)
    d.line([x, y, x + 0.8 * r * np.sin(variation), y - 0.8 * r * np.cos(variation)], fill=MAGENTA, width=2)
    side = "E" if variation >= 0 else "W"
    d.text((x - 0.8 * r, y + 1.05 * r), f"Var {abs(np.degrees(variation)):.0f}°{side}", fill=MAGENTA, font=font)
