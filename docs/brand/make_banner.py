#!/usr/bin/env python3
"""ArcAngel banner: wordmark + ASCII eclipse, outlined from Intel One Mono (SIL OFL 1.1).

usage: make_banner.py FONT_DIR OUT_DIR
Writes arcangel-dark.svg and arcangel-light.svg (no fonts needed to view them).
"""
import math
import random
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONT_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
W, H = 1280, 400
RAMP = " .,:;i+*%#@"

THEMES = {
    "dark": dict(bg="#08080c", ring="#1c1c22", word="#ece6db", sub="#8d8577",
                 ramp=["#3a362f", "#5c5549", "#726958", "#9a9182", "#b1a696", "#d2cbc1", "#e2d9cb", "#f2eee6"]),
    "light": dict(bg="#f2eee6", ring="#ddd6ca", word="#0b0b0e", sub="#6b6457",
                  ramp=["#d6cfc3", "#bdb4a5", "#a0968a", "#857b6c", "#655d50", "#4a443a", "#2c2924", "#121110"]),
}


class Glyphs:
    """Glyph outlines as SVG path data in a 1-em-high, y-down box."""

    def __init__(self, path):
        self.f = TTFont(path)
        self.gs = self.f.getGlyphSet()
        self.cmap = self.f.getBestCmap()
        self.upm = self.f["head"].unitsPerEm
        self.asc = self.f["hhea"].ascent

    def path(self, ch):
        name = self.cmap[ord(ch)]
        pen = SVGPathPen(self.gs)
        # font units, y up -> y down with the baseline at the ascent
        self.gs[name].draw(TransformPen(pen, (1, 0, 0, -1, 0, self.asc)))
        return pen.getCommands(), self.gs[name].width


def eclipse_cells(cols, rows, seed=7):
    """(col, row, char, level 0-7) for an eclipse: dark disc, corona brighter on one side, a sparse star field."""
    rnd = random.Random(seed)
    cx, cy = cols * 0.58, rows * 0.5
    R = rows * 0.35
    aspect = 2.05  # a character cell is ~2x taller than wide
    out = []
    for r in range(rows):
        for c in range(cols):
            dx, dy = (c - cx) / aspect, (r - cy)
            d = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            if d < R - 0.5:
                continue  # the moon's disc: empty, the panel's black shows
            # corona: a thin ring with a short halo, lit towards the upper left and fading to nothing opposite (the arc)
            side = 0.16 + 0.84 * ((1 + math.cos(ang - math.radians(-140))) / 2) ** 2.4
            v = (math.exp(-((d - R) / 0.7) ** 2) + 0.3 * math.exp(-max(0.0, d - R) / 1.6)) * side
            # diamond-ring flare on the bright side
            fx, fy = R * math.cos(math.radians(-140)), R * math.sin(math.radians(-140))
            v += 1.1 * math.exp(-(math.hypot(dx - fx, dy - fy) / 1.1) ** 2)
            v *= 0.9 + 0.2 * rnd.random()
            if v > 0.14:
                k = min(len(RAMP) - 1, 1 + int(v * (len(RAMP) - 1)))
                out.append((c, r, RAMP[k], min(7, int(v * 7.5))))
            elif rnd.random() < 0.006:  # stars
                ch = rnd.choice("....,+*")
                out.append((c, r, ch, rnd.choice([1, 2, 3, 4]) if ch != "*" else 6))
    return out


def build(theme, g_light, g_med):
    t = THEMES[theme]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="ArcAngel">',
             f'<rect width="{W}" height="{H}" rx="18" fill="{t["bg"]}"/>',
             f'<rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="17.5" fill="none" stroke="{t["ring"]}" stroke-width="1.5"/>']
    # ASCII field, right side: each distinct glyph once in <defs>, placed with <use>
    cols, rows, cw, chh = 80, 24, 8.6, 14.6
    ox, oy = W - cols * cw - 28, (H - rows * chh) / 2
    scale = chh / g_light.upm * 0.92
    cells = eclipse_cells(cols, rows)
    defs = {}
    for _, _, ch, _ in cells:
        if ch not in defs:
            d, _ = g_light.path(ch)
            defs[ch] = f'a{len(defs)}'
            parts.append(f'<defs><path id="{defs[ch]}" d="{d}" transform="scale({scale:.5f})"/></defs>')
    by_level = {}
    for c, r, ch, lv in cells:
        by_level.setdefault(lv, []).append(f'<use xlink:href="#{defs[ch]}" x="{ox + c * cw:.1f}" y="{oy + r * chh:.1f}"/>')
    for lv in sorted(by_level):
        parts.append(f'<g fill="{t["ramp"][lv]}">' + "".join(by_level[lv]) + "</g>")
    # wordmark
    def text(g, s, x, y, size, fill, track=0.0):
        sc = size / g.upm
        xs = []
        cur = x
        for ch in s:
            d, adv = g.path(ch)
            xs.append(f'<path d="{d}" transform="translate({cur:.2f},{y - g.asc * sc:.2f}) scale({sc:.5f})"/>')
            cur += adv * sc + track
        parts.append(f'<g fill="{fill}">' + "".join(xs) + "</g>")
        return cur
    text(g_med, "ArcAngel", 76, 222, 104, t["word"], track=-6)
    text(g_light, "LOCAL INFERENCE FOR INTEL ARC", 80, 272, 17, t["sub"], track=4.2)
    parts.append("</svg>")
    return "\n".join(parts)


light = Glyphs(FONT_DIR / "IntelOneMono-Light.ttf")
med = Glyphs(FONT_DIR / "IntelOneMono-Medium.ttf")
OUT.mkdir(parents=True, exist_ok=True)
for th in THEMES:
    (OUT / f"arcangel-{th}.svg").write_text(build(th, light, med))
    print(OUT / f"arcangel-{th}.svg", (OUT / f"arcangel-{th}.svg").stat().st_size, "bytes")
