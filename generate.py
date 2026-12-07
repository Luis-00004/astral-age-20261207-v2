#!/usr/bin/env python3
"""The Signal Keeper — Astral Age Sprint entry generator.

Renders a 45 s vertical (1080x1920) 80s New Age space-magic fantasy video,
procedurally, with numpy + PIL, synthesizes a synth-pad soundtrack, and muxes
both into video.mp4 with ffmpeg. All visuals and audio are original, made by
this program; nothing borrowed.

Deterministic: every random source is seeded, so re-running reproduces the
same video byte-for-byte (modulo ffmpeg build nondeterminism in the last bits).
"""
import argparse
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

W, H = 1080, 1920
FPS = 24
NSHOTS = 8
OVERSCAN = 120  # background canvas overscan for slow pan (px each side)


def lerp_color(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def make_lut(stops):
    """stops: list of (pos 0..1, (r,g,b)). Returns (256,3) uint8 LUT."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        placed = False
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if p0 <= t <= p1:
                f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                lut[i] = lerp_color(c0, c1, f)
                placed = True
                break
        if not placed:
            lut[i] = stops[-1][1]
    return lut


def plasma_field(w, h, seed, scale=1.0):
    """Smooth nebula field in [0,1], (h,w) float32."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gw, gh = 24, 42
    grid = rng.random((gh, gw)).astype(np.float32)
    noise = np.array(
        Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    v = (
        np.sin(xx * 0.004 * scale + yy * 0.002)
        + np.sin(yy * 0.006 * scale - xx * 0.003 + 1.3)
        + 0.6 * np.sin((xx + yy) * 0.0025 * scale + 2.1)
        + 0.8 * noise
    )
    v = (v - v.min()) / (v.max() - v.min())
    return v


def apply_vignette(arr, strength=0.32):
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    f = 1.0 - strength * np.clip((r - 0.55) / 0.45, 0, 1) ** 2
    return (arr.astype(np.float32) * f[..., None]).astype(np.uint8)


def make_bg(seed, stops, scale, n_stars, star_seed, band=None):
    """Nebula background canvas, (W+OVERSCAN) x (H+OVERSCAN) RGB."""
    cw, ch = W + OVERSCAN, H + OVERSCAN
    v = plasma_field(cw, ch, seed, scale)
    lut = make_lut(stops)
    arr = lut[(v * 255).astype(np.uint8)]
    if band is not None:
        # soft horizontal glow band: (y_center, thickness, color, strength)
        y0, thick, color, strength = band
        yy = np.arange(ch, dtype=np.float32)[:, None]
        g = np.exp(-((yy - y0) ** 2) / (2 * thick * thick)) * strength
        arr = np.clip(arr.astype(np.float32) + g[:, :, None] * np.array(color, dtype=np.float32)[None, None, :], 0, 255).astype(np.uint8)
    arr = apply_vignette(arr)
    img = Image.fromarray(arr, "RGB")
    rng = np.random.default_rng(star_seed)
    d = ImageDraw.Draw(img)
    for _ in range(n_stars):
        x = rng.uniform(0, cw)
        y = rng.uniform(0, ch)
        r = rng.uniform(0.6, 2.2)
        b = rng.uniform(0.4, 1.0)
        if rng.random() < 0.7:
            c = (int(255 * b), int(240 * b), int(255 * b))
        else:
            c = (int(180 * b), int(240 * b), int(255 * b))
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    return img


def glow_sprite(size, color, peak=210):
    """Soft radial glow, RGBA, square."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = size / 2
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    a = np.clip(1 - r, 0, 1) ** 2.2
    alpha = (a * peak).astype(np.uint8)
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:] = color
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def chrome_fill(w, h):
    """Brushed chrome vertical gradient with a diagonal highlight, RGB array."""
    stops = [
        (0.0, (232, 238, 246)),
        (0.35, (168, 178, 192)),
        (0.55, (96, 106, 122)),
        (0.75, (190, 200, 214)),
        (1.0, (60, 68, 84)),
    ]
    lut = make_lut(stops)
    y = np.linspace(0, 1, h)
    grad = lut[(y * 255).astype(np.uint8)]
    arr = np.tile(grad[:, None, :], (1, w, 1)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = np.exp(-((xx - 0.45 * w - yy * 0.35) ** 2) / (2 * (w * 0.10) ** 2))
    arr += diag[..., None] * 55
    return np.clip(arr, 0, 255).astype(np.uint8)


def chrome_shape(mask):
    """mask: L image. Returns RGBA chrome clipped to the mask."""
    grad = Image.fromarray(chrome_fill(mask.width, mask.height))
    out = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    return out


def scale_poly(points, center, factor):
    cx, cy = center
    return [(cx + (x - cx) * factor, cy + (y - cy) * factor) for (x, y) in points]


def sigil_sprite(size, color=(140, 240, 255), ring_w=8):
    """Glowing rune sigil: outer ring, inner ring, hexagram, compass dots."""
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = s // 2
    R = s // 2 - 14
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=color + (255,), width=ring_w)
    r2 = int(R * 0.62)
    d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=color + (220,), width=max(3, ring_w // 2))
    for angles in ((-90, 30, 150), (90, 210, 330)):
        pts = [
            (cx + r2 * math.cos(math.radians(a)), cy + r2 * math.sin(math.radians(a)))
            for a in angles
        ]
        d.polygon(pts, outline=color + (255,), width=max(3, ring_w // 2))
    for k in range(8):
        a = math.radians(k * 45)
        x = cx + R * math.cos(a)
        y = cy + R * math.sin(a)
        rr = max(4, ring_w)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=color + (255,))
    glow = img.filter(ImageFilter.GaussianBlur(radius=max(6, size // 28)))
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out = Image.alpha_composite(out, glow)
    out = Image.alpha_composite(out, img)
    return out


def traveller_sprite(chest_sigil=False):
    """Hooded traveller silhouette, 520x1000 RGBA. Same figure in shots 1,4,7,8."""
    W0, H0 = 520, 1000
    img = Image.new("RGBA", (W0, H0), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cloak = [
        (175, 210), (345, 210), (375, 430), (400, 720), (435, 955),
        (330, 975), (260, 958), (190, 975), (85, 955), (120, 720), (145, 430),
    ]
    d.polygon(scale_poly(cloak, (260, 600), 1.045), fill=(40, 220, 255, 255))
    d.polygon(cloak, fill=(14, 10, 38, 255))
    d.polygon(cloak, outline=(70, 230, 255, 255), width=3)
    d.polygon([(150, 470), (370, 470), (380, 510), (140, 510)], fill=(150, 70, 190, 255))
    d.ellipse([168, 25, 352, 215], fill=(14, 10, 38, 255))
    d.ellipse([168, 25, 352, 215], outline=(70, 230, 255, 255), width=3)
    d.ellipse([208, 85, 312, 195], fill=(2, 2, 8, 255))
    for ex in (242, 278):
        g = glow_sprite(46, (90, 235, 255), peak=200)
        img.paste(g, (ex - 23, 118), g)
        d.ellipse([ex - 5, 128, ex + 5, 138], fill=(200, 250, 255, 255))
    d.line([(398, 300), (432, 905)], fill=(58, 48, 86, 255), width=11)
    g = glow_sprite(150, (120, 200, 255), peak=210)
    img.paste(g, (412 - 75, 265 - 75), g)
    d.ellipse([392, 245, 432, 285], fill=(225, 245, 255, 255))
    if chest_sigil:
        sg = sigil_sprite(120, (140, 240, 255), ring_w=6)
        img.paste(sg, (200, 300), sg)
    return img


def chrome_arch_sprite(size=820):
    """Chrome halo ring, RGBA."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(mask)
    dm.ellipse([10, 10, size - 10, size - 10], fill=255)
    dm.ellipse([150, 150, size - 150, size - 150], fill=0)
    img = Image.alpha_composite(img, chrome_shape(mask))
    edge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    de = ImageDraw.Draw(edge)
    de.ellipse([10, 10, size - 10, size - 10], outline=(255, 255, 255, 200), width=5)
    de.ellipse([150, 150, size - 150, size - 150], outline=(255, 255, 255, 160), width=4)
    img = Image.alpha_composite(img, edge.filter(ImageFilter.GaussianBlur(2)))
    return img


def chrome_obelisk_sprite(w=300, h=1150):
    """Tapered chrome monolith, RGBA."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mask = Image.new("L", (w, h), 0)
    dm = ImageDraw.Draw(mask)
    dm.polygon([(50, 0), (w - 50, 0), (w - 10, h), (10, h)], fill=255)
    img = Image.alpha_composite(img, chrome_shape(mask))
    edge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    de = ImageDraw.Draw(edge)
    de.polygon([(50, 0), (w - 50, 0), (w - 10, h), (10, h)], outline=(255, 255, 255, 190))
    img = Image.alpha_composite(img, edge.filter(ImageFilter.GaussianBlur(2)))
    return img


def star_flare_sprite(size=420):
    """Bright 4-point star with halo, RGBA."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    g = glow_sprite(size, (200, 240, 255), peak=200)
    img = Image.alpha_composite(img, g)
    d = ImageDraw.Draw(img)
    c = size // 2
    d.polygon([(c, 8), (c + 15, c), (c, size - 8), (c - 15, c)], fill=(240, 250, 255, 230))
    d.polygon([(8, c), (c, c - 15), (size - 8, c), (c, c + 15)], fill=(240, 250, 255, 230))
    d.ellipse([c - 26, c - 26, c + 26, c + 26], fill=(255, 255, 255, 255))
    return img


def beam_sprite(w=220, h=1200):
    """Soft vertical light beam, alpha fading top->bottom, RGBA."""
    yy = np.linspace(0, 1, h)[:, None]
    a = ((1 - yy) ** 1.6 * 90).astype(np.uint8)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0] = 190
    arr[..., 1] = 235
    arr[..., 2] = 255
    arr[..., 3] = np.tile(a, (1, w))
    # soften horizontal edges
    xx = np.linspace(-1, 1, w)[None, :]
    edge = np.clip(1 - np.abs(xx) ** 2, 0, 1)
    arr[..., 3] = (arr[..., 3].astype(np.float32) * edge).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


# ---------------------------------------------------------------------------
# Star-map score: ONE seed drives visual + audio.
# The synth pad melody IS the star map: 16 notes, one per star. The traveller
# walks the map in melody order — each step lands on a star/note. Note 0 and
# note 15 are the same star: the home star. The same build_score() output
# feeds both the video (star positions, traveller path, pulse timing) and the
# audio (note times + pitches). Mola's angle is "one-take"; ours is this.
# ---------------------------------------------------------------------------
SEED = 7
PENTA = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1318.51]
NOTE_DT = 45.0 / 16  # 2.8125 s per note
HOME_STAR = (620.0, 1050.0)

PALETTES = [
    [(0, (6, 4, 20)), (0.4, (30, 12, 66)), (0.65, (88, 30, 118)), (0.85, (170, 70, 150)), (1, (240, 150, 200))],
    [(0, (4, 10, 18)), (0.4, (10, 40, 66)), (0.65, (16, 90, 110)), (0.85, (40, 160, 170)), (1, (150, 230, 230))],
    [(0, (5, 5, 22)), (0.4, (22, 18, 70)), (0.65, (50, 40, 120)), (0.85, (100, 80, 180)), (1, (190, 160, 255))],
    [(0, (10, 4, 24)), (0.4, (48, 14, 80)), (0.65, (120, 40, 120)), (0.85, (190, 80, 150)), (1, (255, 170, 210))],
    [(0, (4, 12, 20)), (0.4, (10, 48, 80)), (0.65, (20, 110, 130)), (0.85, (60, 190, 200)), (1, (180, 245, 245))],
    [(0, (8, 4, 26)), (0.4, (40, 16, 90)), (0.65, (100, 40, 140)), (0.85, (180, 80, 170)), (1, (250, 170, 220))],
    [(0, (3, 3, 14)), (0.4, (14, 12, 44)), (0.65, (40, 30, 90)), (0.85, (90, 70, 150)), (1, (200, 180, 255))],
    [(0, (8, 4, 24)), (0.4, (36, 14, 72)), (0.65, (96, 34, 124)), (0.85, (180, 80, 160)), (1, (250, 170, 210))],
]


def build_score(seed=SEED):
    """16 notes; each is a star. Note 0 and note 15 are the home star."""
    rng = np.random.default_rng(seed)
    placed = [HOME_STAR]
    for _ in range(14):
        for _attempt in range(200):
            x = float(rng.uniform(300, 780))
            y = float(rng.uniform(1150, 1850))
            if all((x - px) ** 2 + (y - py) ** 2 > 180 ** 2 for (px, py) in placed):
                placed.append((x, y))
                break
        else:
            placed.append((float(rng.uniform(300, 780)), float(rng.uniform(1150, 1850))))
    star_for_note = [HOME_STAR] + placed[1:] + [HOME_STAR]
    notes = []
    idx = 0
    for i in range(16):
        if i == 0 or i == 15:
            idx = 0  # home note: A4
        else:
            step = int(rng.choice([-2, -1, 1, 2]))
            nxt = idx + step
            if nxt < 0:
                nxt = -nxt
            elif nxt > len(PENTA) - 1:
                nxt = 2 * (len(PENTA) - 1) - nxt
            idx = nxt
        freq = PENTA[idx]
        sx, sy = star_for_note[i]
        size = 14 + (freq - 440.0) / (1318.51 - 440.0) * 22
        bright = 0.7 + (freq - 440.0) / (1318.51 - 440.0) * 0.3
        notes.append({"i": i, "t": i * NOTE_DT, "freq": freq, "x": sx, "y": sy,
                      "size": size, "bright": bright})
    return notes


def traveller_pos(notes, t):
    """Traveller's feet position at global time t: walks star to star."""
    if t <= notes[0]["t"]:
        return (notes[0]["x"], notes[0]["y"])
    for i in range(15):
        t0, t1 = notes[i]["t"], notes[i + 1]["t"]
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0)
            e = f * f * (3 - 2 * f)
            return (notes[i]["x"] + (notes[i + 1]["x"] - notes[i]["x"]) * e,
                    notes[i]["y"] + (notes[i + 1]["y"] - notes[i]["y"]) * e)
    return (notes[15]["x"], notes[15]["y"])


def note_at(notes, t):
    return min(max(int(t // NOTE_DT), 0), 15)


def star_marker_sprite(size=200, color=(140, 240, 255)):
    """Note star: bright core + thin ring + soft glow, RGBA."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    c = size // 2
    g = glow_sprite(size, color, peak=110)
    img = Image.alpha_composite(img, g)
    d = ImageDraw.Draw(img)
    d.ellipse([c - size // 7, c - size // 7, c + size // 7, c + size // 7],
              outline=color + (255,), width=4)
    d.ellipse([c - 7, c - 7, c + 7, c + 7], fill=(255, 255, 255, 255))
    return img


def paste(frame, sprite, cx, cy, scale=1.0, angle=0.0, bright=1.0):
    sp = sprite
    if angle:
        sp = sp.rotate(angle, resample=Image.BICUBIC, center=(sp.width // 2, sp.height // 2),
                       fillcolor=(0, 0, 0, 0))
    if scale != 1.0:
        sp = sp.resize((max(1, int(sp.width * scale)), max(1, int(sp.height * scale))),
                       Image.LANCZOS)
    if bright != 1.0:
        sp = ImageEnhance.Brightness(sp).enhance(bright)
    frame.paste(sp, (int(cx - sp.width // 2), int(cy - sp.height // 2)), sp)
    return frame


def paste_feet(frame, sprite, fx, fy, scale=1.0):
    """Paste traveller sprite so its feet (local 260,975 of 520x1000) land at (fx,fy)."""
    sp = sprite
    if scale != 1.0:
        sp = sp.resize((int(sp.width * scale), int(sp.height * scale)), Image.LANCZOS)
    frame.paste(sp, (int(fx - 260 * scale), int(fy - 975 * scale)), sp)
    return frame


def build_ctx(notes):
    ctx = {"notes": notes}
    bands = [None, None, None, (1300, 160, (150, 60, 140), 0.55), None, None, None, None]
    ctx["bgs"] = [
        make_bg(100 + k, PALETTES[k], 0.7 + 0.15 * k, 350, 900 + k, band=bands[k])
        for k in range(NSHOTS)
    ]
    ctx["traveller"] = traveller_sprite(chest_sigil=False)
    ctx["traveller_sigil"] = traveller_sprite(chest_sigil=True)
    ctx["arch"] = chrome_arch_sprite(820)
    ctx["obelisk"] = chrome_obelisk_sprite(300, 1150)
    bar_mask = Image.new("L", (1000, 70), 0)
    ImageDraw.Draw(bar_mask).rectangle([0, 0, 1000, 70], fill=255)
    ctx["chrome_bar"] = chrome_shape(bar_mask)
    ctx["sigil"] = {s: sigil_sprite(s, (140, 240, 255), ring_w=8) for s in (840, 560, 340)}
    ctx["sigil_gold"] = {s: sigil_sprite(s, (255, 220, 150), ring_w=7) for s in (420, 460)}
    ctx["sigil_violet"] = {s: sigil_sprite(s, (200, 150, 255), ring_w=7) for s in (220, 240, 280, 300, 420)}
    ctx["star_marker"] = star_marker_sprite(200, (140, 240, 255))
    ctx["home_marker"] = star_marker_sprite(200, (255, 220, 150))
    ctx["glow_cyan"] = glow_sprite(240, (120, 220, 255), peak=150)
    ctx["glow_violet"] = glow_sprite(900, (150, 80, 200), peak=110)
    ctx["glow_gold"] = glow_sprite(700, (255, 210, 140), peak=130)
    ctx["flare"] = star_flare_sprite(420)
    ctx["beam"] = beam_sprite(220, 1200)
    return ctx


# --- shot environments (the traveller + score layer are drawn separately) ---
def paint_shot0(frame, t, lt, ctx):
    paste(frame, ctx["glow_violet"], 540, 1200, scale=1.0, bright=0.55)
    paste(frame, ctx["sigil_gold"][420], HOME_STAR[0], HOME_STAR[1],
          angle=15 * lt, bright=0.8)


def paint_shot1(frame, t, lt, ctx):
    paste(frame, ctx["arch"], 540, 780, scale=1.0)
    paste(frame, ctx["sigil"][340], 540, 780, angle=30 * lt, bright=0.7)
    paste(frame, glow_sprite(500, (80, 200, 220), peak=140), 540, 780,
          bright=0.8 + 0.2 * math.sin(2 * math.pi * lt))
    paste(frame, ctx["chrome_bar"], 540, 1700, scale=1.0)


def paint_shot2(frame, t, lt, ctx):
    paste(frame, ctx["sigil"][840], 540, 950, angle=25 * lt, bright=0.9)
    paste(frame, ctx["sigil"][560], 540, 950, angle=-40 * lt, bright=0.85)
    paste(frame, ctx["sigil"][340], 540, 950, angle=60 * lt, bright=0.9)
    paste(frame, glow_sprite(400, (140, 160, 255), peak=160), 540, 950,
          bright=0.9 + 0.15 * math.sin(2 * math.pi * lt * 2))


def paint_shot3(frame, t, lt, ctx):
    paste(frame, glow_sprite(700, (180, 80, 160), peak=90), -200 + 1400 * lt, 900, bright=0.3)
    paste(frame, glow_sprite(700, (180, 80, 160), peak=90), 1300 - 1200 * lt, 1400, bright=0.25)


def paint_shot4(frame, t, lt, ctx):
    paste(frame, ctx["obelisk"], 540, 1000, scale=1.0)
    paste(frame, ctx["sigil"][340], 540, 1000, angle=15 * lt,
          bright=0.9 + 0.15 * math.sin(2 * math.pi * lt * 2))
    paste(frame, ctx["obelisk"], 240, 1520, scale=0.38, angle=-12)
    paste(frame, ctx["obelisk"], 840, 1530, scale=0.38, angle=12)
    paste(frame, glow_sprite(600, (90, 200, 220), peak=130), 540, 1620, bright=0.8)


def paint_shot5(frame, t, lt, ctx):
    spots = [(300, 500, 300, 90), (780, 420, 240, -120), (540, 900, 420, 60),
             (240, 1250, 280, -75), (840, 1300, 300, 100), (540, 1600, 220, -55)]
    for (x, y, s, rate) in spots:
        paste(frame, ctx["sigil_violet"][s], x, y, angle=rate * lt, bright=0.9)
    paste(frame, glow_sprite(800, (170, 100, 220), peak=150), 540, 960,
          bright=0.8 + 0.25 * math.sin(2 * math.pi * lt * 2))


def paint_shot6(frame, t, lt, ctx):
    notes = ctx["notes"]
    cur = note_at(notes, t)
    cn = notes[cur]
    fx, fy = traveller_pos(notes, t)
    paste(frame, glow_sprite(1000, (180, 200, 255), peak=90), 540, 400, bright=0.7)
    # column of light the traveller walks in; the current note star flares at his feet
    paste(frame, ctx["beam"], fx, fy - 400, scale=1.0, bright=0.7)
    paste(frame, ctx["flare"], cn["x"], cn["y"], scale=1.2, bright=0.95)


def paint_shot7(frame, t, lt, ctx):
    paste(frame, ctx["sigil_gold"][460], HOME_STAR[0], HOME_STAR[1],
          angle=-12 * lt, bright=1.0)
    paste(frame, ctx["flare"], HOME_STAR[0], HOME_STAR[1], scale=1.2,
          bright=0.9 + 0.2 * math.sin(2 * math.pi * lt * 1.5))
    paste(frame, ctx["glow_gold"], 540, 1200, scale=1.0, bright=0.6)


SHOT_PAINT = [paint_shot0, paint_shot1, paint_shot2, paint_shot3,
              paint_shot4, paint_shot5, paint_shot6, paint_shot7]


def draw_score_layer(frame, t, shot, ctx):
    """The star map + traveller. Same map in every shot; traveller walks it."""
    notes = ctx["notes"]
    d = ImageDraw.Draw(frame)
    pts = [(n["x"], n["y"]) for n in notes]
    d.line(pts, fill=(120, 200, 255, 55), width=2)
    cur = note_at(notes, t)
    nxt = min(cur + 1, 15)
    for n in notes:
        marker = ctx["home_marker"] if n["i"] in (0, 15) else ctx["star_marker"]
        bright = 0.45
        if n["i"] == cur:
            bright = 1.0
        elif n["i"] == nxt:
            bright = 0.7
        paste(frame, marker, n["x"], n["y"], scale=n["size"] / 20.0, bright=bright)
    cn = notes[cur]
    pulse = 0.85 + 0.15 * math.sin(2 * math.pi * ((t - cn["t"]) / NOTE_DT) * 2)
    paste(frame, ctx["glow_cyan"], cn["x"], cn["y"],
          scale=cn["size"] / 20.0 * 2.2, bright=pulse)
    fx, fy = traveller_pos(notes, t)
    if shot == 7:
        # arrival: chest sigil (same sigil as shot 1 staff) + home star
        paste_feet(frame, ctx["traveller_sigil"], fx, fy, scale=1.0)
    else:
        paste_feet(frame, ctx["traveller"], fx, fy, scale=1.0)


def render_frame(fi, nframes, duration, fps, ctx):
    shot_frames = nframes // NSHOTS
    shot = min(fi // shot_frames, NSHOTS - 1)
    t = fi / fps
    lt = (fi % shot_frames) / shot_frames
    bg = ctx["bgs"][shot]
    dx = int(30 * math.sin(2 * math.pi * (fi / nframes) + shot))
    dy = int(20 * math.sin(2 * math.pi * (fi / nframes) + shot * 1.7))
    frame = bg.crop((OVERSCAN // 2 + dx, OVERSCAN // 2 + dy,
                     OVERSCAN // 2 + dx + W, OVERSCAN // 2 + dy + H)).convert("RGBA")
    SHOT_PAINT[shot](frame, t, lt, ctx)
    draw_score_layer(frame, t, shot, ctx)
    arr = np.asarray(frame.convert("RGB")).astype(np.int16)
    rng = np.random.default_rng(1000 + fi)
    noise = rng.integers(-5, 6, size=(H, W, 1), dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------------------
# Audio: synth-pad bed + the star-map melody (same score as the visuals).
# Gain: the mix is normalized to -3 dBFS peak, then verified with ffmpeg
# volumedetect — a raw-sine mix without this normalization is near-silent,
# so the level check below refuses to render if the track is too quiet.
# ---------------------------------------------------------------------------
PAD_CHORDS = [
    [110.00, 164.81, 196.00, 246.94, 261.63],  # Am9
    [87.31, 130.81, 164.81, 220.00],            # Fmaj7
    [130.81, 196.00, 246.94, 329.63],           # Cmaj7
    [98.00, 146.83, 220.00, 246.94],            # Gadd9
]


def _chord_env(tt, chord_len):
    env = np.zeros_like(tt)
    atk = (tt >= 0) & (tt < 2.5)
    env[atk] = 0.5 - 0.5 * np.cos(np.pi * tt[atk] / 2.5)
    sus = (tt >= 2.5) & (tt <= chord_len - 2.5)
    env[sus] = 1.0
    rel = (tt > chord_len - 2.5) & (tt <= chord_len + 1.0)
    x = np.clip(tt[rel] - (chord_len - 2.5), 0, 3.5)
    env[rel] = 0.5 + 0.5 * np.cos(np.pi * x / 3.5)
    return env


def synth_audio(notes, duration, out_path, sr=44100):
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros(n, dtype=np.float64)
    chord_len = duration / 4.0
    for ci, freqs in enumerate(PAD_CHORDS):
        start = ci * chord_len
        env = _chord_env(t - start, chord_len)
        for f in freqs:
            for det, amp in ((0.9988, 0.30), (1.0012, 0.30)):
                mix += amp * np.sin(2 * np.pi * f * det * t) * env
            mix += 0.10 * np.sin(2 * np.pi * f * 2 * t) * env
    for note in notes:
        f = note["freq"]
        start = note["t"]
        if start >= duration:
            continue
        dur_n = 2.6
        i0 = int(start * sr)
        i1 = min(n, int((start + dur_n) * sr))
        tt = np.arange(i1 - i0, dtype=np.float64) / sr
        env = np.where(tt < 0.05, 0.5 - 0.5 * np.cos(np.pi * tt / 0.05),
                       np.exp(-(tt - 0.05) / 1.2))
        sig = (0.55 * np.sin(2 * np.pi * f * tt)
               + 0.20 * np.sin(2 * np.pi * f * 1.002 * tt)
               + 0.18 * np.sin(2 * np.pi * f * 2 * tt)) * env
        mix[i0:i1] += sig
        d = int(0.35 * sr)
        e0, e1 = i0 + d, min(n, i1 + d)
        if e1 > e0:
            mix[e0:e1] += 0.30 * sig[: e1 - e0]
    peak = float(np.max(np.abs(mix))) if n else 0.0
    if peak <= 0:
        raise SystemExit("synth_audio: silent mix, refusing to write")
    mix *= 0.70 / peak  # normalize to -3 dBFS peak
    stereo = np.zeros((n, 2), dtype=np.float64)
    stereo[:, 0] = mix
    delay = int(0.006 * sr)
    stereo[delay:, 1] = mix[:-delay] * 0.95
    pcm = np.clip(stereo * 32767, -32768, 32767).astype(np.int16)
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path


def check_levels(path):
    """Return (mean_volume_dB, max_volume_dB) from ffmpeg volumedetect."""
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True)
    mean = maxv = None
    for line in (r.stderr or "").splitlines():
        if "mean_volume" in line:
            try:
                mean = float(line.split(":")[-1].strip().split()[0])
            except ValueError:
                pass
        if "max_volume" in line:
            try:
                maxv = float(line.split(":")[-1].strip().split()[0])
            except ValueError:
                pass
    return mean, maxv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=45.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="video.mp4")
    ap.add_argument("--audio-out", default="/tmp/astral-audio.wav")
    args = ap.parse_args()
    notes = build_score(SEED)
    print("score: 16 notes; home star %s; freqs %s"
          % (HOME_STAR, [round(n["freq"]) for n in notes]), flush=True)
    synth_audio(notes, args.duration, args.audio_out)
    mean, maxv = check_levels(args.audio_out)
    print("audio levels: mean_volume=%s dB max_volume=%s dB" % (mean, maxv), flush=True)
    if maxv is None or maxv < -12 or mean is None or mean < -30:
        print("AUDIO TOO QUIET — refusing to render video", flush=True)
        sys.exit(2)
    nframes = int(round(args.duration * args.fps))
    ctx = build_ctx(notes)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-r", str(args.fps), "-i", "-",
           "-i", args.audio_out,
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
           "-shortest", args.out]
    logf = open("/tmp/astral-ffmpeg.log", "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logf)
    try:
        for fi in range(nframes):
            frame = render_frame(fi, nframes, args.duration, args.fps, ctx)
            proc.stdin.write(frame.tobytes())
            if fi % 120 == 0:
                print("frame %d/%d" % (fi, nframes), flush=True)
    except BrokenPipeError:
        print("ffmpeg pipe broke; see /tmp/astral-ffmpeg.log", flush=True)
        proc.wait()
        sys.exit(1)
    proc.stdin.close()
    rc = proc.wait()
    logf.close()
    if rc != 0:
        print("ffmpeg failed rc=%d; see /tmp/astral-ffmpeg.log" % rc, flush=True)
        sys.exit(1)
    print("wrote %s (%d bytes)" % (args.out, os.path.getsize(args.out)), flush=True)


if __name__ == "__main__":
    main()
