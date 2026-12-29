"""Draws the MMI home screen (1764x824, native 11.6in) and the virtual cockpit."""
import math, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

K = 3


class C:
    def __init__(s, w, h, bg=(0, 0, 0)):
        s.w, s.h = w, h; s.im = Image.new("RGB", (w * K, h * K), bg); s.d = ImageDraw.Draw(s.im)

    def line(s, pts, w=3, col=(236, 241, 247), closed=False):
        p = [(x * K, y * K) for x, y in pts]
        if closed: p = p + [p[0], p[1]]
        s.d.line(p, fill=col, width=int(w * K), joint="curve")
        r = w * K / 2
        for x, y in (p if not closed else p[:-1]): s.d.ellipse((x - r, y - r, x + r, y + r), fill=col)

    def arc(s, cx, cy, r, a0, a1, w=3, col=(236, 241, 247)):
        n = max(8, int(abs(a1 - a0) / 3)); s.line([(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)], w, col)

    def poly(s, pts, col): s.d.polygon([(x * K, y * K) for x, y in pts], fill=col)
    def disc(s, cx, cy, r, col): s.d.ellipse(((cx - r) * K, (cy - r) * K, (cx + r) * K, (cy + r) * K), fill=col)
    def rrect(s, x0, y0, x1, y1, r, **kw):
        if "width" in kw: kw["width"] = int(kw["width"] * K)
        s.d.rounded_rectangle((x0 * K, y0 * K, x1 * K, y1 * K), r * K, **kw)

    def text(s, x, y, t, f, size, col=(236, 241, 247), anchor="mm"):
        s.d.text((x * K, y * K), t, font=ImageFont.truetype(f, int(size * K)), fill=col, anchor=anchor)

    def out(s): return s.im.resize((s.w, s.h), Image.LANCZOS)


W_ = (236, 241, 247); RED = (232, 32, 24); DIM = (150, 158, 168)


def icon(c, k, x, y, s=1.0, w=3.2, col=W_):
    L = lambda pts, **kw: c.line([(x + a * s, y + b * s) for a, b in pts], kw.get("w", w), kw.get("col", col), kw.get("closed", False))
    A = lambda cx, cy, r, a0, a1, **kw: c.arc(x + cx * s, y + cy * s, r * s, a0, a1, kw.get("w", w), kw.get("col", col))
    if k == "nav":
        L([(0, -40), (30, 36), (0, 20), (-30, 36)], closed=True); c.poly([(x, y - 40 * s), (x + 30 * s, y + 36 * s), (x, y + 20 * s)], (*[int(v * .92) for v in col],))
    elif k == "phone":
        a = [(-31, -25), (-20, -37), (-9, -20), (-15, -10)]; b = [(10, 15), (20, 9), (37, 20), (25, 31)]
        q = [(-15 + 25 * t + 0 - 5 * math.sin(math.pi * t), -10 + 25 * t + 5 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 14)]
        r = [(25 - 56 * t - 9 * math.sin(math.pi * t), 31 - 56 * t + 12 * math.sin(math.pi * t) * .55) for t in np.linspace(0, 1, 22)]
        L(a + q[1:-1] + b + r[1:-1], closed=True)
    elif k == "media":
        L([(-14, 27), (-14, -30), (27, -38), (27, 18)]); L([(-14, -15), (27, -23)]); A(-24, 27, 10, 0, 360); A(17, 18, 10, 0, 360)
    elif k == "radio":
        L([(-36, -10), (36, -10), (36, 32), (-36, 32)], closed=True); L([(-24, -10), (22, -36)]); A(-15, 11, 11, 0, 360); L([(10, 3), (25, 3)]); L([(10, 11), (25, 11)]); L([(10, 19), (25, 19)])
    elif k == "car":
        L([(-42, 14), (-40, -1), (-29, -5), (-16, -22), (15, -22), (30, -5), (42, 0), (42, 14)]); L([(-42, 14), (-35, 14)]); L([(-15, 14), (15, 14)]); L([(35, 14), (42, 14)]); A(-25, 16, 9.5, 0, 360); A(25, 16, 9.5, 0, 360); L([(-27, -5), (28, -5)], w=w * .8)
    elif k == "charge":
        L([(-26, -28), (20, -28), (20, 34), (-26, 34)], closed=True); L([(-12, -37), (6, -37)]); L([(20, 14), (30, 14), (30, -10), (38, -18)])
        c.poly([(x + a * s, y + b * s) for a, b in [(2, -18), (-14, 7), (-4, 7), (-8, 25), (9, -1), (-1, -1)]], RED)
    elif k == "phone_if":
        L([(-20, -38), (20, -38), (20, 38), (-20, 38)], closed=True); L([(-6, 29), (6, 29)], w=w * .9); A(0, 4, 7, 205, 335); A(0, 6, 15, 212, 328)
    elif k == "set":
        p = []
        for i in range(8):
            a = i * math.pi / 4
            for da, r in ((-.24, 27), (-.15, 37), (.15, 37), (.24, 27)): p.append((r * math.cos(a + da), r * math.sin(a + da)))
        L(p, closed=True); A(0, 0, 12, 0, 360)
    elif k == "home":
        L([(-26, -2), (0, -27), (26, -2)]); L([(-18, -6), (-18, 25), (18, 25), (18, -6)])


GREY = (205, 209, 216)


def fade(c, pts, a, w=2.4, col=(222, 230, 240)):
    """Line whose brightness follows a (0..1 per point); drawn dim to bright so overlaps keep the brighter value."""
    p = [(x * K, y * K) for x, y in pts]; a = np.broadcast_to(np.asarray(a, float), (len(p),))
    for i in np.argsort(a[:-1] + a[1:]):
        k = (a[i] + a[i + 1]) / 2; f = tuple(int(v * k) for v in col); r = w * K / 2
        c.d.line([p[i], p[i + 1]], fill=f, width=int(w * K)); c.d.ellipse((p[i][0] - r, p[i][1] - r, p[i][0] + r, p[i][1] + r), fill=f)


def shade(c, poly, k0, k1, ax=((0, 0), (0, 1))):
    """Fill a polygon with a grey gradient from k0 to k1 along the line ax."""
    m = Image.new("L", c.im.size, 0); ImageDraw.Draw(m).polygon([(x * K, y * K) for x, y in poly], fill=255); m = np.asarray(m) > 0
    ys, xs = np.nonzero(m); (x0, y0), (x1, y1) = ax; L = (x1 - x0) ** 2 + (y1 - y0) ** 2
    t = np.clip(((xs / K - x0) * (x1 - x0) + (ys / K - y0) * (y1 - y0)) / L, 0, 1)[:, None]; a = np.asarray(c.im).copy()
    a[ys, xs] = np.maximum(a[ys, xs], (k0 + (k1 - k0) * t) * np.array([200, 214, 230])); c.im = Image.fromarray(a); c.d = ImageDraw.Draw(c.im)


def ell(cx, cy, a, b, t0=0, t1=360, n=90):
    t = np.deg2rad(np.linspace(t0, t1, n)); return list(zip(cx + a * np.cos(t), cy + b * np.sin(t))), t


def art(c, k):
    """The large line drawing on a tile; tile is 338 x 226, drawings sit in the upper two thirds."""
    if k == "radio":
        f = lambda x: 74 - 62 * np.exp(-((x - 95) / 42) ** 2) + 48 * np.exp(-((x - 172) / 44) ** 2) - 34 * np.exp(-((x - 272) / 62) ** 2)
        x = np.linspace(28, 306, 140); y = f(x) + 12
        for j in range(5):
            q = (x > 60 + j * 6) & (x < 112); fade(c, list(zip(x[q] + 7 * j, y[q] + 10 * j)), np.clip((x[q] - 60) / 60, 0, 1) * (.30 - .05 * j), 1.6)
            q = (x > 178 + 8 * j) & (x < 262); fade(c, list(zip(x[q], y[q] - 6 * j + (x[q] - 178) * .07 * j)), .50 - .08 * j, 3)
        fade(c, list(zip(x, y)), np.interp(x, [28, 70, 190, 270, 306], [.05, .85, 1, .8, .06]), 3)
    elif k == "media":
        for cy, a, b, g in ((38, 146, 20, .45), (62, 112, 17, .55)):
            p, t = ell(169, cy, a, b); fade(c, p, .06 + g * np.clip(np.sin(t), 0, 1), 2)
        for s_ in (-1, 1):
            for j in range(9): p, t = ell(169, 110 - j * 1.5, 113 - j * 6, 24 - j, *((18, 80) if s_ > 0 else (100, 162)), 30); fade(c, p, (.55 - .05 * j) * np.abs(np.cos(t)) ** 1.5, 3)
        p, t = ell(169, 108, 116, 27, -14, 194); fade(c, p, np.clip(.25 + .75 * np.sin(t), .2, 1), 3.4)
    elif k == "phone":
        q = [(52, 92), (106, 128), (284, 62), (222, 40)]; shade(c, q, .52, .03, ((80, 112), (250, 48)))
        fade(c, q[:3], [.9, 1, .75], 4); fade(c, [q[2], q[3]], [.6, .12], 2); fade(c, [q[0], q[3]], [.4, .05], 2)
        for j in range(3):
            p, t = ell(166, 88, 146 - 12 * j, 58 - 7 * j, 12, 78, 40); fade(c, p, (.85 - .25 * j) * np.sin(np.linspace(0, np.pi, 40)), 2.4)
            p, t = ell(166, 92, 140 - 12 * j, 52 - 7 * j, 140, 172, 24); fade(c, p, (.55 - .18 * j) * np.sin(np.linspace(0, np.pi, 24)), 2.2)
    elif k == "nav":
        B = lambda p0, p1, p2, n=50: [tuple((1 - t) ** 2 * np.array(p0) + 2 * t * (1 - t) * np.array(p1) + t * t * np.array(p2)) for t in np.linspace(0, 1, n)]
        L_, R_ = B((52, 14), (18, 62), (116, 146)), B((106, 8), (112, 62), (240, 108))
        shade(c, L_ + R_[::-1], .02, .42, ((70, 20), (150, 104)))
        for j in range(1, 6):
            g = j / 6; fade(c, [tuple((1 - g) * np.array(a_) + g * np.array(b_)) for a_, b_ in zip(L_, R_)], .30 * np.sin(np.linspace(0, np.pi, 50)), 1.4)
        fade(c, L_, np.interp(np.linspace(0, 1, 50), [0, .25, .8, 1], [.15, 1, .8, .05]), 3); fade(c, R_, np.interp(np.linspace(0, 1, 50), [0, .4, .7, 1], [.1, .9, .6, .03]), 2.6)
        m = [tuple((np.array(a_) + np.array(b_)) / 2) for a_, b_ in zip(L_, R_)]
        for i0, i1 in ((9, 13), (17, 22), (27, 33)): fade(c, m[i0:i1], 1, 4)
    elif k == "apps":
        q = [(124, 26), (288, 50), (262, 146), (112, 118)]; shade(c, q, .42, .02, ((130, 40), (270, 120))); fade(c, [q[3], q[0], q[1], q[2]], [.35, .9, .6, .08], 2.6)
        q = [(72, 56), (122, 62), (100, 176), (50, 168)]; c.poly(q, (0, 0, 0)); shade(c, q, .72, .0, ((96, 58), (82, 140))); fade(c, [(56, 150), (72, 56), (122, 62), (100, 168)], [.05, .9, 1, .1], 3)
        a_ = [(150, 78), (160, 56), (204, 64), (206, 52), (232, 76), (196, 94), (198, 84)]
        fade(c, a_ + a_[:1], .85, 2.6); fade(c, [(372 - x, 192 - y) for x, y in a_ + a_[:1]], .85, 2.6)
    elif k == "car":
        roof = [(64, 78), (88, 42), (98, 38), (169, 34), (240, 38), (250, 42), (274, 78)]; shade(c, roof, .0, .10, ((169, 40), (169, 78)))
        fade(c, roof, [.3, .5, .45, .4, .45, .5, .3], 2.2); fade(c, [(46, 100), (62, 82), (120, 77), (169, 76), (218, 77), (276, 82), (292, 100)], [.4, .8, 1, 1, 1, .8, .4], 3)
        for s_ in (-1, 1):
            X = lambda v: 169 + s_ * v
            fade(c, [(X(112), 74), (X(120), 62), (X(138), 62), (X(142), 72), (X(130), 80), (X(112), 76)], .45, 2)
            c.poly([(X(126), 98), (X(84), 108), (X(86), 116), (X(114), 112)], (225, 236, 246))
            fade(c, [(X(134), 98), (X(140), 118), (X(134), 150)], [.5, .3, .05], 2)
        fade(c, [(94, 142), (92, 126), (112, 110), (226, 110), (246, 126), (244, 142)], [.1, .7, .8, .8, .7, .1], 2.4); fade(c, [(104, 124), (234, 124)], .25, 1.4)
        for i in range(4): p, t = ell(169 + (i - 1.5) * 9, 124, 6.2, 6.2); fade(c, p, .95, 1.5)
    elif k == "star":
        p = [(169 + r * math.sin(i * math.pi / 5) * (1 if i else 1), 92 - r * math.cos(i * math.pi / 5)) for i, r in enumerate([82, 33] * 5)]
        shade(c, [p[0], p[1], (182, 90), (140, 112), p[7], p[8], p[9]], .78, .22, ((150, 20), (160, 112))); fade(c, p + p[:1], [1, .95, .9, .75, .8, .55, .5, .6, .9, .95, 1], 3)
    elif k == "set":
        for j in range(72):
            t = math.radians(8 + j * 164 / 71); fade(c, [(169 + 84 * math.cos(t), 76 + 34 * math.sin(t)), (169 + 110 * math.cos(t), 82 + 48 * math.sin(t))], [.08, .42 * math.sin(t) ** .5 + .04], 1.6)
        p, t = ell(169, 82, 116, 52); fade(c, p, np.clip(.22 + .78 * np.sin(t), .12, 1), 3); p, t = ell(169, 64, 66, 34); fade(c, p, np.clip(.45 + .5 * np.sin(t), .2, 1), 2.6)
        for l in ([(169, 34), (169, 46)], [(113, 68), (133, 64)], [(225, 68), (205, 64)]): fade(c, l, .95, 3)


def small(c, k, x, y, s=1.0, col=W_):
    """Small label symbols and rail symbols, about 28 px high at s = 1."""
    L = lambda pts, w=2.6, closed=False: c.line([(x + a * s, y + b * s) for a, b in pts], w * min(s, 1.25), col, closed)
    A = lambda cx, cy, r, a0, a1, w=2.6: c.arc(x + cx * s, y + cy * s, r * s, a0, a1, w * min(s, 1.25), col)
    if k == "radio":
        L([(0, -14), (0, -3)]); A(0, 0, 3, 0, 360); L([(0, 4), (0, 15)], 4.5)
        for r in (8, 13.5): A(0, 0, r, -42, 42); A(0, 0, r, 138, 222)
    elif k == "media":
        L([(-6, 10), (-6, -10), (9, -14), (9, 6)]); L([(-6, -4), (9, -8)]); c.disc(x - 9 * s, y + 10 * s, 4.4 * s, col); c.disc(x + 6 * s, y + 7 * s, 4.4 * s, col)
    elif k == "phone": icon(c, "phone", x, y, .37 * s, 2.6 * min(s, 1.25), col)
    elif k == "nav": L([(0, -14), (10, 14), (0, 7), (-10, 14)], closed=True)
    elif k == "home": L([(-15, 0), (0, -12), (15, 0)]); L([(-11.5, -2.5), (-11.5, 13), (11.5, 13), (11.5, -2.5)])
    elif k == "car": L([(-15, 3), (-9, -10), (9, -10), (15, 3), (15, 12), (-15, 12)], closed=True); L([(-13, -1), (13, -1)], 2); L([(-9, 5), (-6, 5)], 3.4); L([(9, 5), (6, 5)], 3.4)
    elif k == "star": L([(r * math.sin(i * math.pi / 5), 1 - r * math.cos(i * math.pi / 5)) for i, r in enumerate([14, 6] * 5)], 2.2, True)
    elif k == "set":
        L([((14 if (i // 2) % 2 else 11) * math.cos((i + .5) * math.pi / 12), (14 if (i // 2) % 2 else 11) * math.sin((i + .5) * math.pi / 12)) for i in range(24)], 2, True); A(0, 0, 4.5, 0, 360, 2.2)
    elif k == "apps": L([(-13, -12), (-3, -12), (-3, 13), (-13, 13)], 2.4, True); L([(1, -9), (14, -9), (14, 3), (1, 3)], 2.4, True); L([(1, 9), (9, 9)], 2.4)


def mmi_layers(fonts):
    """Background, rail and eight tiles as separate native-size layers: (image, x, y). Laid out after a 2022 car's home screen, redrawn."""
    Rg = f"{fonts}/Archivo-Regular.ttf"
    yy = np.linspace(0, 1, 824)[:, None]; xx = np.linspace(-1, 1, 1764)[None]
    bg = np.exp(-((yy - .5) / .55) ** 2)[..., None] * np.array([2.2, 2.6, 3.4]) + 0 * xx[..., None]
    # pull-down bar along the top
    g = np.exp(-(((np.arange(1764) - 800) / 430.0) ** 2)); bar = np.zeros((70, 1764)); bar[:] = g * np.linspace(1, .22, 70)[:, None]
    bg[4:74] += bar[..., None] * np.array([70, 58, 62]); bg[3:5] += (g ** .5)[None, :, None] * np.array([150, 140, 142])
    c = C(1764, 100); c.line([(806, 22), (896, 22)], 3.4, (205, 200, 202))
    c.arc(1531, 40, 17, 0, 360, 2.8); c.line([(1531, 37), (1531, 49)], 3.2); c.disc(1531, 30.5, 2.1, W_)
    c.line([(1464, 24), (1478, 31), (1478, 48), (1464, 56), (1450, 48), (1450, 31)], 2.8, closed=True); c.line([(1450, 31), (1464, 39), (1478, 31)], 2.8); c.line([(1464, 39), (1464, 56)], 2.8)
    bg[:100] += np.asarray(c.out(), float)
    c = C(120, 20)
    for i in range(3): c.line([(18 + i * 37, 10), (40 + i * 37, 10)], 5, W_ if i == 1 else (120, 124, 130))
    bg[786:806, 800:920] += np.asarray(c.out(), float)
    # shortcut rail on the right-hand edge
    c = C(124, 700); a = np.zeros((700 * K, 124 * K, 3)); fx = np.clip(1.15 - np.arange(124 * K) / (112.0 * K), 0, 1)
    for i in range(5):
        k_ = np.array([98, 80, 86]) if i == 0 else np.array([24, 25, 29]); a[(8 + i * 137) * K:(8 + (i + 1) * 137) * K] = fx[None, :, None] * k_
        a[(8 + i * 137) * K:(8 + i * 137) * K + 4] = fx[None, :, None] * 150
    a[(8 + 685) * K:(8 + 685) * K + 4] = fx[None, :, None] * 150; a[8 * K:693 * K, :7] = 205
    c.im = Image.fromarray(a.astype(np.uint8)); c.d = ImageDraw.Draw(c.im)
    for i, k_ in enumerate(("home", "radio", "media", "phone", "nav")): small(c, k_, 68, 8 + 68 + i * 137, 1.95)
    rail = (np.asarray(c.out(), float), 1640, 70)
    names = [("radio", "RADIO", (236, 164, 96)), ("media", "MEDIA", (236, 164, 96)), ("phone", "TELEPHONE", (150, 200, 70)), ("nav", "NAVIGATION", (92, 168, 200)),
             ("apps", "PHONE APPS", (150, 200, 70)), ("car", "CAR", (206, 22, 34)), ("star", "FAVOURITES", (232, 236, 240)), ("set", "SETTINGS", (232, 236, 240))]
    tiles = []; w, h = 338, 226; f = ImageFont.truetype(Rg, 36 * K)
    for i, (k_, t, col) in enumerate(names):
        c = C(w + 4, h + 14); art(c, k_)
        tw = c.d.textlength(t, font=f) / K; x0 = (w - tw - 44) / 2 + 4
        small(c, k_, x0 + 13, h - 41, 1.06); c.d.text(((x0 + 42) * K, (h - 41) * K), t, font=f, fill=W_, anchor="lm")
        g = np.linspace(0, 1, 60)
        for x in (3, w + 1): fade(c, [(x, 24 + q * (h - 22)) for q in g], .66 * g ** .8, 2)
        im = np.asarray(c.out(), float).copy(); by = np.arange(h + 14) - (h + 2)
        im[:, 2:w + 2] = np.maximum(im[:, 2:w + 2], np.exp(-(by / 1.7) ** 4)[:, None, None] * np.array(col)) + (np.exp(-np.abs(by) / 5.0) * (np.abs(by) > 1))[:, None, None] * np.array(col) * .16
        tiles.append((np.clip(im, 0, 255), 46 + (i % 4) * 388, (177, 492)[i // 4]))
    return bg, rail, tiles


def mmi(layers, p=1.0):
    """Home screen at wake-up progress p (0 dark .. 1 complete): rail first, then tiles rising in sequence. Everything is light on black, so layers add."""
    bg, (rail, rx, ry), tiles = layers
    e = lambda x: 1 - (1 - float(np.clip(x, 0, 1))) ** 3
    im = bg * e(p / .3); im[ry:ry + rail.shape[0], rx:rx + rail.shape[1]] += rail * e(p / .35)
    for i, (t, x, y) in enumerate(tiles):
        q = e((p - .10 - .075 * ((i % 4) + (i // 4))) / .50); dy = (1 - q) * 46
        if q <= 0:
            continue
        h, w = t.shape[:2]; iy = int(np.floor(dy)); fr = dy - iy
        tt = np.vstack([t, np.zeros_like(t[:1])]) * (1 - fr) + np.vstack([np.zeros_like(t[:1]), t]) * fr if fr > 1e-6 else t
        y0 = y + iy; y1 = min(y0 + tt.shape[0], im.shape[0]); im[y0:y1, x:x + w] += tt[:y1 - y0] * q
    return Image.fromarray(np.clip(im + .5, 0, 255).astype(np.uint8))


def cluster(fonts):
    """Instrument display after a 2022 car: power dial on the left, speed (mph) on the right, the start-up rings between them."""
    c = C(1476, 555); E_ = f"{fonts}/ArchivoExp-Medium.ttf"; Rg = f"{fonts}/ArchivoSemiExp-Regular.ttf"; GREEN = (98, 210, 62)
    P = lambda cx, cy, r, a: (cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
    cx, cy, r = 262, 278, 244
    rr, aa = np.meshgrid(np.arange(555 * K), np.arange(700 * K), indexing="ij"); d = np.hypot(aa / K - cx, rr / K - cy); th = np.degrees(np.arctan2(rr / K - cy, aa / K - cx)) % 360
    k = np.clip((d - 130) / 114, 0, 1) ** 2 * (d < r) * (th >= 180); im = np.asarray(c.im).copy(); im[:, :700 * K] = (k[..., None] * np.array([20, 78, 16])).astype(np.uint8); c.im = Image.fromarray(im); c.d = ImageDraw.Draw(c.im)
    c.arc(cx, cy, r, 180, 360, 4.5, GREEN); c.arc(cx, cy, r, 146, 180, 4.5, GREEN); c.arc(cx, cy, r, 26, 50, 3, GREY); c.arc(cx, cy, 128, 140, 400, 2.2, (120, 128, 138))
    for a in (180, 225, 270, 315, 360, 153, 40): c.line([P(cx, cy, r - 14, a), P(cx, cy, r + 2, a)], 5, W_)
    for a, t in ((225, "25"), (270, "50"), (315, "75"), (360, "100")): c.text(*P(cx, cy, 178, a), t + "%", E_, 28)
    c.line([P(cx, cy, r, 180), P(cx, cy, 130, 180)], 6, W_); c.text(cx - 172, cy - 18, "READY", Rg, 19, GREEN); c.text(cx, cy - 8, "P", E_, 72); c.text(cx, cy + 48, "EFFICIENCY", Rg, 19, GREEN)
    cx = 1214; c.arc(cx, cy, r, 146, 394, 2.6, (150, 158, 168)); c.arc(cx, cy, 134, 146, 394, 2.2, (120, 128, 138))
    for i in range(33):
        a = 153 + 234 * i / 32; big = i % 4 == 0; c.line([P(cx, cy, r - (18 if big else 10), a), P(cx, cy, r, a)], 4.6 if big else 2.4, (226, 50, 42) if i in (6, 14) else W_ if big else GREY)
    for i in range(1, 9): c.text(*P(cx, cy, 190, 153 + 234 * i / 8), str(20 * i), E_, 28)
    c.line([P(cx, cy, r, 153), P(cx, cy, 136, 153)], 7, W_); c.text(cx, cy - 10, "0", E_, 72); c.text(cx, cy + 46, "MPH", E_, 20)
    s, q = 46, 34
    for i in range(4): c.arc(738 + (i - 1.5) * s, 226, q - 5, 0, 360, 6)
    c.text(738, 312, "e-tron", E_, 40); c.line([(588, 52), (888, 52)], 2, (226, 50, 42)); c.line([(560, 446), (916, 446)], 1.8, (120, 126, 134))
    return c.out()


if __name__ == "__main__":
    import os
    import timeline as T
    fonts, out = sys.argv[1], sys.argv[2]
    L = mmi_layers(fonts); mmi(L).save(out + "/mmi.png"); cluster(fonts).save(out + "/cluster.png")
    os.makedirs(out + "/mmi_seq", exist_ok=True)
    for f in range(1, T.N_FRAMES + 1):
        p = T.mmi_wake(T.t_of(f)); mmi(L, p).save(f"{out}/mmi_seq/mmi_{f:04d}.png") 
