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


def mmi_layers(fonts):
    """Background, rail and eight tiles as separate native-size layers: (image, x, y)."""
    Md = f"{fonts}/ArchivoSemiExp-Medium.ttf"
    # background: near black with a faint cool lift at the horizon
    yy = np.linspace(0, 1, 824)[:, None]; xx = np.linspace(-1, 1, 1764)[None]
    k = np.exp(-((yy - .62) / .40) ** 2) * np.exp(-(xx / .95) ** 2)
    bg = k[..., None] * np.array([9, 12, 17.0])
    c = C(150, 824)
    c.d.rectangle((0, 0, 148 * K, 824 * K), fill=(6, 7, 9)); c.d.rectangle((148 * K, 0, 149.3 * K, 824 * K), fill=(44, 48, 54))
    c.d.rectangle((0, 52 * K, 5 * K, 160 * K), fill=RED)
    for i, k_ in enumerate(("home", "nav", "media", "phone", "car")):
        icon(c, k_, 76, 106 + i * 153, .74, 3.0, W_ if i == 0 else DIM)
    rail = np.asarray(c.out(), float)
    names = [("nav", "Navigation"), ("phone", "Phone"), ("media", "Media"), ("radio", "Radio"), ("car", "Vehicle"), ("charge", "Charging"), ("phone_if", "Smartphone"), ("set", "Settings")]
    x0, y0, w, h, gx, gy = 186, 40, 370, 359, 20, 26
    tiles = []
    for i, (k_, t) in enumerate(names):
        c = C(w + 2, h + 2)
        g = np.linspace(1, 0, (h + 2) * K)[:, None, None] ** 1.1 * np.array([20, 23, 28]) + np.array([13, 15, 18])
        c.im = Image.fromarray(np.broadcast_to(g, ((h + 2) * K, (w + 2) * K, 3)).astype(np.uint8).copy()); c.d = ImageDraw.Draw(c.im)
        c.rrect(1, 1, 1 + w, 1 + h, 12, outline=(50, 55, 62), width=1.2)
        icon(c, k_, 1 + w / 2, 1 + h * .43, 1.42, 4.2); c.text(1 + w / 2, 1 + h * .82, t, Md, 29)
        if i == 0:
            c.d.rounded_rectangle((21 * K, (h - 3) * K, (w - 19) * K, (h + 1) * K), 2 * K, fill=RED)
        mk = Image.new("L", c.im.size, 0); ImageDraw.Draw(mk).rounded_rectangle((K, K, (w + 1) * K, (h + 1) * K), 12 * K, fill=255)
        tiles.append((np.asarray(c.out(), float), np.asarray(mk.resize((w + 2, h + 2), Image.LANCZOS), float)[..., None] / 255, x0 + (i % 4) * (w + gx) - 1, y0 + (i // 4) * (h + gy) - 1))
    return bg, rail, tiles


def mmi(layers, p=1.0):
    """Home screen at wake-up progress p (0 dark .. 1 complete): rail first, then tiles rising in sequence."""
    bg, rail, tiles = layers
    e = lambda x: 1 - (1 - float(np.clip(x, 0, 1))) ** 3
    im = bg * e(p / .3)
    a = e(p / .35); im[:, :150] = im[:, :150] * (1 - a) + rail * a
    for i, (t, m, x, y) in enumerate(tiles):
        q = e((p - .10 - .075 * ((i % 4) + (i // 4))) / .50); dy = (1 - q) * 46
        if q <= 0:
            continue
        h, w = t.shape[:2]; iy = int(np.floor(dy)); fr = dy - iy
        pad = lambda z: np.vstack([z, np.zeros_like(z[:1])]) * (1 - fr) + np.vstack([np.zeros_like(z[:1]), z]) * fr if fr > 1e-6 else z
        tt, mm = pad(t * m), pad(m); y0 = y + iy; y1 = min(y0 + tt.shape[0], im.shape[0]); s = slice(0, y1 - y0)
        im[y0:y1, x:x + w] = im[y0:y1, x:x + w] * (1 - mm[s] * q) + tt[s] * q
    return Image.fromarray(np.clip(im + .5, 0, 255).astype(np.uint8))


def cluster(fonts):
    c = C(1476, 555); E_ = f"{fonts}/ArchivoExp-Medium.ttf"; R = f"{fonts}/ArchivoSemiExp-Regular.ttf"
    for cx, unit, vals, nd in ((330, "POWER %", [0, 20, 40, 60, 80, 100], 0.0), (1146, "mph", [0, 20, 40, 60, 80, 100, 120], 0.0)):
        cy, r = 300, 214; a0, a1 = 140, 400
        c.arc(cx, cy, r + 14, a0, a1, 2.2, (120, 128, 138)); n = (len(vals) - 1) * 10
        for i in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * i / n); big = i % 10 == 0; mid = i % 5 == 0
            q = r + 6; p = q - (30 if big else 19 if mid else 11)
            c.line([(cx + p * math.cos(a), cy + p * math.sin(a)), (cx + q * math.cos(a), cy + q * math.sin(a))], 4.2 if big else 2.2, W_ if big or mid else DIM)
        for i, v in enumerate(vals):
            a = math.radians(a0 + (a1 - a0) * i / (len(vals) - 1)); c.text(cx + (r - 54) * math.cos(a), cy + (r - 54) * math.sin(a), str(v), R, 30)
        a = math.radians(a0 + (a1 - a0) * nd); c.line([(cx + 74 * math.cos(a), cy + 74 * math.sin(a)), (cx + (r - 2) * math.cos(a), cy + (r - 2) * math.sin(a))], 8, RED)
        c.arc(cx, cy, 74, 0, 360, 2.0, (92, 98, 108)); c.text(cx, cy - 6, "0", E_, 62); c.text(cx, cy + 42, unit, R, 17, DIM)
    s, r = 60 * .92, 44
    for i in range(4): c.arc(738 + (i - 1.5) * s, 196, r - 6, 0, 360, 6.2)
    c.text(738, 292, "e-tron", E_, 52); c.text(738, 352, "READY", R, 24, (92, 214, 120))
    c.line([(560, 420), (916, 420)], 1.6, (70, 76, 84))
    return c.out()


if __name__ == "__main__":
    import os
    import timeline as T
    fonts, out = sys.argv[1], sys.argv[2]
    L = mmi_layers(fonts); mmi(L).save(out + "/mmi.png"); cluster(fonts).save(out + "/cluster.png")
    os.makedirs(out + "/mmi_seq", exist_ok=True)
    for f in range(1, T.N_FRAMES + 1):
        p = T.mmi_wake(T.t_of(f)); mmi(L, p).save(f"{out}/mmi_seq/mmi_{f:04d}.png") 
