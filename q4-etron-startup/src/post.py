"""Finishing: tracked screen graphics, glow, hand-over to the home screen."""
import os
import cv2
import numpy as np
from PIL import Image
import timeline as T

W, H = 1764, 824
SHUTTER = .42            # same exposure as the 3D render
MENU_SHUTTER = .10       # shorter for the menu, so its small labels stay readable while the camera pushes in


def _frame(phi, tau):
    e3 = np.array([np.cos(phi) * np.cos(tau), np.sin(phi) * np.cos(tau), np.sin(tau)])
    e1 = np.array([-np.sin(phi), np.cos(phi), 0.0])
    return e1, np.cross(e3, e1), e3


SCREENS = {"mmi": (np.array(T.MMI_C), _frame(T.MMI_YAW, T.MMI_TILT), T.MMI_W, T.MMI_H),
           "cluster": (np.array([0.905, 0.370, 1.036]), _frame(0, np.deg2rad(9)), 0.246, 0.0925)}


GLASS = (.037, .031)     # the panel's black border beyond the lit area, up to its metal rim


def corners(name, t, grow=(0, 0)):
    """Pixel positions of a screen's corners (tl, tr, br, bl) through the film camera at time t."""
    C, (e1, e2, e3), w, h = SCREENS[name]; w, h = w + grow[0], h + grow[1]
    P = np.array([C + sx * w / 2 * e1 + sy * h / 2 * e2 + e3 * .0004 for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    loc, tgt, roll, lens = T.camera(t)
    f = np.array(tgt) - loc; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    q = P - loc; z = q @ f
    s = lens / 36.0 * W
    return np.stack([W / 2 + q @ r / z * s, H / 2 - q @ u / z * s], 1).astype(np.float32), z


def track(img, name, t, shutter=SHUTTER):
    """Warp a screen image into the shot, averaged over the shutter. img: float32 HxWx3, 0..1."""
    h, w = img.shape[:2]; src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - .5
    acc = np.zeros((H, W, 3), np.float32); k = 0; half = shutter / T.FPS / 2
    travel = np.linalg.norm(corners(name, t + half)[0] - corners(name, t - half)[0], axis=1).max()
    n = int(np.clip(travel / .7, 6, 63)) + 1            # copies under a pixel apart; wider gaps turn thin lettering into ghosts
    for d in np.linspace(-half, half, n):
        dst, z = corners(name, t + d)
        if z.min() < .02:
            continue
        # shrink the source first where it is minified, so fine lines do not alias
        sc = np.linalg.norm(dst[1] - dst[0]) / w
        im, s = img, src
        if sc < .75:
            q = max(sc * 1.35, .05); im = cv2.resize(img, None, fx=q, fy=q, interpolation=cv2.INTER_AREA); hh, ww = im.shape[:2]
            s = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]]) - .5
        acc += cv2.warpPerspective(im, cv2.getPerspectiveTransform(s, dst - .5), (W, H), flags=cv2.INTER_LINEAR if sc < 1 else cv2.INTER_CUBIC); k += 1
    return np.clip(acc / max(k, 1), 0, 1)


def glow(x):
    """Lens bloom: only the brightest details spill."""
    hi = np.clip(x - .62, 0, 1) ** 1.4 * 1.5
    small = cv2.resize(hi, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = sum(k * cv2.GaussianBlur(small, (0, 0), s) for s, k in ((2.0, .34), (7.0, .30), (22.0, .26)))
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)


_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = 1 - .22 * np.clip(((_xx / W - .5) ** 2 * 3.2 + (_yy / H - .5) ** 2 * 1.6), 0, 1)[..., None]
_cache = {}


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255


def finish(f, frames, masks, work):
    """Final picture for frame number f as uint8 RGB."""
    t = T.t_of(f)
    ui = load(f"{work}/mmi_seq/mmi_{f:04d}.png") if t > 6.5 else None
    if t >= T.T_FULL:
        return (load(f"{work}/mmi.png") * 255 + .5).astype(np.uint8) if T.mmi_wake(t) >= 1 else (ui * 255 + .5).astype(np.uint8)
    x = load(f"{frames}/{f:04d}.png")
    if x.shape[1] != W:
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
    k = T.ramp(t, 7.45, 7.88)                          # reflections on the glass fade; the tracked picture becomes the menu
    x = x * (1 - k)
    mp = f"{masks}/{f:04d}.png"
    if os.path.exists(mp):
        m = load(mp)
        if m.shape[1] != W:
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        if t > 6.75 and m[..., 0].max() > .02:         # a lit screen drowns the reflections in its own glass
            dim = cv2.dilate(m[..., 0], np.ones((25, 25), np.uint8)) * T.ramp(t, 6.75, 7.10)
            pane, z = corners("mmi", t, GLASS)
            if z.min() > .02:
                dim = np.maximum(dim, cv2.fillConvexPoly(np.zeros((H, W), np.float32), np.round(pane).astype(np.int32), 1.0) * T.ramp(t, 6.95, 7.20))
            x = x * (1 - .95 * cv2.GaussianBlur(dim, (0, 0), 6)[..., None])
        if T.cluster(t) > 0 and m[..., 1].max() > .02:
            if "cl" not in _cache:
                _cache["cl"] = load(f"{work}/cluster.png")
            x = x + track(_cache["cl"], "cluster", t) * m[..., 1:2] * T.cluster(t) * .92
        if ui is not None and ui.max() > 0:
            x = x + track(ui, "mmi", t, MENU_SHUTTER) * m[..., 0:1]
    x = 1 - (1 - np.clip(x, 0, 1)) * (1 - np.clip(glow(np.clip(x, 0, 1)) * (1 - k), 0, 1))
    x = x * (VIG * (1 - k) + k)
    x = x * T.ramp(t, -.05, .22)
    return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
