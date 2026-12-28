"""Q4 e-tron cabin, right-hand drive. +y is the driver's side; viewer's right when facing forward is +y."""
import pickle, sys
import numpy as np
from geom import *
import timeline as T

SW_C = np.array([1.140, 0.370, 0.962]); SW_TILT = np.deg2rad(24)
VC_C = np.array([0.920, 0.370, 1.036]); VC_W, VC_H = 0.246, 0.0925


def frame(phi, tau):
    e3 = np.array([np.cos(phi) * np.cos(tau), np.sin(phi) * np.cos(tau), np.sin(tau)])
    e1 = np.array([-np.sin(phi), np.cos(phi), 0.0])
    return e1, np.cross(e3, e1), e3


def place(mesh, C, e):
    v, f, n = mesh
    R = np.stack(e, 0)
    return v @ R + C, f, n @ R


# ---------------------------------------------------------------- SDF shapes
def field(fn, lo, hi, h):
    ax = [np.arange(a - 3 * h, b + 4 * h, h) for a, b in zip(lo, hi)]
    G = np.meshgrid(*ax, indexing="ij")
    F = fn(*G).astype(np.float32)
    return isosurface(F, *ax)


def rbox(x, y, z, c, half, r):
    q = [np.abs(a - b) - (h - r) for a, b, h in zip((x, y, z), c, half)]
    o = np.sqrt(sum(np.maximum(k, 0) ** 2 for k in q)); i = np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)
    return o + i - r


def seat(yc):
    """Sports seat with integrated headrest; local lean applied inside the field."""
    def fn(x, y, z):
        y = y - yc
        # cushion
        c = rbox(x, y, z, (1.500, 0, .575), (.265, .235, .075), .055)
        c = smin(c, rbox(x, np.abs(y), z, (1.500, .225, .615), (.250, .042, .070), .038), .05)
        # backrest, leaning
        a = np.deg2rad(20); px, pz = 1.735, .600
        u = (x - px) * np.cos(a) - (z - pz) * np.sin(a); w = (x - px) * np.sin(a) + (z - pz) * np.cos(a)
        taper = .235 - .075 * smoothstep(.30, .74, w)
        b = rbox(u, y * .235 / taper, w, (0, 0, .330), (.058, .235, .340), .05)
        b = smin(b, rbox(u, np.abs(y) * .235 / taper, w, (-.048, .205, .300), (.050, .040, .250), .036), .05)
        hr = rbox(u, y, w, (-.010, 0, .735), (.050, .135, .085), .045)
        return smin(smin(c, b, .05), hr, .05)
    m = field(fn, (1.20, yc - .30, .45), (2.12, yc + .30, 1.42), .010)
    # centre panel seams
    st = []
    a = np.deg2rad(20)
    for w in np.linspace(.10, .56, 7):
        for sy in (-1,):
            yy = np.linspace(-.125, .125, 14)
            u = -.062
            st.append(tube(np.stack([1.735 + u * np.cos(a) + w * np.sin(a) + 0 * yy, yc + yy, .600 - u * np.sin(a) + w * np.cos(a) + 0 * yy], 1), .0016, 5))
    return m, merge(*st)


def stitches(path, nrm, pitch=.0060, length=.0040, r=.00042):
    """Short raised threads along a path."""
    path = np.asarray(path, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    out = []
    nrm = np.broadcast_to(np.asarray(nrm, float), path.shape)
    for s0 in np.arange(0, d[-1] - length, pitch):
        q = np.array([[np.interp(s, d, path[:, k]) for k in range(3)] for s in (s0, s0 + length / 2, s0 + length)])
        m = np.array([np.interp(s0 + length / 2, d, nrm[:, k]) for k in range(3)])
        q[1] += m * r * 1.1; out.append(tube(q, r, 5))
    return merge(*out)


def steering():
    P = {}
    a = np.linspace(0, 2 * np.pi, 140, endpoint=False)
    p = lambda c, e: np.sign(c) * np.abs(c) ** e
    u, v = .184 * p(np.cos(a), .84), .178 * p(np.sin(a), .84)
    v = np.where(v < -.158, -.158 + (v + .158) * .25, v); v = np.where(v > .165, .165 + (v - .165) * .35, v)
    P["sw_rim"] = (tube(np.stack([u, v, 0 * u], 1), .0158, 16, closed=True, flat=1.12, up=(0, 0, 1)), "leather")
    cl = np.stack([u, v, 0 * u], 1); cl = np.vstack([cl, cl[:1]]); rad = cl / np.linalg.norm(cl, axis=1, keepdims=True)
    P["sw_stitch"] = (stitches(cl - rad * .0158 * .80 + np.array([0, 0, .0158 * 1.12 * .62]), np.array([0, 0, 1.0])), "stitch")
    hub = field(lambda x, y, z: smax(rbox(x / (1 + .9 * (y + .02)), y, z, (0, -.012, -.012), (.069, .058, .030), .024), -(z + .05), .004), (-.10, -.09, -.06), (.10, .08, .04), .0032)
    P["sw_hub"] = (hub, "dash")

    def pad(x, y, z):
        ax = np.abs(x)
        h = .030 - .006 * smoothstep(.07, .17, ax)
        return smax(smax(smax(np.abs(y - .004) - h, ax - .172, .006), .060 - ax, .004), np.abs(z + .010) - .010, .004)
    P["sw_pads"] = (field(pad, (-.18, -.05, -.03), (.18, .05, .01), .0030), "piano")
    low = []
    for s in (-1, 1):
        low.append(tube(curve([(s * .030, -.060, -.010), (s * .046, -.110, -.006), (s * .062, -.160, -.001)], 20), np.linspace(.013, .010, 20), 10, flat=.45, up=(0, 0, 1)))
        low.append(tube(np.stack([s * np.linspace(.062, .171, 24), np.full(24, -.0270), np.full(24, .0012)], 1), .0016, 6))
        low.append(tube(np.stack([s * np.linspace(.062, .171, 24), np.linspace(.0335, .0290, 24), np.full(24, .0012)], 1), .0016, 6))
    P["sw_alu"] = (merge(*low), "trim_alu")
    ic = []                                            # button glyphs drawn as fine lines
    G = {"plus": [[(-1, 0), (1, 0)], [(0, -1), (0, 1)]], "minus": [[(-1, 0), (1, 0)]], "prev": [[(.5, 1), (-.6, 0), (.5, -1)]], "next": [[(-.5, 1), (.6, 0), (-.5, -1)]],
         "ring": [[(np.cos(q), np.sin(q)) for q in np.linspace(0, 2 * np.pi, 22)]], "view": [[(-1.2, -.8), (1.2, -.8), (1.2, .8), (-1.2, .8), (-1.2, -.8)], [(-.1, -.8), (-.1, .8)]],
         "star": [[(-1, 0), (1, 0)], [(-.5, -.87), (.5, .87)], [(-.5, .87), (.5, -.87)]], "voice": [[(-.6, .9), (-.6, -.1), (0, -.6), (.6, -.1), (.6, .9)], [(0, -.6), (0, -1.1)]]}
    for (x, y), g in zip([(sx * xx, yy) for sx in (-1, 1) for xx in (.088, .118, .148) for yy in (.017, -.010)], ("next", "ring", "view", "minus", "prev", "plus", "prev", "voice", "star", "minus", "next", "plus")):
        for ln in G[g]:
            q = np.array(ln, float) * .0036
            ic.append(tube(np.c_[q[:, 0] + x, q[:, 1] + y, np.full(len(q), .0009)], .00046, 6))
    P["sw_icons"] = (merge(*ic), "icon")
    s = .0165; R = .0120; rg = []
    for i in range(4):
        rg.append(tube(np.stack([(i - 1.5) * s + R * np.cos(a), -.010 + R * np.sin(a), np.full(len(a), .0186)], 1), .00125, 8, closed=True, flat=.6))
    P["sw_rings"] = (merge(*rg), "badge")
    e = (np.array([0, 1.0, 0]), np.array([-np.sin(SW_TILT), 0, np.cos(SW_TILT)]), np.array([np.cos(SW_TILT), 0, np.sin(SW_TILT)]))
    out = {k: (place(m, SW_C, e), mt) for k, (m, mt) in P.items()}
    c1 = SW_C - e[2] * .035; c0 = SW_C - e[2] * .20
    out["sw_column"] = (tube([c1, c0], .043, 24), "dash")
    st = []
    for sy, up in ((-1, .008), (1, .008)):
        st.append(tube(curve([SW_C - e[2] * .060 + [0, sy * .04, 0], SW_C - e[2] * .052 + [0, sy * .11, up], SW_C - e[2] * .045 + [0, sy * .175, up + .006]], 16), np.linspace(.010, .008, 16), 8, flat=.6))
    out["sw_stalks"] = (merge(*st), "dash")
    return out


def dashboard():
    P = {}
    # section x,z from windscreen base, over the top, down the face to the knee area
    ny = 120; Y = np.linspace(-.745, .745, ny)
    sec = np.array([(.185, 1.030), (.33, 1.040), (.48, 1.046), (.60, 1.052), (.72, 1.058), (.82, 1.052), (.880, 1.036), (.905, 1.012), (.908, .985), (.898, .958), (.890, .946),
                    (.900, .936), (.922, .920), (.938, .892), (.934, .864), (.910, .840), (.885, .800), (.862, .730), (.83, .62), (.79, .50)])
    n = 104
    V = np.zeros((ny, n, 3))
    for i, y in enumerate(Y):
        s = sec.copy(); e = np.abs(y) / .745
        s[0, 0] += .20 * e ** 3.4; s[1, 0] += .13 * e ** 3.4            # front edge follows the base of the windscreen
        s[:, 0] += .055 * e ** 4                       # wraps toward the doors
        s[:, 1] -= .020 * e ** 5
        c = curve(s, n, sigma=1.1)
        V[i, :, 0], V[i, :, 1], V[i, :, 2] = c[:, 0], y, c[:, 1]
    P["dash"] = (grid_mesh(V, np.array([1.0, 0, .5])), "dash")
    # twin-needle seam along the top pad
    st = []
    for x0 in (.846, .858):
        row = np.array([[np.interp(x0 + .055 * (abs(y) / .745) ** 4, V[i, :30, 0], V[i, :30, k]) if k != 1 else y for k in range(3)] for i, y in enumerate(Y)])
        st.append(stitches(row[2:-2] + [0, 0, .0004], np.array([0, 0, 1.0])))
    P["dash_stitch"] = (merge(*st), "stitch")
    # closed ends, seen when the door is open
    s = sec.copy(); s[:, 0] += .055; s[:, 1] -= .020
    s = s[2:]; cap = np.vstack([curve(s, 60, sigma=1.1), [(.480, .48)]])
    P["dash_caps"] = (merge(*[prism(cap, min(a, b), max(a, b), "xz", .002) for a, b in ((.744, .752), (-.744, -.752))]), "satin_black")
    # ambient contour set into the shadow gap, full width
    y = np.linspace(-.735, .735, 160); e = np.abs(y) / .745
    keep = ~((np.abs(y) < .205) | ((y > .175) & (y < .565)))
    x = .8915 + .055 * e ** 4 + .004; z = .9465 - .020 * e ** 5
    seg = []
    for m in (y < -.170, y > .585):
        seg.append(tube(np.stack([x[m], y[m], z[m]], 1), .0021, 8))
    P["amb_dash"] = (merge(*seg), "ambient")
    # aluminium blade below the contour on the passenger side
    m = y < -.170
    P["blade"] = (tube(np.stack([x[m] + .0365, y[m], z[m] - .040], 1), .0045, 10, flat=2.2), "trim_alu")
    # instrument hood: flat roof with angled cheeks
    out = np.array([(.158, .968), (.176, 1.082), (.206, 1.104), (.534, 1.104), (.564, 1.082), (.582, .968)])[::-1]   # ccw
    inn = offset_poly(out, -.0125); inn[0, 1] = inn[-1, 1] = .968
    fr = []
    for x0, x1, k in ((.800, .958, 0),):
        for i in range(len(out) - 1):
            a, b, c, d = out[i], out[i + 1], inn[i + 1], inn[i]
            q = np.array([a, b, c, d])
            pr = prism(q, x0, x1 - .022 * 0, "yz", .0022); fr.append(pr)
    P["hood"] = (merge(*fr), "dash")
    e = frame(0, np.deg2rad(9))
    P["vc_bezel"] = (place(box((0, 0, -.008), (VC_W + .030, VC_H + .026, .014), .005), VC_C, e), "piano")
    # MMI display: freestanding gloss panel turned to the driver
    em = frame(T.MMI_YAW, T.MMI_TILT); C = np.array(T.MMI_C)
    P["mmi_body"] = (place(box((0, 0, -.0095), (T.MMI_W + .040, T.MMI_H + .034, .017), .0065), C, em), "piano")
    a = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * [(T.MMI_W + .041) / 2, (T.MMI_H + .035) / 2]
    rr = []
    for i in range(4):
        q0, q1 = a[i], a[(i + 1) % 4]; rr.append(np.linspace(q0, q1, 20, endpoint=False))
    p = np.vstack(rr); p = np.c_[p, np.full(len(p), -.010)]
    P["mmi_edge"] = (place(tube(p, .0017, 8, closed=True), C, em), "trim_alu")
    # centre vents + hazard switch
    vt, sl, al = [], [], []
    for s in (-1, 1):
        yc = s * .094
        vt.append(box((.925, yc, .886), (.030, .150, .046), .006))
        for z in np.linspace(.8695, .9025, 5):
            sl.append(box((.9425, yc, z), (.007, .140, .0032), .0012))
        for dy in (-.035, .035):
            sl.append(box((.9445, yc + dy, .886), (.006, .004, .036), .0015))
        # outer vents
        yo = s * .652
        vt.append(box((.960, yo, .990), (.040, .118, .050), .008))
        for z in np.linspace(.972, 1.008, 4):
            sl.append(box((.982, yo, z), (.006, .104, .0036), .0012))
        al.append(tube(curve([(.984, yo - .062, .962), (.987, yo + .062, .962)], 12), .0030, 8))
    P["vents"] = (merge(*vt), "satin_black"); P["slats"] = (merge(*sl), "gloss_black")
    al.append(tube(np.stack([np.full(40, .944), np.linspace(-.178, .178, 40), np.full(40, .8585)], 1), .0034, 10, flat=1.5))
    al.append(tube(np.stack([np.full(40, .944), np.linspace(-.178, .178, 40), np.full(40, .9135)], 1), .0018, 8))
    P["vent_alu"] = (merge(*al), "trim_alu")
    P["hazard"] = (box((.941, 0, .886), (.010, .032, .040), .003), "piano")
    tri = []
    for r0, w in ((.0085, .0011), (.0045, .0008)):
        pts = np.array([[.9466, r0 * np.cos(t), .8850 + r0 * np.sin(t)] for t in np.deg2rad([90, 210, 330])])
        seg = np.vstack([np.linspace(pts[i], pts[(i + 1) % 3], 8, endpoint=False) for i in range(3)])
        tri.append(tube(seg, w, 6, closed=True, up=(1, 0, 0)))
    P["hazard_icon"] = (merge(*tri), "icon_red")
    # climate bar
    P["hvac"] = (box((.940, 0, .827), (.018, .342, .040), .005), "piano")
    ic = []
    for y0 in (-.142, -.112, -.060, -.030, .030, .060, .112, .142):
        ic.append(box((.9493, y0, .8225), (.0006, .0125, .0014))); ic.append(box((.9493, y0, .8265), (.0006, .0070, .0014)))
    P["hvac_icons"] = (merge(*ic), "icon")
    bt = [box((.946, y0, .800), (.012, .040, .012), .003) for y0 in np.linspace(-.135, .135, 7)]
    P["hvac_keys"] = (merge(*bt), "trim_alu")
    # floating console with selector
    con = np.array([(.985, -.085), (.985, .085), (1.12, .108), (1.62, .110), (1.66, .095), (1.66, -.095), (1.62, -.110), (1.12, -.108)])
    P["console"] = (prism(con, .672, .700, "xy", .007), "piano")
    P["console_edge"] = (merge(*[tube(curve([(.990, s * .087, .690), (1.12, s * .110, .690), (1.60, s * .112, .690)], 40), .0032, 8) for s in (-1, 1)]), "trim_alu")
    P["selector"] = (merge(box((1.125, .030, .712), (.070, .036, .022), .008), box((1.225, .030, .705), (.040, .036, .008), .003), lathe([(0, .008), (.016, .008), (.018, .005), (.018, 0)], 40, "z", (1.225, -.040, .700))), "trim_alu")
    P["start_ring"] = (tube(np.stack([1.225 + .0205 * np.cos(np.linspace(0, 2 * np.pi, 50, endpoint=False)), -.040 + .0205 * np.sin(np.linspace(0, 2 * np.pi, 50, endpoint=False)), np.full(50, .7012)], 1), .0011, 6, closed=True), "icon_red")
    P["tunnel"] = (merge(box((1.35, 0, .52), (.75, .23, .20), .04), box((1.56, 0, .735), (.27, .20, .060), .022)), "leather")
    P["floor_in"] = (box((1.65, 0, .37), (2.3, 1.44, .05), .01), "headliner")
    P["bulkhead"] = (box((.52, 0, .685), (.03, 1.46, .63), .01), "headliner")
    return P


def grid_mesh(V, want):
    a, b, _ = V.shape
    P = V.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij"); k = (i * b + j).ravel()
    F = np.vstack([np.stack([k, k + b, k + b + 1], 1), np.stack([k, k + b + 1, k + 1], 1)])
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if np.mean(fn @ want) < 0:
        F = F[:, ::-1]; fn = -fn
    N = np.zeros_like(P)
    for q in range(3):
        np.add.at(N, F[:, q], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return P, F, N


def quad(C, e, w, h, lift):
    p = np.array([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])
    V = C + p[:, :1] * e[0] + p[:, 1:] * e[1] + e[2] * lift
    return (V, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(e[2], (4, 1))), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def door_card(Ys):
    """Inner door furniture for the +y side."""
    yin = lambda x, z: Ys(x, z) - .062
    P = {}
    t = np.linspace(0, 1, 60)
    x = .72 + t * (1.60 - .72)
    P["dc_top"] = (tube(np.stack([x, yin(x, np.full(60, .985)) - .008, np.full(60, .985)], 1), .034, 14, flat=.9), "dash")
    xs_ = np.linspace(.74, 1.58, 80); ys_ = yin(xs_, np.full(80, .985)) - .0395
    P["dc_stitch"] = (stitches(np.stack([xs_, ys_, np.full(80, .985)], 1), np.array([0, -1.0, 0])), "stitch")
    x = .72 + t * (1.49 - .72); z = .925 - .010 * t                     # ends well short of the door's edge: the camera passes close by
    P["dc_amb"] = (tube(np.stack([x, yin(x, z) - .013, z], 1), .0021, 8), "ambient")
    P["dc_blade"] = (tube(np.stack([x, yin(x, z - .035) - .010, z - .035], 1), .0042, 10, flat=2.4), "trim_alu")
    xa = np.linspace(1.02, 1.52, 40); ya = yin(xa, np.full(40, .775))
    P["dc_arm"] = (tube(np.stack([xa, ya - .030, np.full(40, .775)], 1), np.r_[np.linspace(.024, .040, 8), np.full(24, .040), np.linspace(.040, .024, 8)], 14, flat=.62), "leather")
    P["dc_pull"] = (tube(curve([(.855, float(yin(.855, .905)) - .020, .902), (.93, float(yin(.93, .905)) - .034, .902), (1.005, float(yin(1.005, .905)) - .020, .900)], 24), .0080, 10, flat=1.4), "trim_alu")
    P["dc_sw"] = (merge(*[box((1.10 + .032 * i, float(yin(1.1, .775)) - .034, .804), (.022, .022, .010), .003) for i in range(4)]), "trim_alu")
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    xs, zs = .775 + .078 * np.cos(a), .515 + .078 * np.sin(a)
    P["dc_spk"] = (tube(np.stack([xs, yin(xs, zs) - .012, zs], 1), .0040, 8, closed=True, up=(0, 1, 0)), "trim_alu")
    return P


def build(ext, maps):
    """ext: the uncut outer skins (body, doors); maps: surface look-ups."""
    Xf, Ys, Zt = maps
    out = {}

    def put(d, g="cabin"):
        for k, (m, mt) in d.items():
            out[k] = (m, mt, g)
    put(dashboard()); put(steering())
    for nm, yc in (("drv", .370), ("pas", -.370)):
        m, st = seat(yc); out["seat_" + nm] = (m, "leather", "cabin"); out["seam_" + nm] = (st, "stitch", "cabin")
    bench = field(lambda x, y, z: smin(rbox(x, y, z, (2.46, 0, .62), (.24, .66, .085), .06), rbox((x - 2.72) * .94 - (z - .70) * .34, y, (x - 2.72) * .34 + (z - .70) * .94, (0, 0, .26), (.06, .66, .30), .05), .06), (2.15, -.72, .5), (3.02, .72, 1.28), .016)
    out["bench"] = (bench, "leather", "cabin")
    dc = door_card(Ys)
    for k, (m, mt) in dc.items():
        out[k + "_R"] = (m, mt, "door"); out[k + "_L"] = (mirror_y(m), mt, "cabin")
    # inner trim: the outer skin moved inboard, so every opening lines up
    def inner(key, d, xmin=.50, zmin=.30):
        m = ext[key][0]
        a, _ = split(m, xmin - m[0][:, 0]); a, _ = split(a, zmin - a[0][:, 2])
        v, f, n = offset(a, -d); return v, f[:, ::-1].copy(), -n
    for s in ("R", "L"):
        out["in_body_" + s] = (inner("body_" + s, .040), "headliner", "cabin")
        out["in_rdoor_" + s] = (inner("rdoor_" + s, .050), "headliner", "cabin")
        out["in_fdoor_" + s] = (inner("fdoor_" + s, .062), "dash", "door" if s == "R" else "cabin")
    m = ext["fdoor_R"][0]
    # black inner edges start where the painted flanges (12 mm) end, so the two never share a surface
    out["door_edge_R"] = (rim(offset(m, -.0118), .050), "satin_black", "door")
    out["aperture_R"] = (rim(offset(split(ext["body_R"][0], .44 - ext["body_R"][0][0][:, 0])[0], -.0118), .028), "satin_black", "cabin")
    # rear-view mirror and visors
    out["mirror_in"] = (merge(box((1.050, 0, 1.392), (.030, .235, .062), .014, rotm("z", 4)), tube([(1.020, 0, 1.420), (.955, 0, 1.468)], .010, 10), box((.930, 0, 1.448), (.120, .110, .040), .014, rotm("y", -21))), "gloss_black", "cabin")
    out["visors"] = (merge(*[box((1.135, s * .36, 1.492), (.150, .36, .018), .008, rotm("y", -13)) for s in (-1, 1)]), "headliner", "cabin")
    # screens (uv quads)
    em = frame(T.MMI_YAW, T.MMI_TILT); ev = frame(0, np.deg2rad(9))
    scr = {"mmi": quad(np.array(T.MMI_C), em, T.MMI_W, T.MMI_H, 0.0004), "cluster": quad(VC_C, ev, VC_W, VC_H, .0004)}
    return out, scr


if __name__ == "__main__":
    import q4_parts as Q
    h = float(sys.argv[1]); work = sys.argv[2]
    ext, maps, clean = Q.assemble(h)
    pickle.dump(ext, open(work + "/ext.pkl", "wb"))
    cab, scr = build(clean, maps)
    pickle.dump((cab, scr), open(work + "/cabin.pkl", "wb"))
    print("cabin parts", len(cab), "faces", sum(len(q[0][1]) for q in cab.values()), "ext faces", sum(len(q[0][1]) for q in ext.values()))
