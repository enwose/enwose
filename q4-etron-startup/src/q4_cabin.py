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
    return m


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
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    u, v = .1690 * np.cos(a), .1690 * np.sin(a); v = np.where(v < -.155, -.155 + (v + .155) * .45, v)
    P["sw_rim"] = (tube(np.stack([u, v, 0 * u], 1), .0160, 18, closed=True, flat=1.10, up=(0, 0, 1)), "leather")
    cl = np.stack([u, v, 0 * u], 1); cl = np.vstack([cl, cl[:1]]); rad = cl / np.linalg.norm(cl, axis=1, keepdims=True)
    P["sw_stitch"] = (stitches(cl - rad * .0160 * .80 + np.array([0, 0, .0160 * 1.10 * .62]), np.array([0, 0, 1.0])), "stitch")
    # airbag cover: a shield, broad at the top
    HUB = np.array([(-.082, .054), (.082, .054), (.090, .046), (.088, .010), (.052, -.060), (.040, -.066), (-.040, -.066), (-.052, -.060), (-.088, .010), (-.090, .046)])
    def shield(x, y, z):
        q = poly_sdf(HUB, x[:, :, 0], y[:, :, 0], .010)[:, :, None]
        top = .022 - .010 * smoothstep(.020, .056, y) - .012 * smoothstep(-.015, -.066, y) - 8 * .1 * (x ** 2)
        return smax(smax(q, z - top, .008), -(z + .035), .004)
    P["sw_hub"] = (field(shield, (-.095, -.072, -.036), (.095, .060, .026), .0028), "dash")
    PAD = np.array([(.060, .046), (.092, .044), (.128, .036), (.160, .018), (.163, .000), (.060, -.004)])
    P["sw_pads"] = (field(lambda x, y, z: smax(poly_sdf(PAD, np.abs(x[:, :, 0]), y[:, :, 0], .004)[:, :, None], np.abs(z + .010) - .010, .004), (-.168, -.012, -.024), (.168, .052, .004), .0030), "piano")
    # the bright lower spokes: one frame that loops out to the rim on each side
    OUT = np.array([(0, -.084), (.046, -.084), (.098, -.103), (.120, -.112), (.133, -.108), (.166, -.022), (.164, -.010), (.156, -.004), (0, -.004)])
    INN = np.array([(.078, -.012), (.146, -.012), (.152, -.019), (.150, -.028), (.124, -.088), (.113, -.092), (.050, -.066), (.052, -.056)])
    def frame_(x, y, z):
        ax, yy = np.abs(x[:, :, 0]), y[:, :, 0]; q = np.maximum(poly_sdf(OUT, ax, yy, .004), -poly_sdf(INN, ax, yy, .003))[:, :, None]
        return smax(q, np.abs(z + .004) - .0065, .0045)
    P["sw_alu"] = (field(frame_, (-.170, -.116, -.012), (.170, .000, .004), .0024), "sw_silver")
    P["sw_badge"] = (merge(box((0, -.0755, .0035), (.030, .0085, .0024), .001)), "gloss_black")
    P["sw_badge_red"] = (box((-.0105, -.0755, .0043), (.0085, .0080, .0018), .0006), "red")
    P["sw_badge_s"] = (tube(curve([(.0075, -.0728, .0052), (.0035, -.0724, .0052), (.0010, -.0740, .0052), (.0040, -.0755, .0052), (.0070, -.0770, .0052), (.0045, -.0786, .0052), (.0000, -.0782, .0052)], 30), .00075, 6), "chrome")
    # fine ribs on the touch pads
    rb = []
    for sg in (-1, 1):
        for y0 in (.033, .021, .009):
            rb.append(tube(np.stack([sg * np.linspace(.096, .150 - .10 * max(y0 - .020, 0) * 9, 12), y0 - .06 * (np.linspace(.096, .150, 12) - .096), np.full(12, .0004)], 1), .0007, 6))
    P["sw_ribs"] = (merge(*rb), "gloss_black")
    ic = []                                            # button glyphs drawn as fine lines
    G = {"plus": [[(-1, 0), (1, 0)], [(0, -1), (0, 1)]], "minus": [[(-1, 0), (1, 0)]], "prev": [[(.5, 1), (-.6, 0), (.5, -1)]], "next": [[(-.5, 1), (.6, 0), (-.5, -1)]],
         "ring": [[(np.cos(q), np.sin(q)) for q in np.linspace(0, 2 * np.pi, 22)]], "view": [[(-1.2, -.8), (1.2, -.8), (1.2, .8), (-1.2, .8), (-1.2, -.8)], [(-.1, -.8), (-.1, .8)]],
         "star": [[(-1, 0), (1, 0)], [(-.5, -.87), (.5, .87)], [(-.5, .87), (.5, -.87)]], "voice": [[(-.6, .9), (-.6, -.1), (0, -.6), (.6, -.1), (.6, .9)], [(0, -.6), (0, -1.1)]]}
    for (x, y), g in zip([(sx * xx, yy) for sx in (-1, 1) for xx in (.088, .118, .148) for yy in (.027, .009)], ("next", "ring", "view", "minus", "prev", "plus", "prev", "voice", "star", "minus", "next", "plus")):
        for ln in G[g]:
            q = np.array(ln, float) * .0030
            ic.append(tube(np.c_[q[:, 0] + x, q[:, 1] + y, np.full(len(q), .0009)], .00046, 6))
    P["sw_icons"] = (merge(*ic), "icon")
    s = .0165; R = .0120; rg = []
    for i in range(4):
        rg.append(tube(np.stack([(i - 1.5) * s + R * np.cos(a), -.004 + R * np.sin(a), np.full(len(a), .0222) - .8 * ((i - 1.5) * s + R * np.cos(a)) ** 2], 1), .00125, 8, closed=True, flat=.6))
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
        s[:, 0] += (.055 if y > 0 else .010) * e ** 4                       # wraps toward the driver's door
        s[:, 1] -= .020 * e ** 5
        c = curve(s, n, sigma=1.1)
        V[i, :, 0], V[i, :, 1], V[i, :, 2] = c[:, 0], y, c[:, 1]
    P["dash"] = (grid_mesh(V, np.array([1.0, 0, .5])), "dash")
    # closed ends, seen when the door is open
    s = sec.copy(); s[:, 0] += .055; s[:, 1] -= .020
    s = s[2:]; cap = np.vstack([curve(s, 60, sigma=1.1), [(.480, .48)]])
    P["dash_caps"] = (merge(*[prism(cap, min(a, b), max(a, b), "xz", .002) for a, b in ((.744, .752), (-.744, -.752))]), "satin_black")
    # ------- the Q4's dashboard front, laid out from photographs of a right-hand-drive 2022 S line.
    # Stations along y: door .. passenger vents .. slanted joint .. screen .. centre vent .. instruments
    em = frame(T.MMI_YAW, T.MMI_TILT); C = np.array(T.MMI_C)
    front = lambda y: np.interp(y, [-.745, -.205, -.150, .160, .235], [.942, .9675, .9690, .9335, .9250])               # x of the front plane at screen height
    y = np.linspace(-.742, .166, 150)
    # broad aluminium wedge over the vents and the screen, running out to a point beside the instruments
    lip = np.interp(y, [-.745, -.215, -.158, .166], [1.040, 1.0440, 1.0655, 1.0665]); d = np.interp(y, [-.745, -.08, .166], [.170, .165, .012]); x0 = front(y) + .012
    rows = [(x0 - .020, lip - .001), (x0 - .002, lip - .001), (x0, lip + .001), (x0 - .0015, lip + .0065), (x0 - .004, lip + .0085), (x0 - .35 * d, np.maximum(lip + .0125, 1.0640) + .002), (x0 - .75 * d, np.maximum(lip + .0145, 1.0705)), (x0 - d, np.maximum(lip + .013, 1.0700)), (x0 - d - .010 * smoothstep(.166, .10, y), lip - .001 - (lip - 1.046) * smoothstep(.166, .10, y))]
    P["wedge"] = (grid_mesh(np.stack([np.stack([a, y, b], 1) for a, b in rows], 1), np.array([.4, 0, 1.0])), "wedge")
    P["wedge_end"] = (prism([(a[-1], b[-1]) for a, b in rows] , y[-1] - .002, y[-1], "xz", .0008), "wedge")
    # the screen lies flush in a black glass panel whose left end is cut at a slant
    pan = np.array([(-.150, -.0665), (.156, -.0665), (.158, .0725), (-.158, .0725), (-.206, .0510)])
    P["mmi_body"] = (place(prism(pan, -.030, -.0004, "xy", .0012), C, em), "piano")
    e_ = [(-.2075, .0508, .0008), (-.1510, -.0672, .0008)]
    P["mmi_edge"] = (place(merge(tube(np.linspace(e_[0], e_[1], 24), .0014, 8), tube(np.linspace((-.151, -.0675, .0004), (.157, -.0675, .0004), 40), .0009, 6)), C, em), "trim_alu")
    # gloss band below, with the light line along its lower edge
    y = np.linspace(-.742, .738, 250); e2 = .055 * (np.maximum(y, 0) / .745) ** 4; xf = np.where(y < .235, front(y), np.interp(y, [.235, .54], [.9250, .934]) + e2) + .004; top = np.interp(y, [-.745, -.200, -.146, .240, .54, .738], [.9640, .9620, .9235, .9235, .936, .936]); low = np.interp(y, [-.745, -.160, .240, .54], [.9010, .8930, .8980, .9010])
    rows = [(xf - .035, top - .001), (xf + .000, top - .001), (xf + .0015, top - .003), (xf + .010, low + .006), (xf + .010, low + .002), (xf + .006, low), (xf - .060, low + .006)]
    P["decor"] = (grid_mesh(np.stack([np.stack([a, y, b], 1) for a, b in rows], 1), np.array([1.0, 0, .2])), "decor")
    amb = [tube(np.stack([xf + .0088, y, low - .0004], 1), .0019, 8)]
    P["amb_dash"] = (merge(*amb), "ambient")
    # passenger vents: long slats, one of them bright, ending along the slant
    vt, sl, al = [], [], []
    pl = lambda y, z, dx: np.array([float(front(y)) + dx, y, z])
    yr = lambda z: np.interp(z, [.9640, 1.0430], [-.166, -.2060])
    q = np.array([(-.736, .9625), (-.166, .9625), (-.206, 1.0430), (-.736, 1.0400)])
    bk = np.array([[*pl(a, b, -.030)] for a, b in q]); vt.append((bk, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([1.0, 0, 0], (4, 1))))
    for i, z in enumerate((.9735, .9875, 1.0015, 1.0155, 1.0295)):
        ys = np.linspace(-.732, yr(z) - .004, 60); hi = i == 2
        (al if hi else sl).append(tube(np.stack([front(ys) - (.001 if hi else .003), ys, np.full(60, z)], 1), .0034 if hi else .0040, 8, flat=.40 if hi else .30, up=(0, 0, 1)))
        if not hi: al.append(tube(np.stack([front(ys) + .0012, ys, np.full(60, z)], 1), .00055, 6))
    for yy in (-.64, -.55, -.46, -.37, -.28):
        sl.append(tube([pl(yy, .964, -.012), pl(yy, 1.040, -.012)], .0022, 6))
    al.append(box((*pl(-.47, 1.0015, .003)[:2], 1.0015), (.006, .020, .009), .002))
    # centre vent beside the screen, framed by a bright bracket
    y0, y1 = .168, .232; xc = float(front(.20))
    vt.append(box((xc - .024, .199, .992), (.020, .070, .110), .003))
    for z in (.950, .964, .978, .992, 1.006, 1.020, 1.034): sl.append(box((xc - .006, (y0 + y1) / 2, z), (.012, y1 - y0, .0030), .001))
    al.append(tube(np.array([(xc + .002, y0 - .002, 1.012), (xc + .002, y1 - .008, 1.010), (xc + .002, y1 - .001, 1.002), (xc + .002, y1 - .004, .974), (xc + .002, y0 - .002, .977)]), .0021, 8, flat=.8))
    # driver's outer vent
    yo = .640; xo = .972
    vt.append(box((xo - .018, yo, .985), (.026, .150, .092), .006))
    for z in (.952, .968, .984, 1.000, 1.016): sl.append(box((xo - .002, yo, z), (.010, .128, .0032), .001))
    al.append(tube(np.array([(xo + .006, yo + .058, 1.004), (xo + .006, yo - .056, 1.002), (xo + .006, yo - .064, .992), (xo + .006, yo - .050, .966), (xo + .006, yo + .058, .969)]), .0024, 8, flat=.8))
    al.append(tube(np.array([(xo + .002, yo - .078, .945), (xo + .002, yo - .066, 1.030), (xo + .002, yo + .078, 1.036)]), .0020, 8))
    P["vents"] = (merge(*vt), "satin_black"); P["slats"] = (merge(*sl), "gloss_black"); P["vent_alu"] = (merge(*al), "trim_alu")
    # instruments: six-sided surround that tapers in to the glass, under a flat brow
    yc, zc = VC_C[1], VC_C[2] + .002
    H6 = lambda a, b, h, k=0.0: np.array([(yc - a, zc + k), (yc - b, zc + h), (yc + b, zc + h), (yc + a, zc + k), (yc + b, zc - h), (yc - b, zc - h)])
    def ring_(p0, x0_, p1, x1_, want):
        out_ = []
        for i in range(6):
            j = (i + 1) % 6; V_ = np.array([[x0_, *p0[i]], [x0_, *p0[j]], [x1_, *p1[j]], [x1_, *p1[i]]]); fn = np.cross(V_[1] - V_[0], V_[2] - V_[0]); F_ = np.array([[0, 1, 2], [0, 2, 3]])
            w = np.array([want[0], *(want[1] * (V_[:, 1:].mean(0) - [yc, zc]))])
            if fn @ w < 0: F_ = F_[:, ::-1]; fn = -fn
            out_.append((V_, F_, np.tile(fn / np.linalg.norm(fn), (4, 1))))
        return merge(*out_)
    A, B_, D_, E_ = H6(.166, .134, .071), H6(.154, .125, .063), H6(.146, .119, .057), H6(.140, .116, .052)
    P["hood"] = (merge(ring_(H6(.172, .138, .076), .800, H6(.172, .138, .076), .952, (0, 1)), ring_(H6(.172, .138, .076), .952, A, .958, (.6, .4)), ring_(A, .958, B_, .956, (1, 0))), "dash")
    P["hood_in"] = (merge(ring_(B_, .956, D_, .944, (.4, -1)), ring_(D_, .944, E_, .9215, (.3, -1))), "satin_black")
    P["vc_back"] = (prism(E_, .912, .9190, "yz", .0), "piano")
    br = np.array([(yc - .170, zc + .064), (yc - .122, zc + .093), (yc + .122, zc + .093), (yc + .170, zc + .064), (yc + .160, zc + .060), (yc + .116, zc + .081), (yc - .116, zc + .081), (yc - .160, zc + .060)])
    P["brow"] = (merge(*[prism(np.array([br[i], br[i + 1], br[6 - i], br[7 - i]]), .790, .984 - .010 * (i != 1), "yz", .0016) for i in range(3)]), "dash")
    # climate bar: small keys under a row of read-outs
    hy, hz = T.HV_Y, T.HV_Z
    P["hvac"] = (box((.930, hy, hz), (.020, .262, .030), .004), "piano")
    ic = []
    for y0 in (-.120, -.100, -.044, -.022, .022, .044, .100, .120):
        ic.append(box((.9402, hy + y0, hz + .0050), (.0006, .0090, .0010))); ic.append(box((.9402, hy + y0, hz + .0080), (.0006, .0055, .0010)))
    P["hvac_icons"] = (merge(*ic), "icon")
    P["hvac_keys"] = (merge(*[box((.9425, hy + y0, hz - .0095), (.012, .0265, .0085), .002) for y0 in np.linspace(-.1125, .1125, 9)]), "satin_black")
    P["hvac_edge"] = (merge(*[box((.9484, hy + y0, hz - .0060), (.0012, .0245, .0010)) for y0 in np.linspace(-.1125, .1125, 9)]), "trim_alu")
    # floating console: a gloss plate sloping down from the dashboard, edged in aluminium, with the gear selector
    ca = np.deg2rad(24); K = (np.array([0, 1.0, 0]), np.array([-np.cos(ca), 0, np.sin(ca)]), np.array([np.sin(ca), 0, np.cos(ca)])); K0 = np.array([1.085, 0, .762])
    pl_ = np.array([(-.066, -.128), (.066, -.128), (.084, -.112), (.100, .150), (-.100, .150), (-.084, -.112)])
    P["console"] = (place(prism(pl_, -.016, 0, "xy", .003), K0, K), "piano")
    ed_ = curve([(-.102, .150, -.004), (-.0865, -.112, -.004), (-.0675, -.1305, -.004), (.0675, -.1305, -.004), (.0865, -.112, -.004), (.102, .150, -.004)], 90)
    P["console_edge"] = (place(tube(ed_, .0052, 10, flat=.9), K0, K), "trim_alu")
    P["sel_frame"] = (place(merge(prism(np.array([(-.017, -.098), (.017, -.098), (.023, -.080), (.020, .036), (-.020, .036), (-.023, -.080)]), .0005, .0050, "xy", .002)), K0, K), "trim_alu")
    P["sel_in"] = (place(merge(prism(np.array([(-.012, -.088), (.012, -.088), (.016, -.074), (.014, .029), (-.014, .029), (-.016, -.074)]), .003, .0058, "xy", .001)), K0, K), "piano")
    P["selector"] = (place(merge(box((0, -.066, .012), (.026, .022, .014), .005), box((0, .018, .0068), (.020, .012, .003), .001)), K0, K), "trim_alu")
    lt = [box((0, y0, .0061), (.0050, .0008, .0004)) for y0 in (-.044, -.030, -.016)]
    a = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    lt.append(tube(np.stack([-.052 + .0125 * np.cos(a), -.004 + .0125 * np.sin(a), 0 * a + .0006], 1), .0007, 6, closed=True)); lt += [box((-.052, -.004 + k, .0006), (.012 - abs(k) * .3, .0011, .0004)) for k in (-.003, .003)]
    lt.append(tube(np.stack([.052 + .0135 * np.cos(a), -.004 + .0135 * np.sin(a), 0 * a + .0006], 1), .0004, 6, closed=True))
    P["console_icons"] = (place(merge(*lt), K0, K), "icon")
    tri = np.array([(.0085 * np.cos(t), .080 + .0085 * np.sin(t), .0008) for t in np.deg2rad([90, 210, 330])])
    P["hazard_icon"] = (place(tube(np.vstack([np.linspace(tri[i], tri[(i + 1) % 3], 8, endpoint=False) for i in range(3)]), .0011, 6, closed=True), K0, K), "icon_red")
    # stainless pedals
    P["pedals"] = (merge(box((.900, .285, .47), (.012, .080, .060), .008, rotm("y", -28)), box((.905, .400, .46), (.012, .042, .105), .008, rotm("y", -24))), "trim_alu")
    P["tunnel"] = (merge(box((1.42, 0, .50), (.62, .23, .22), .04), box((1.56, 0, .735), (.32, .190, .070), .024)), "leather")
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
        out["seat_" + nm] = (seat(yc), "leather", "cabin")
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
