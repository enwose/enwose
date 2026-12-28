"""Trim the body skin into real parts: panels, glass, lamps, grille, doors, wheels, brightwork."""
import numpy as np, pickle, sys, time
from geom import *
import q4_body as B
from q4_body import WB, ZW, RA

GAP = 0.0019


def mir(poly, axis):
    """Mirror a half outline across the centreline, dropping points that sit on it."""
    a = poly[np.abs(poly[:, axis]) > 1e-6]
    k = np.ones(2); k[axis] = -1
    return np.vstack([a, a[::-1] * k])


def region_side(m, poly, r=0.02, ymin=0.35):
    v = m[0]
    s = poly_sdf(poly, v[:, 0], v[:, 2], r)
    return np.where(v[:, 1] > ymin, s, 1.0)


def region_front(m, poly, r=0.012, xmax=-0.25):
    v = m[0]
    p = mir(poly, 0) if poly[0][0] == 0.0 else poly
    s = poly_sdf(p, v[:, 1], v[:, 2], r)
    return np.where(v[:, 0] < xmax, s, 1.0)


def arch_s(v, c, r):
    x, z = v[:, 0] - c[0], v[:, 2] - c[1]
    d = np.where(z > 0, np.hypot(x, z), np.abs(x)) - r
    return np.where(v[:, 1] > 0.45, d, 1.0)


def region_lamp(m):
    """Headlamp outline: its inner part is defined from the front, its wrap onto the wing from the side."""
    v = m[0]
    s = np.maximum(poly_sdf(B.LAMP_F, v[:, 1], v[:, 2], 0.008), poly_sdf(B.LAMP_S, v[:, 0], v[:, 2], 0.008))
    return np.where(v[:, 0] < -0.25, s, 1.0)


WSCREEN = np.array([(0.0, .98), (0.780, .98), (0.768, 1.060), (0.756, 1.105), (0.744, 1.150), (0.730, 1.200), (0.716, 1.250), (0.700, 1.300), (0.685, 1.350), (0.669, 1.400), (0.655, 1.445),
                    (0.644, 1.478), (0.50, 1.4865), (0.30, 1.4975), (0.0, 1.503)])                # outer edge of the black border; the bottom is set by the cowl
RSCREEN = np.array([(0.0, 1.172), (0.600, 1.172), (0.632, 1.184), (0.592, 1.300), (0.560, 1.352), (0.500, 1.385), (0.0, 1.392)])
BONNET = np.array([(-0.786, 0.0), (-0.781, 0.20), (-0.764, 0.38), (-0.738, 0.468), (-0.600, 0.662), (-0.540, 0.728), (-0.500, 0.750), (-0.400, 0.770), (-0.300, 0.785), (-0.200, 0.797), (-0.100, 0.805), (0.0, 0.809),
                   (0.115, 0.811), (0.188, 0.785), (0.226, 0.717), (0.200, 0.682), (0.153, 0.625), (0.108, 0.530), (0.080, 0.400), (0.062, 0.200), (0.0585, 0.0)])
PANO = np.array([(1.170, 0.0), (1.182, 0.400), (1.230, 0.452), (2.400, 0.432), (2.452, 0.385), (2.460, 0.0)])
BUMPER_F = np.array([(-1.1, .10), (-0.201, .10), (-0.201, .766), (-0.354, .914), (-0.50, .872), (-1.1, .872)])
BUMPER_R = np.array([(3.096, .10), (3.096, .728), (3.188, .777), (3.302, .940), (3.50, .955), (3.90, .975), (3.90, .10)])
LIP_Y = ([0, .655, .735, .800, .855, 1.0], [.2430, .2430, .2460, .2560, .2660, .2700])        # lower edge of the painted front lip


def fcut(z):
    """Front edge of the driver's window frame; the fixed corner piece sits ahead of it."""
    return np.interp(z, [1.08, 1.104, 1.217, 1.30], [.540, .547, .596, .635])


def bcut(z):
    return np.interp(z, B.B_CUT[:, 1], B.B_CUT[:, 0])


def build(h=0.008):
    F, xs, ys, zs = B.body_field(h)
    Xf, Ys, Zt = B.maps(F, xs, ys, zs)
    m = B.skin_of(F, xs, ys, zs)
    P, clean = {}, {}
    # wheel arches
    for c in B.ARCHES:
        _, m = split(m, arch_s(m[0], c, RA))

    def near_arch(p):
        d = np.full(len(p), False)
        for c in B.ARCHES:
            x, z = p[:, 0] - c[0], p[:, 2] - c[1]
            r = np.where(z > 0, np.hypot(x, z), np.abs(x))
            d |= (np.abs(r - RA) < 0.01) & (p[:, 1] > 0.45)
        return ~d
    P["arch_lip"] = rim(m, 0.055, direction=(0, -1, 0), skip=near_arch)

    # ---------------- side glass, its bright surround, black posts
    glass, m = split(m, region_side(m, B.DLO, 0.016, 0.40))
    trim, m = split(m, region_side(m, B.DLO, 0.016, 0.40) - 0.0135)
    trim = offset(trim, 0.0025); trim = merge(trim, rim(trim, 0.008))
    side_of = lambda q: np.maximum(q[0][:, 0] - bcut(q[0][:, 2]), fcut(q[0][:, 2]) - q[0][:, 0])        # negative: belongs to the front door
    belt, trim = split(trim, trim[0][:, 2] - np.interp(trim[0][:, 0], [.40, .65, .89, 1.34, 1.63, 2.47, 2.85, 2.90], [1.112, 1.102, 1.094, 1.115, 1.124, 1.153, 1.165, 1.175]) - .001)
    P["trim_belt_f"], P["trim_belt"] = split(belt, side_of(belt)); P["trim_dlo_f"], P["trim_dlo"] = split(trim, side_of(trim))
    v = glass[0]
    corner, glass = split(glass, v[:, 0] - fcut(v[:, 2]))
    pil, glass = split(glass, np.minimum(poly_sdf(B.B_POST, glass[0][:, 0], glass[0][:, 2]), poly_sdf(B.C_POST, glass[0][:, 0], glass[0][:, 2])))
    pil = merge(pil, rim(pil, 0.006))
    P["pillars_f"], P["pillars"] = split(pil, side_of(pil)); P["pillars"] = merge(P["pillars"], corner)
    gf, gr = split(glass, glass[0][:, 0] - bcut(glass[0][:, 2]))
    P["glass_fr_door"] = offset(gf, -0.004); P["glass_side"] = offset(gr, -0.004)

    # ---------------- cowl, windscreen, rear screen, roof glass
    v = m[0]; ay = np.abs(v[:, 1])
    edge = lambda q: B.COWL_LINE(np.abs(q[:, 1]))
    ws = np.maximum.reduce([poly_sdf(mir(WSCREEN, 0), v[:, 1], v[:, 2], 0.016), edge(v) + 0.030 - v[:, 0], v[:, 0] - 1.30])
    g, m = split(m, ws)
    v = g[0]; g, frame = split(g, poly_sdf(mir(WSCREEN, 0), v[:, 1], v[:, 2], 0.016) + 0.024)
    P["glass_ws"] = offset(g, -0.002); P["ws_border"] = offset(frame, -0.002)
    v = m[0]; ay = np.abs(v[:, 1])
    cw = np.maximum.reduce([edge(v) + 0.002 - v[:, 0], ay - 0.757, v[:, 2] - 1.112, v[:, 0] - 0.42])
    P["cowl"], m = split(m, cw)
    v = m[0]
    g, m = split(m, np.where((v[:, 0] > 3.05) & (v[:, 2] > 1.05), poly_sdf(mir(RSCREEN, 0), v[:, 1], v[:, 2], 0.02), 1.0))
    P["glass_rear"] = offset(g, -0.003)
    v = m[0]
    g, m = split(m, np.where(v[:, 2] > 1.45, poly_sdf(mir(PANO, 1), v[:, 0], v[:, 1], 0.03), 1.0))
    P["glass_roof"] = offset(g, -0.002)

    # ---------------- front end
    g, m = split(m, region_front(m, B.GRILLE, 0.014))
    P["grille_back"] = offset(g, -0.030)
    fr, m = split(m, region_front(m, B.GRILLE_O, 0.018))
    P["grille_frame"] = merge(offset(fr, 0.003), rim(offset(fr, 0.003), 0.034))
    lp, m = split(m, region_lamp(m))
    P["lamp_back"] = offset(lp, -0.052); P["lamp_lens"] = offset(lp, 0.0005); P["lamp_rim"] = rim(lp, 0.052)
    g, m = split(m, region_front(m, B.MASK, 0.004))                                         # gloss mask between grille and lamps, running on as a slim line under the fold
    P["mask"] = offset(g, -0.0025)
    ik, m = split(m, region_front(m, B.VENT, 0.010))
    P["vent_back"] = offset(ik, -0.055); P["vent_rim"] = rim(ik, 0.055)
    g, m = split(m, region_front(m, B.VENT_BLADE, 0.004))
    P["vent_blade"] = merge(offset(g, 0.004), rim(offset(g, 0.004), 0.010))
    ik, m = split(m, region_front(m, B.INTAKE, 0.008))
    P["intake_back"] = offset(ik, -0.070); P["intake_rim"] = rim(ik, 0.070)

    # ---------------- tail lamp blade, lower satin trim
    v = m[0]
    g, m = split(m, np.where(v[:, 0] > 3.0, poly_sdf(B.TAIL, v[:, 0], v[:, 2], 0.006), 1.0))
    P["tail_lens"] = offset(g, 0.001)
    v = m[0]
    zc = np.where(v[:, 0] < 0.2, np.where(v[:, 0] < -0.55, np.interp(np.abs(v[:, 1]), *LIP_Y), .270), np.where(v[:, 0] > 2.5, .300, B.Z_SILL(v[:, 0])))
    g, m = split(m, v[:, 2] - zc)
    P["lower_trim"] = offset(g, -0.003); P["lower_rim"] = rim(m, 0.010, skip=lambda p: p[:, 2] > 0.36)

    # ---------------- shut lines (true gaps)
    def cut(mm, sfun, gap=GAP):
        a, rest = split(mm, sfun(mm) + gap)
        _, b = split(rest, sfun(rest) - gap)
        return a, b
    P["bonnet"], m = cut(m, lambda q: np.where((q[0][:, 2] > 0.84) & (q[0][:, 0] < 0.35), poly_sdf(mir(BONNET, 1), q[0][:, 0], q[0][:, 1], 0.030), 1.0))
    P["bonnet_rim"] = rim(P["bonnet"], 0.010)
    clean["fdoor"], m = cut(m, lambda q: region_side(q, B.FDOOR, 0.012, 0.45))
    clean["rdoor"], m = cut(m, lambda q: region_side(q, B.RDOOR, 0.012, 0.45))
    clean["body"] = m                                                                         # clean skins are reused for the inner trim
    joint = lambda q: np.where((q[0][:, 1] > 0.6) & (q[0][:, 0] > 0.42) & (q[0][:, 0] < 2.36), q[0][:, 2] - B.Z_CLAD(q[0][:, 0]), 1.0)
    for k in ("fdoor", "rdoor"):                                                              # sill moulding, a separate piece on each door
        lo, up = cut(clean[k], joint, 0.0013)
        P[k] = up; P[k + "_low"] = offset(lo, 0.0015)
        P[k + "_rim"] = merge(rim(up, 0.012), rim(P[k + "_low"], 0.012))
    lo, m = cut(m, joint, 0.0013)
    P["body_low"] = offset(lo, 0.0015)
    P["bumper_f"], m = cut(m, lambda q: np.where((q[0][:, 0] < -0.1) & (q[0][:, 2] < 0.95), poly_sdf(BUMPER_F, q[0][:, 0], q[0][:, 2]), 1.0), 0.0014)
    P["bumper_r"], m = cut(m, lambda q: np.where((q[0][:, 0] > 3.0) & (q[0][:, 2] < 0.99), poly_sdf(BUMPER_R, q[0][:, 0], q[0][:, 2]), 1.0), 0.0014)
    P["body"] = m
    P["body_rim"] = merge(rim(m, 0.012), rim(P["bumper_f"], 0.012), rim(P["bumper_r"], 0.012), rim(P["body_low"], 0.012))
    # charging flap: right-hand rear wing only
    ff, wing = cut(m, lambda q: np.where((q[0][:, 1] > 0.5) & (q[0][:, 0] > 2.6), poly_sdf(B.FLAP, q[0][:, 0], q[0][:, 2], 0.012), 1.0), 0.0014)
    right = {"flap": merge(ff, rim(ff, 0.010)), "body": wing}
    P = {k: q for k, q in P.items() if len(q[1])}
    return P, right, clean, (Xf, Ys, Zt)


def rings(center, D, thick, ny=1.0, depth=0.5, seg=96, tseg=14):
    """Four interlocked rings lying in the local y-z plane, facing -x."""
    s = 0.624 * D
    R = (D - thick) / 2
    parts = []
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for i in range(4):
        cy = (i - 1.5) * s
        path = np.stack([np.zeros(seg), cy + R * np.cos(a), R * np.sin(a)], 1)
        parts.append(tube(path, thick / 2, tseg, closed=True, flat=1.0, up=(1, 0, 0)))
    v, f, n = merge(*parts)
    v = v * [depth, 1, 1]; n = n / [depth, 1, 1]; n /= np.linalg.norm(n, axis=1, keepdims=True)
    return v + np.asarray(center, float), f, n


def disc(c, r, depth=0.006):
    """Small round sensor or lens facing forward."""
    v, f, n = lathe([(0, depth), (r * .55, depth), (r * .60, depth * .4), (r * .82, depth * .4), (r * .88, depth), (r, depth * .8), (r, 0)], 28, "x")
    return v * [-1, 1, 1] + np.asarray(c, float), f[:, ::-1].copy(), n * [-1, 1, 1]


def front_details(maps):
    Xf, Ys, Zt = maps
    P = {}
    # closed Singleframe: upright blades following the nose
    slats = []
    gp = mir(B.GRILLE, 0)
    for y in np.arange(-0.4914, 0.4920, 0.0234):
        zz = np.linspace(0.502, 0.838, 60)
        ins = poly_sdf(gp, np.full_like(zz, y), zz, 0.014) < -0.004
        if ins.sum() < 4:
            continue
        zz = np.linspace(zz[ins][0], zz[ins][-1], 26)
        x = Xf(np.full_like(zz, y), zz) + 0.012
        slats.append(tube(np.stack([x, np.full_like(zz, y), zz], 1), 0.0042, 8, up=(0, 1, 0), flat=2.0))
    P["grille_slats"] = merge(*slats)
    # rings on their black carrier, wrapped onto the nose; radar and camera below
    zc = 0.775
    v, f, n = rings((0, 0, 0), 0.107, 0.0122, depth=0.75)
    v = v + [0, 0, zc]
    v[:, 0] += Xf(np.abs(v[:, 1]), np.full(len(v), zc)) - 0.012
    P["rings_front"] = (v, f, n)
    ph = np.linspace(0, 2 * np.pi, 90, endpoint=False); se = lambda c, e: np.sign(c) * np.abs(c) ** e
    yy, zz = 0.170 * se(np.cos(ph), .55), zc + 0.0625 * se(np.sin(ph), .75)
    V, Fc = [], []
    for k, (q, d) in enumerate(((1.0, .010), (1.0, -.0005), (.96, -.003), (.5, -.003), (0.0, -.003))):
        V.append(np.stack([Xf(np.abs(yy * q), zc + (zz - zc) * q) + d, yy * q, zc + (zz - zc) * q], 1))
    V = np.vstack(V); m = len(ph)
    for k in range(4):
        i = np.arange(m); j = (i + 1) % m
        Fc += [np.stack([k * m + i, k * m + j, (k + 1) * m + j], 1), np.stack([k * m + i, (k + 1) * m + j, (k + 1) * m + i], 1)]
    Fc = np.vstack(Fc); N_ = np.tile([-1.0, 0, 0], (len(V), 1)); N_[:m] = N_[m:2 * m] = np.stack([0 * ph, np.cos(ph), np.sin(ph)], 1)
    fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]); fl = np.sum(fn * N_[Fc[:, 0]], 1) < 0; Fc[fl] = Fc[fl][:, ::-1]
    P["badge_plate"] = (V, Fc, N_)
    x0 = lambda y, z: float(np.ravel(Xf(abs(y), z))[0])
    P["sensors"] = merge(disc((x0(0, .703), 0, .703), .0125), *[disc((x0(y, .387) + .012, y, .387), .017) for y in (-.287, .287)])
    # lower intake: three bars and paired ribs set back in the opening
    ip = mir(B.INTAKE, 0); bars = []
    for z in (0.329, 0.367, 0.407):
        yy = np.linspace(-0.68, 0.68, 120); ins = poly_sdf(ip, yy, np.full_like(yy, z), 0.008) < -0.002
        yy = np.linspace(yy[ins][0], yy[ins][-1], 70)
        bars.append(tube(np.stack([Xf(np.abs(yy), np.full_like(yy, z)) + 0.020, yy, np.full_like(yy, z)], 1), 0.0052, 8, flat=.9))
    for y in (.065, .125, .255, .318, .470, .560):
        for sg in (-1, 1):
            zz = np.linspace(0.300, 0.436, 40); ins = poly_sdf(ip, np.full_like(zz, sg * y), zz, 0.008) < 0.0
            zz = np.linspace(zz[ins][0], zz[ins][-1], 12)
            bars.append(tube(np.stack([Xf(np.full_like(zz, y), zz) + 0.036, np.full_like(zz, sg * y), zz], 1), 0.0042, 6, up=(0, 1, 0), flat=1.6))
    P["intake_bars"] = merge(*bars)
    return P


def lamp_details(maps):
    """Right-hand lamp (y>0): comb of small light segments, solid bar, second comb, projectors below."""
    Xf, Ys, Zt = maps
    P = {}
    def on(y, z, d):
        y, z = np.asarray(y, float), np.asarray(z, float)
        return np.stack([Xf(y, z) + d, y, z], -1)
    top = lambda y: np.interp(y, [.452, .730, .825, .87], [.879, .930, .950, .955])

    def blade(y0, y1, drop, half, d=0.012):          # flat light strip that follows the lens, drop below the top edge
        y = np.linspace(y0, y1, max(2, int((y1 - y0) / .012) + 1)); z = top(y) - drop
        a, b = on(y, z + half, d), on(y, z - half, d)
        m = len(y); V = np.vstack([a, b]); i = np.arange(m - 1)
        F_ = np.vstack([np.stack([i, i + 1, i + 1 + m], 1), np.stack([i, i + 1 + m, i + m], 1)])
        t = np.gradient((a + b) / 2, axis=0); n = np.cross(t, a - b); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n *= np.where(n[:, :1] > 0, -1, 1); N_ = np.vstack([n, n])
        fn = np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]]); fl = np.sum(fn * N_[F_[:, 0]], 1) < 0; F_[fl] = F_[fl][:, ::-1]
        return V, F_, N_

    def comb(y0, y1, drop, half, lit):
        on_, off = [], []
        pitch = .0122; k = int((y1 - y0) / pitch)
        for i in range(k):
            f = (i + .5) / k; y = y0 + i * pitch
            v, fc, n = blade(y, y + pitch * .62, drop, half)
            m = len(v) // 2; v[:m, 1] += .0055                                # segments lean outward
            v[:, 0] = Xf(v[:, 1], v[:, 2]) + .012
            (on_ if any(a <= f <= b for a, b in lit) else off).append((v, fc, n))
        return on_, off
    u_on, u_off = comb(.500, .800, .0265, .0092, ((0, .41), (.78, 1)))
    l_on, l_off = comb(.572, .800, .0725, .0082, ((.20, .72),))
    bar = blade(.538, .806, .0500, .0052)
    low = blade(.585, .836, .0895, .0024)
    P["drl"] = merge(bar, *u_on, *l_on); P["lamp_dim"] = merge(low, *u_off, *l_off)
    mods, eyes = [], []
    for k, yc in enumerate((.648, .706, .762)):
        zc = .7875 + .105 * (yc - .648) + .004
        p = on(yc, zc, .030); r = rotm("z", -16 - 26 * k / 2)
        mods.append(box(p, (.030, .050, .030), .005, r)); eyes.append(box(p + r @ np.array([-.0145, 0, 0]), (.005, .030, .009), .002, r))
    P["lamp_mods"] = merge(*mods); P["lamp_eyes"] = merge(*eyes)
    # slats and round sensor of the side intake
    bl = []
    for z in (.655, .603, .553, .503, .456):
        yy = np.linspace(.735, .86, 40); s = poly_sdf(B.VENT, yy, np.full_like(yy, z), .010) < -.002
        if s.sum() > 3:
            yy = np.linspace(yy[s][0], yy[s][-1], 14); bl.append(tube(on(yy, np.full(14, z), .018), .0055, 8, flat=.7))
    P["vent_slats"] = merge(*bl)
    return P


def loft(rows):
    """Closed skin through a list of rings with equal point counts; ends are closed to their centres."""
    R = np.asarray(rows, float); k, m, _ = R.shape
    V = np.vstack([R.reshape(-1, 3), R[0].mean(0), R[-1].mean(0)])
    i, j = np.meshgrid(np.arange(k - 1), np.arange(m), indexing="ij"); a = (i * m + j).ravel(); b = (i * m + (j + 1) % m).ravel()
    F_ = np.vstack([np.stack([a, b, b + m], 1), np.stack([a, b + m, a + m], 1),
                    [[k * m, q, (q + 1) % m] for q in range(m)], [[k * m + 1, (k - 1) * m + q, (k - 1) * m + (q + 1) % m] for q in range(m)]])
    cen = np.vstack([np.repeat(R.mean(1), m, 0), 2 * R[0].mean(0) - R[1].mean(0) * 0 - R[0].mean(0), R[-1].mean(0)])
    fn = np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]])
    axis = R.mean(1); mid = np.repeat(((axis[:-1] + axis[1:]) / 2)[:, None], m, 1).reshape(-1, 3)
    ref = np.vstack([mid, mid, np.tile(axis[min(2, k - 1)], (m, 1)), np.tile(axis[max(k - 3, 0)], (m, 1))])
    fl = np.sum(fn * (V[F_].mean(1) - ref), 1) < 0; F_[fl] = F_[fl][:, ::-1]; fn[fl] *= -1
    N_ = np.zeros_like(V)
    for q in range(3):
        np.add.at(N_, F_[:, q], fn)
    return V, F_, N_ / (np.linalg.norm(N_, axis=1, keepdims=True) + 1e-12)


def mirror_part(maps):
    Xf, Ys, Zt = maps
    y = [.815, .835, .870, .920, .970, 1.010, 1.040, 1.056]
    xf, xr = [.668, .660, .672, .700, .740, .783, .833, .872], [.800, .812, .826, .846, .866, .883, .896, .902]
    zt, zb = [1.226, 1.246, 1.253, 1.243, 1.225, 1.206, 1.187, 1.168], [1.132, 1.113, 1.107, 1.103, 1.101, 1.103, 1.111, 1.132]
    g = [PchipInterpolator(y, q) for q in (xf, xr, zt, zb)]
    s = np.linspace(0, 1, 110); yy = .815 + (1.056 - .815) * (.5 - .5 * np.cos(np.pi * s))
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False); p = lambda c, e: np.sign(c) * np.abs(c) ** e
    rows = []
    for yk in yy:
        a, b, c, d = (float(q(yk)) for q in g); e = min((yk - .815) / .016, (1.056 - yk) / .030, 1.0); e = np.sqrt(max(1 - (1 - e) ** 2, 0)) * .97 + .03
        cx, cz, hx, hz = (a + b) / 2, (c + d) / 2, (b - a) / 2 * e, (c - d) / 2 * e
        ux, uz = p(np.cos(th), np.where(np.cos(th) > 0, .42, .95)), p(np.sin(th), .72)
        rows.append(np.stack([cx + hx * ux, np.full_like(th, yk), cz + hz * uz], 1))
    house = loft(rows)
    low, up = split(house, house[0][:, 2] - (1.150 + .035 * (house[0][:, 1] - .93)))
    xs = lambda y_, z_: float(g[0](y_)) + .5 * float(g[1](y_) - g[0](y_)) * (1 - np.sqrt(max(1 - abs((z_ - (g[2](y_) + g[3](y_)) / 2) / ((g[2](y_) - g[3](y_)) / 2)) ** 2.4, 0)))
    yb = np.linspace(.888, 1.046, 26); zb_ = 1.166 + .030 * (yb - .93)
    ind = tube(np.stack([[xs(a, b) - .001 for a, b in zip(yb, zb_)], yb, zb_], 1), .0032, 6)
    yd = float(np.ravel(Ys(.745, 1.072))[0])
    arm = tube(curve([(.742, yd - .012, 1.070), (.748, yd + .020, 1.080), (.762, .905, 1.108), (.768, .930, 1.120)], 18), np.linspace(.034, .024, 18), 14, flat=.42, up=(1, 0, 0))
    return {"mirror": up, "mirror_low": merge(low, arm), "mirror_blink": ind}


def handles(maps):
    Xf, Ys, Zt = maps
    H = {}
    for nm, (xc, zc) in zip(("handle_f", "handle_r"), B.HANDLES):
        t = np.linspace(-1, 1, 34); x = xc + 0.108 * t; z = zc + 0.0045 * t
        a, b = (float(np.ravel(Ys(xc + q * .126, zc))[0]) for q in (-1, 1))
        y = a + (b - a) * (t + 1) / 2 + 0.015 * (1 - np.abs(t) ** 5) - 0.004
        H[nm] = tube(np.stack([x, y, z], 1), 0.0125 * (1 - 0.40 * np.abs(t) ** 4), 12, flat=0.62)
    return H


def rails(maps):
    Xf, Ys, Zt = maps
    t = np.linspace(0, 1, 90)
    x = 1.235 + t * (2.735 - 1.235); y = 0.566 - 0.062 * t
    z = Zt(x, y) + 0.030 * (1 - np.abs(2 * t - 1) ** 14) - 0.004
    # aerial fin on the centreline (mirrored halves meet at y=0)
    rows = []
    for q in np.linspace(0, 1, 16):
        x0, x1 = 2.578 + .118 * q ** .8, 2.742 - .006 * q; w = .024 * (1 - q) ** .7 + .0035; a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        xx = (x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(a)
        rows.append(np.stack([xx, w * np.sin(a) * (1 - .35 * np.cos(a)), float(np.ravel(Zt(2.68, 0.0))[0]) - .10 * (xx - 2.68) - .006 + .052 * q], 1))
    return {"rail": tube(np.stack([x, y, z], 1), 0.0125, 12, flat=0.8), "fin": loft(rows)}


def wheel(steer=0.0):
    """21-inch wheel: five twin-blade aero spokes, tyre, disc and caliper. Axis = y, outside = +y."""
    P = {}
    Rt, Rr, W = ZW, 0.2840, 0.235
    tyre = [(Rr - 0.004, 0.088), (Rr + 0.004, 0.106), (Rr + 0.018, 0.1165), (Rr + 0.046, 0.1185), (Rr + 0.066, 0.112), (Rt - 0.007, 0.096), (Rt - 0.0015, 0.080), (Rt, 0.055),
            (Rt, -0.055), (Rt - 0.0015, -0.080), (Rt - 0.007, -0.096), (Rr + 0.046, -0.1185), (Rr, -0.10)]
    p = curve([(a, b) for a, b in tyre], 70)
    tread = np.where(np.abs(p[:, 1]) < 0.060)[0]; i0, i1 = tread[0], tread[-1]     # circumferential grooves
    gr = []
    for yc in (0.044, 0.0155, -0.0155, -0.044):
        gr += [(Rt, yc + 0.0062), (Rt - 0.0012, yc + 0.0050), (Rt - 0.0075, yc + 0.0040), (Rt - 0.0075, yc - 0.0040), (Rt - 0.0012, yc - 0.0050), (Rt, yc - 0.0062)]
    P["tyre"] = lathe(np.vstack([p[:i0], gr, p[i1 + 1:]]), 128)
    P["rim_barrel"] = lathe([(Rr - 0.012, 0.094), (Rr - 0.018, 0.070), (Rr - 0.030, 0.040), (Rr - 0.038, -0.09)], 128)
    P["rim_edge"] = lathe([(Rr + 0.003, 0.092), (Rr + 0.002, 0.1005), (Rr - 0.005, 0.1025), (Rr - 0.013, 0.098), (Rr - 0.014, 0.088)], 160)
    spokes, faces = [], []
    ro = Rr - 0.010
    for k in range(5):
        a0 = 2 * np.pi * k / 5 + np.pi / 2
        for sg in (-1, 1):
            # each blade: narrow at hub, broad at rim, swept
            r = np.array([0.050, 0.105, 0.180, 0.245, ro])
            c = sg * np.array([0.10, 0.115, 0.165, 0.215, 0.255])
            wd = np.array([0.30, 0.150, 0.080, 0.078, 0.105]) * 0.5
            rr = np.linspace(r[0], r[-1], 24)
            cc = PchipInterpolator(r, c)(rr); ww = PchipInterpolator(r, wd)(rr)
            y = PchipInterpolator(r, [0.066, 0.074, 0.086, 0.094, 0.0965])(rr)
            A, Bb = a0 + cc - ww, a0 + cc + ww
            L = np.stack([rr * np.cos(A), y, rr * np.sin(A)], 1); R = np.stack([rr * np.cos(Bb), y, rr * np.sin(Bb)], 1)
            ch = 0.0035
            Li = L + (R - L) / np.linalg.norm(R - L, axis=1, keepdims=True) * ch; Ri = R - (R - L) / np.linalg.norm(R - L, axis=1, keepdims=True) * ch
            Li[:, 1] += ch * 0.7; Ri[:, 1] += ch * 0.7
            back = np.array([0, -0.034, 0])
            def strip_(p0, p1, want):
                m = len(p0); V = np.vstack([p0, p1]); i = np.arange(m - 1)
                F_ = np.vstack([np.stack([i, i + 1, i + 1 + m], 1), np.stack([i, i + 1 + m, i + m], 1)])
                fn = np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]])
                wv = want if callable(want) else (lambda c_: np.tile(want, (len(c_), 1)))
                fl = np.sum(fn * wv(V[F_].mean(1)), 1) < 0
                F_[fl] = F_[fl][:, ::-1]; fn[fl] *= -1
                N = np.zeros_like(V)
                for q in range(3): np.add.at(N, F_[:, q], fn)
                N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
                return V, F_, N
            faces.append(strip_(Li, Ri, np.array([0, 1.0, 0])))
            spokes.append(strip_(L, Li, np.array([0, 1.0, 0]))); spokes.append(strip_(R, Ri, np.array([0, 1.0, 0])))
            tl = (L - R); tl /= np.linalg.norm(tl, axis=1, keepdims=True)
            spokes.append(strip_(L, L + back, tl.mean(0))); spokes.append(strip_(R, R + back, -tl.mean(0)))
    P["spoke_face"] = merge(*faces); P["spoke_side"] = merge(*spokes)
    P["hub"] = merge(lathe([(0.0, 0.071), (0.030, 0.071), (0.034, 0.068), (0.036, 0.060), (0.062, 0.062), (0.070, 0.055), (0.070, 0.02)], 64))
    rg = rings((0, 0, 0), 0.0195, 0.0024, depth=0.5, seg=40, tseg=6)
    v, f, n = rg
    P["hub_rings"] = (np.stack([v[:, 1], -v[:, 0] + 0.0716, v[:, 2]], 1), f, np.stack([n[:, 1], -n[:, 0], n[:, 2]], 1))
    bolts = []
    for k in range(5):
        a = 2 * np.pi * k / 5 + np.pi / 2 + np.pi / 5
        bolts.append(lathe([(0, 0.062), (0.0075, 0.062), (0.0085, 0.060), (0.0085, 0.045)], 12, center=(0.050 * np.cos(a), 0, 0.050 * np.sin(a))))
    P["bolts"] = merge(*bolts)
    P["disc"] = merge(lathe([(0.075, 0.030), (0.172, 0.030), (0.174, 0.028), (0.174, 0.006), (0.172, 0.004), (0.075, 0.004)], 128), lathe([(0.0, 0.045), (0.070, 0.045), (0.078, 0.030)], 64))
    ca = np.linspace(np.deg2rad(150), np.deg2rad(212), 24)
    sect = [(0.112, 0.052), (0.150, 0.060), (0.186, 0.056), (0.193, 0.040), (0.193, -0.02), (0.112, -0.02)]
    V = np.array([[r * np.cos(a), y, r * np.sin(a)] for a in ca for r, y in sect]); k = len(sect); F_ = []
    for i in range(len(ca) - 1):
        for j in range(k):
            q = (j + 1) % k; F_ += [[i * k + j, i * k + q, (i + 1) * k + q], [i * k + j, (i + 1) * k + q, (i + 1) * k + j]]
    for e in (0, len(ca) - 1):
        F_ += [[e * k, e * k + j, e * k + j + 1] for j in range(1, k - 1)]
    F_ = np.array(F_); cen = np.array([0.155 * np.cos(np.deg2rad(181)), 0.02, 0.155 * np.sin(np.deg2rad(181))])
    fn = np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]]); fl = np.sum(fn * (V[F_].mean(1) - cen), 1) < 0
    F_[fl] = F_[fl][:, ::-1]; VV = V[F_].reshape(-1, 3); fn = np.cross(VV[1::3] - VV[0::3], VV[2::3] - VV[0::3]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    P["caliper"] = (VV, np.arange(len(VV)).reshape(-1, 3), np.repeat(fn, 3, 0))
    return P


from scipy.interpolate import PchipInterpolator  # noqa: E402


def liners():
    out = []
    for c in B.ARCHES:
        a = np.linspace(-0.35, np.pi + 0.35, 40); r = RA + 0.012
        x, z = c[0] + r * np.cos(a), c[1] + r * np.sin(a)
        m = len(a); V = np.vstack([np.stack([x, np.full(m, 0.50), z], 1), np.stack([x, np.full(m, 0.872), z], 1)])
        N = np.tile(np.stack([-np.cos(a), 0 * a, -np.sin(a)], 1), (2, 1)); i = np.arange(m - 1)
        out.append((V, np.vstack([np.stack([i, i + 1, i + 1 + m], 1), np.stack([i, i + 1 + m, i + m], 1)]), N))
        disc = np.stack([np.r_[c[0], x], np.full(m + 1, 0.50), np.r_[c[1], z]], 1)
        out.append((disc, np.array([[0, k, k + 1] for k in range(1, m)]), np.tile([0, 1.0, 0], (m + 1, 1))))
    return {"liners": merge(*out)}


def assemble(h=0.008):
    """Returns the visible parts {name: (mesh, material, group)}, the surface look-ups and the uncut skins the cabin trim is made from."""
    P, right, clean, mp = build(h)
    P.update(mirror_part(mp)); P.update(handles(mp)); P.update(rails(mp)); P.update(lamp_details(mp)); P.update(liners())
    MAT = {"glass_fr_door": "glass", "glass_side": "glass", "glass_ws": "glass_ws", "glass_rear": "glass", "glass_roof": "glass", "trim_belt": "bright", "trim_belt_f": "bright", "rail": "bright", "vent_blade": "bright",
           "mirror_blink": "bright", "grille_frame": "gloss_black", "lamp_back": "lamp_dark", "lamp_lens": "lens", "lamp_rim": "lamp_dark", "lamp_mods": "lamp_dark", "lamp_dim": "lamp_dim", "lamp_eyes": "lamp_eye", "drl": "drl",
           "tail_lens": "tail", "liners": "void", "grille_slats": "grille", "rings_front": "badge"}
    MAT.update({k: "gloss_black" for k in ("trim_dlo", "trim_dlo_f", "pillars", "pillars_f", "mask", "ws_border", "vent_rim", "vent_slats", "intake_rim", "mirror_low", "badge_plate", "sensors", "fin")})
    MAT.update({k: "satin_black" for k in ("rdoor_rim", "body_rim", "bonnet_rim", "cowl", "grille_back", "vent_back", "intake_back", "intake_bars", "lower_trim", "lower_rim")})
    door = {"fdoor", "fdoor_low", "fdoor_rim", "trim_dlo_f", "trim_belt_f", "pillars_f", "glass_fr_door", "handle_f", "mirror", "mirror_low", "mirror_blink"}
    out = {}
    for k, q in P.items():
        g = "door" if k in door else "body"
        out[k + "_R"] = (right.get(k, q), MAT.get(k, "paint"), g); out[k + "_L"] = (mirror_y(q), MAT.get(k, "paint"), "body")
    out["flap_R"] = (right["flap"], "paint", "body")
    for k, q in front_details(mp).items():
        out[k] = (q, MAT[k], "body")
    W = wheel()
    WM = {"tyre": "tyre", "rim_barrel": "rim_dark", "rim_edge": "rim_bright", "spoke_face": "rim_bright", "spoke_side": "rim_dark", "hub": "rim_dark", "hub_rings": "chrome", "bolts": "bright", "disc": "disc", "caliper": "caliper"}
    for wi, (cx, sy) in enumerate(((0.0, 1), (0.0, -1), (WB, 1), (WB, -1))):
        for k, q in W.items():
            v, f, n = q if sy > 0 else mirror_y(q)
            out[f"{k}_{wi}"] = ((v + [cx, sy * (0.794 if cx == 0 else 0.785), ZW], f, n), WM[k], "wheels")
    return out, mp, {k + "_R": (q, None, None) for k, q in clean.items()} | {k + "_L": (mirror_y(q), None, None) for k, q in clean.items()}


if __name__ == "__main__":
    t = time.time()
    h = float(sys.argv[1]); out, mp, clean = assemble(h)
    pickle.dump(out, open(sys.argv[2], "wb"))
    b = out["body_R"][0][0]
    print("parts", len(out), "faces", sum(len(q[0][1]) for q in out.values()), "width", round(2 * b[:, 1].max(), 3), "time", round(time.time() - t, 1))
