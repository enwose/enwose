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


WSCREEN = np.array([(0.0, 1.116), (0.50, 1.112), (0.690, 1.106), (0.748, 1.122), (0.672, 1.300), (0.590, 1.478), (0.555, 1.522), (0.30, 1.543), (0.0, 1.548)])
RSCREEN = np.array([(0.0, 1.150), (0.58, 1.150), (0.640, 1.170), (0.590, 1.330), (0.540, 1.425), (0.0, 1.445)])
BONNET = np.array([(-0.812, 0.0), (-0.800, 0.30), (-0.768, 0.47), (-0.655, 0.640), (-0.40, 0.722), (0.0, 0.752), (0.38, 0.762), (0.545, 0.748), (0.500, 0.50), (0.452, 0.0)])
PANO = np.array([(1.46, 0.0), (1.47, 0.44), (1.52, 0.485), (2.78, 0.485), (2.83, 0.44), (2.84, 0.0)])


def build(h=0.008):
    F, xs, ys, zs = B.body_field(h)
    Xf, Ys, Zt = B.maps(F, xs, ys, zs)
    m = isosurface(F, xs, ys, zs)
    m, _ = split(m, -m[0][:, 1])
    P = {}
    # wheel arches
    lips = []
    for c in B.ARCHES:
        _, m = split(m, arch_s(m[0], c, RA))
    # arch return lips
    def near_arch(p):
        d = np.full(len(p), False)
        for c in B.ARCHES:
            x, z = p[:, 0] - c[0], p[:, 2] - c[1]
            r = np.where(z > 0, np.hypot(x, z), np.abs(x))
            d |= (np.abs(r - RA) < 0.01) & (p[:, 1] > 0.45)
        return ~d
    P["arch_lip"] = rim(m, 0.055, direction=(0, -1, 0), skip=near_arch)

    # ---------------- glass
    dlo = region_side(m, B.DLO, 0.03, 0.40)
    glass, m = split(m, dlo)
    trim, m = split(m, region_side(m, B.DLO, 0.03, 0.40) - 0.016)
    P["trim_dlo"] = merge(offset(trim, 0.0025), rim(offset(trim, 0.0025), 0.008))
    P["trim_dlo_f"], P["trim_dlo"] = split(P["trim_dlo"], P["trim_dlo"][0][:, 0] - 1.692)      # front part swings with the door
    # pillars inside the glass area are gloss black
    vx, vz = glass[0][:, 0], glass[0][:, 2]
    bp = np.abs(vx - (1.690 + 0.02 * (1.3 - vz))) - 0.045
    cp = np.abs(vx - (2.600 + 0.06 * (1.3 - vz))) - 0.042
    pil, glass = split(glass, np.minimum(bp, cp))
    P["pillars"] = merge(offset(pil, 0.000), rim(pil, 0.006))
    P["pillars_f"], P["pillars"] = split(P["pillars"], P["pillars"][0][:, 0] - 1.692)
    gx = glass[0][:, 0]
    gf, gr = split(glass, gx - 1.69)
    P["glass_fr_door"] = offset(gf, -0.004)
    P["glass_side"] = offset(gr, -0.004)

    v = m[0]
    ws = np.where((v[:, 0] < 1.42) & (v[:, 0] > 0.2) & (v[:, 2] > 1.03), poly_sdf(mir(WSCREEN, 0), v[:, 1], v[:, 2], 0.03), 1.0)
    g, m = split(m, ws)
    P["glass_ws"] = offset(g, -0.003); 
    v = m[0]
    rs = np.where((v[:, 0] > 3.1) & (v[:, 2] > 1.05), poly_sdf(mir(RSCREEN, 0), v[:, 1], v[:, 2], 0.03), 1.0)
    g, m = split(m, rs)
    P["glass_rear"] = offset(g, -0.003)
    v = m[0]
    pn = np.where(v[:, 2] > 1.45, poly_sdf(mir(PANO, 1), v[:, 0], v[:, 1], 0.03), 1.0)
    g, m = split(m, pn)
    P["glass_roof"] = offset(g, -0.002)

    # ---------------- front end
    gr = region_front(m, B.GRILLE, 0.022)
    g, m = split(m, gr)
    P["grille_back"] = offset(g, -0.030)
    fr, m = split(m, region_front(m, B.GRILLE, 0.022) - 0.017)
    P["grille_frame"] = merge(offset(fr, 0.004), rim(offset(fr, 0.004), 0.034))
    lp, m = split(m, region_front(m, B.LAMP, 0.010))
    P["lamp_back"] = offset(lp, -0.045)
    P["lamp_lens"] = offset(lp, 0.0005)
    P["lamp_rim"] = rim(lp, 0.045)
    ik, m = split(m, region_front(m, B.INTAKE, 0.020))
    P["intake_back"] = offset(ik, -0.060)
    P["intake_rim"] = rim(ik, 0.060)

    # ---------------- rear lamp blade wrapping onto the flank
    v = m[0]
    tl = poly_sdf(np.array([(3.36, 0.962), (3.50, 1.022), (3.90, 1.026), (3.90, 0.968), (3.60, 0.952)]), v[:, 0], v[:, 2], 0.006)
    g, m = split(m, np.where(v[:, 2] < 1.1, tl, 1.0))
    P["tail_lens"] = offset(g, 0.001)

    # ---------------- lower satin trim: sill blade, front lip, rear diffuser
    v = m[0]
    zcut = 0.262 + 0.0 * v[:, 0]
    g, m = split(m, v[:, 2] - zcut)
    P["lower_trim"] = offset(g, -0.003)

    # ---------------- shut lines (true gaps)
    rims = []
    def cut(mm, sfun):
        a, rest = split(mm, sfun(mm) + GAP)
        _, b = split(rest, sfun(rest) - GAP)
        return a, b
    bon, m = cut(m, lambda q: np.where(q[0][:, 2] > 0.84, poly_sdf(mir(BONNET, 1), q[0][:, 0], q[0][:, 1], 0.02), 1.0))
    P["bonnet"] = bon; P["bonnet_rim"] = rim(bon, 0.010)
    fd, m = cut(m, lambda q: region_side(q, B.FDOOR, 0.025, 0.45))
    P["fdoor"] = fd
    P["fdoor_rim"] = rim(fd, 0.012)
    rd, m = cut(m, lambda q: region_side(q, B.RDOOR, 0.025, 0.45))
    P["rdoor"] = rd; P["rdoor_rim"] = rim(rd, 0.012)      # clean skins are reused for the inner trim
    # charge flap on the rear wing
    ff, m = cut(m, lambda q: np.where(q[0][:, 1] > 0.5, poly_sdf(np.array([(2.985, 0.822), (2.990, 0.945), (3.150, 0.952), (3.160, 0.828)]), q[0][:, 0], q[0][:, 2], 0.02), 1.0))
    P["flap"] = merge(ff, rim(ff, 0.010))
    P["body"] = m; P["body_rim"] = rim(m, 0.012)
    P = {k: q for k, q in P.items() if len(q[1])}
    return P, (Xf, Ys, Zt)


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


def front_details(maps):
    Xf, Ys, Zt = maps
    P = {}
    # closed Singleframe: upright blades, denser toward the centre, following the nose
    slats = []
    gp = mir(B.GRILLE, 0)
    for y in np.arange(-0.468, 0.469, 0.0234):
        zz = np.linspace(0.375, 0.845, 60)
        ins = poly_sdf(gp, np.full_like(zz, y), zz, 0.022) < -0.004
        if ins.sum() < 4:
            continue
        zz = np.linspace(zz[ins][0], zz[ins][-1], 26)
        x = Xf(np.full_like(zz, y), zz) + 0.012
        slats.append(tube(np.stack([x, np.full_like(zz, y), zz], 1), 0.0042, 8, up=(0, 1, 0), flat=2.0))
    P["grille_slats"] = merge(*slats)
    # horizontal ties
    ties = []
    for z in (0.455, 0.540, 0.625):
        yy = np.linspace(-0.47, 0.47, 80)
        ins = poly_sdf(gp, yy, np.full_like(yy, z), 0.022) < -0.003
        yy = np.linspace(yy[ins][0], yy[ins][-1], 60)
        x = Xf(np.abs(yy), np.full_like(yy, z)) + 0.017
        ties.append(tube(np.stack([x, yy, np.full_like(yy, z)], 1), 0.0022, 6))
    P["grille_ties"] = merge(*ties)
    rg = rings((0, 0, 0), 0.098, 0.0125, depth=0.75)
    # wrap rings onto nose curvature
    v, f, n = rg
    v = v + [0, 0, 0.742]
    v[:, 0] += Xf(np.abs(v[:, 1]), np.full(len(v), 0.742)) - 0.010
    P["rings_front"] = (v, f, n)
    return P


def lamp_details(maps):
    """Right-hand lamp (y>0): daytime-running signature + matrix modules."""
    Xf, Ys, Zt = maps
    P = {}
    def on(y, z, d):
        y, z = np.asarray(y, float), np.asarray(z, float)
        return np.stack([Xf(y, z) + d, y, z], -1)
    # signature: slim line under the bonnet edge, running out to the wing
    t = np.linspace(0, 1, 60)
    y = 0.526 + t * (0.848 - 0.526); z = 0.8065 + 0.060 * t + 0.0035 * np.sin(np.pi * t)
    top = tube(on(y, z, 0.006), 0.0032, 8)
    # upright segments stepping along the lower edge
    segs = []
    for i, yc in enumerate(np.linspace(0.545, 0.762, 8)):
        zl = 0.738 + 0.0 * i + 0.20 * max(0, yc - 0.68) ** 1.0
        hh = 0.030 + 0.0012 * i
        tt = np.linspace(0, 1, 6)
        segs.append(tube(on(yc + 0.010 * tt, zl + hh * tt, 0.008), 0.0036, 8))
    t2 = np.linspace(0, 1, 30)
    low = tube(on(0.775 + 0.075 * t2, 0.772 + 0.066 * t2 ** 1.3, 0.008), 0.0030, 8)
    P["drl"] = merge(top, low, *segs)
    mods, eyes = [], []
    for k, yc in enumerate((0.590, 0.648, 0.706, 0.762)):
        zc = 0.791 + 0.17 * (yc - 0.590) + 0.002
        p = on(yc, zc, 0.020)
        mods.append(box(p, (0.030, 0.046, 0.024), 0.004, rotm("z", -14 - 22 * k / 3)))
        eyes.append(box(p + [-0.014, 0, 0], (0.006, 0.034, 0.013), 0.0025, rotm("z", -14 - 22 * k / 3)))
    P["lamp_mods"] = merge(*mods); P["lamp_eyes"] = merge(*eyes)
    # intake blades
    bl = []
    for i in range(3):
        yy = np.linspace(0.565, 0.79, 24); zz = np.full_like(yy, 0.395 + 0.075 * i)
        s = poly_sdf(B.INTAKE, yy, zz, 0.02) < -0.004
        if s.sum() > 3:
            yy, zz = np.linspace(yy[s][0], yy[s][-1], 24), np.full(24, zz[0])
            bl.append(tube(on(yy, zz, 0.025), 0.004, 6))
    P["intake_blades"] = merge(*bl)
    return P


def mirror_part(maps):
    Xf, Ys, Zt = maps
    # housing: superellipsoid, wide and shallow, tapered outboard
    u = np.linspace(-np.pi / 2, np.pi / 2, 40); w = np.linspace(-np.pi, np.pi, 80, endpoint=False)
    U, W = np.meshgrid(u, w, indexing="ij")
    p = lambda c, e: np.sign(c) * np.abs(c) ** e
    x = p(np.cos(U), .55) * p(np.cos(W), .75); y = p(np.cos(U), .55) * p(np.sin(W), .62); z = p(np.sin(U), .62)
    v = np.stack([x * 0.060, y * 0.112, z * 0.072], -1).reshape(-1, 3)
    o = v[:, 1] / 0.112
    v[:, 2] *= 1 - 0.16 * np.clip(o, 0, 1); v[:, 0] = np.where(v[:, 0] > 0, v[:, 0] * 0.55, v[:, 0] * 1.15); v[:, 0] += 0.03 * np.clip(o, 0, 1) ** 2
    i, j = np.meshgrid(np.arange(39), np.arange(80), indexing="ij")
    a = (i * 80 + j).ravel(); b = (i * 80 + (j + 1) % 80).ravel(); c = b + 80; d = a + 80
    f = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fl = np.sum(fn * v[f].mean(1), 1) < 0; f[fl] = f[fl][:, ::-1]
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3): np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c0 = np.array([0.765, 1.005, 1.122])
    house = (v + c0, f, n)
    yb = np.ravel(Ys(0.80, 1.02))[0]
    stalk = tube(curve([(0.80, yb - 0.01, 1.012), (0.795, 0.905, 1.030), (0.785, 0.955, 1.058)], 14), np.linspace(0.026, 0.018, 14), 12, flat=0.55, up=(1, 0, 0))
    ind = tube(curve([(0.706, 0.945, 1.108), (0.700, 1.02, 1.108), (0.722, 1.095, 1.106)], 24), 0.003, 6)
    return {"mirror": merge(house, stalk), "mirror_blink": ind}


def handles(maps):
    Xf, Ys, Zt = maps
    H = {}
    for nm, xc, zc in (("handle_f", 1.560, 0.900), ("handle_r", 2.440, 0.925)):
        t = np.linspace(-1, 1, 30)
        x = xc + 0.112 * t; z = zc + 0.004 * t
        y = Ys(x, z) + 0.030 * (1 - np.abs(t) ** 6) + 0.002
        H[nm] = tube(np.stack([x, y, z], 1), 0.0115 * (1 - 0.35 * np.abs(t) ** 4), 12, flat=0.62)
    return H


def rails(maps):
    Xf, Ys, Zt = maps
    t = np.linspace(0, 1, 60)
    x = 1.40 + t * (3.10 - 1.40); y = 0.592 - 0.03 * t
    z = Zt(x, y) + 0.030 * (1 - np.abs(2 * t - 1) ** 10) + 0.002
    return {"rail": tube(np.stack([x, y, z], 1), 0.0125, 10, flat=0.75)}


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
    P, mp = build(h)
    out = {}                       # name -> (mesh, material, group)
    MAT = {"body": "paint", "arch_lip": "paint", "bonnet": "paint", "fdoor": "paint", "fdoor_rim": "paint", "rdoor": "paint", "rdoor_rim": "satin_black", "body_rim": "satin_black", "bonnet_rim": "satin_black", "flap": "paint",
           "trim_dlo": "bright", "trim_dlo_f": "bright", "pillars": "gloss_black", "pillars_f": "gloss_black", "glass_fr_door": "glass", "glass_side": "glass", "glass_ws": "glass_ws", "glass_rear": "glass", "glass_roof": "glass",
           "grille_back": "satin_black", "grille_frame": "dark_chrome", "lamp_back": "lamp_dark", "lamp_lens": "lens", "lamp_rim": "lamp_dark", "intake_back": "satin_black", "intake_rim": "gloss_black",
           "tail_lens": "tail", "lower_trim": "satin_black"}
    P.update(mirror_part(mp)); P.update(handles(mp)); P.update(rails(mp)); P.update(lamp_details(mp)); P.update(liners())
    MAT.update({"mirror": "paint", "mirror_blink": "bright", "handle_f": "paint", "handle_r": "paint", "rail": "bright", "drl": "drl", "lamp_mods": "lamp_dark", "lamp_eyes": "lamp_eye", "intake_blades": "gloss_black", "liners": "void"})
    door = {"fdoor", "fdoor_rim", "trim_dlo_f", "pillars_f", "glass_fr_door", "handle_f", "mirror", "mirror_blink"}
    for k, q in P.items():
        g = "door" if k in door else "body"
        out[k + "_R"] = (q, MAT[k], g)
        out[k + "_L"] = (mirror_y(q), MAT[k], "body")
    for k, q in front_details(mp).items():
        out[k] = (q, {"grille_slats": "grille", "grille_ties": "grille", "rings_front": "badge"}[k], "body")
    W = wheel()
    WM = {"tyre": "tyre", "rim_barrel": "rim_dark", "rim_edge": "rim_bright", "spoke_face": "rim_bright", "spoke_side": "rim_dark", "hub": "rim_dark", "hub_rings": "chrome", "bolts": "bright", "disc": "disc", "caliper": "caliper"}
    for wi, (cx, sy) in enumerate(((0.0, 1), (0.0, -1), (WB, 1), (WB, -1))):
        for k, q in W.items():
            v, f, n = q
            if sy < 0:
                v, f, n = mirror_y(q)
            out[f"{k}_{wi}"] = ((v + [cx, sy * 0.795, ZW], f, n), WM[k], "wheels")
    return out, mp


if __name__ == "__main__":
    t = time.time()
    h = float(sys.argv[1]); out, mp = assemble(h)
    pickle.dump(out, open(sys.argv[2], "wb"))
    b = out["body_R"][0][0]
    print("parts", len(out), "faces", sum(len(q[0][1]) for q in out.values()), "width", round(2 * b[:, 1].max(), 3), "time", round(time.time() - t, 1))
