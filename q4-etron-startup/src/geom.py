"""Small surface-modelling toolkit: smooth profiles, 2D regions, implicit surfaces,
and exact mesh trimming (used like CAD trimmed surfaces)."""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d
from skimage.measure import marching_cubes


# ---------------------------------------------------------------- profiles
def profile(pts, sigma=0.02, step=0.002):
    """Smooth 1D function through (t, value) points; sigma controls crispness."""
    p = np.array(sorted(pts), float)
    f = PchipInterpolator(p[:, 0], p[:, 1], extrapolate=False)
    pad = max(6 * sigma, 0.05)
    tt = np.arange(p[0, 0] - pad, p[-1, 0] + pad, step)
    v = f(np.clip(tt, p[0, 0], p[-1, 0]))
    d0 = f.derivative()(p[0, 0]); d1 = f.derivative()(p[-1, 0])
    v = np.where(tt < p[0, 0], p[0, 1] + d0 * (tt - p[0, 0]), v)
    v = np.where(tt > p[-1, 0], p[-1, 1] + d1 * (tt - p[-1, 0]), v)
    v = gaussian_filter1d(v, sigma / step, mode="nearest")
    cs = CubicSpline(tt[::3], v[::3])
    lo, hi = tt[0], tt[::3][-1]
    return lambda x: cs(np.clip(x, lo, hi))


def faired(pts, segments, sigma=0.02, step=0.002):
    """profile() with long stretches made fair: each (start, end, degree) becomes one least-squares polynomial, so reflections run clean."""
    p = np.array(sorted(pts), float); q = []
    for a, b, deg in segments:
        s = (p[:, 0] >= a - 1e-9) & (p[:, 0] <= b + 1e-9)
        c = np.polynomial.Polynomial.fit(p[s, 0], p[s, 1], deg); t = np.linspace(a, b, max(int(round((b - a) / 0.015)), 2) + 1)
        q += list(zip(t, c(t)))
    q += [tuple(r) for r in p if not any(a - 1e-9 <= r[0] <= b + 1e-9 for a, b, _ in segments)]
    return profile(q, sigma, step)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def smax(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * h * k / 6


def smin(a, b, k):
    return -smax(-a, -b, k)


def curve(pts, n=400, closed=False, sigma=0.0):
    """Dense smooth polyline through points (any dimension), chord-length parametrised."""
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    if closed:
        cs = CubicSpline(d, p, bc_type="periodic")
        return cs(t)[:-1]
    f = PchipInterpolator(d, p)
    out = f(t)
    if sigma:
        out = gaussian_filter1d(out, sigma, axis=0, mode="nearest")
        out[0], out[-1] = p[0], p[-1]
    return out


# ---------------------------------------------------------------- 2D regions
def poly_sdf(poly, u, v, r=0.0):
    """Signed distance to polygon (negative inside), corners rounded by r."""
    poly = np.asarray(poly, float)
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    sh = u.shape
    px, py = u.ravel(), v.ravel()
    if r:
        poly = offset_poly(poly, -r)
    d2 = np.full(px.shape, np.inf)
    inside = np.zeros(px.shape, bool)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]; bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        L = ex * ex + ey * ey + 1e-18
        t = np.clip((wx * ex + wy * ey) / L, 0, 1)
        dx, dy = wx - ex * t, wy - ey * t
        d2 = np.minimum(d2, dx * dx + dy * dy)
        c = (ay > py) != (by > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (bx - ax) * (py - ay) / (by - ay + 1e-30) + ax
        inside ^= c & (px < xi)
    d = np.sqrt(d2)
    d = np.where(inside, -d, d) - r
    return d.reshape(sh)


def offset_poly(poly, off):
    """Offset polygon outward by off (negative = inward); mitred."""
    p = np.asarray(poly, float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    e = np.roll(p, -1, 0) - p
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    n = np.stack([e[:, 1], -e[:, 0]], 1)
    n0 = np.roll(n, 1, 0)
    b = n + n0
    b /= (np.sum(b * n, 1, keepdims=True) + 1e-9)
    ln = np.linalg.norm(b, axis=1, keepdims=True)
    b = b / np.maximum(ln, 1e-9) * np.minimum(ln, 2.5)
    return p + b * off


# ---------------------------------------------------------------- implicit surface -> mesh
def isosurface(F, xs, ys, zs, level=0.0):
    h = (xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0])
    v, f, n, _ = marching_cubes(F, level, spacing=h, allow_degenerate=False)
    v = v + np.array([xs[0], ys[0], zs[0]])
    n = grad_normals(F, xs, ys, zs, v)
    # orient faces with outward normals
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.sum(fn * n[f[:, 0]], 1) < 0
    f = f.copy(); f[flip] = f[flip][:, ::-1]
    return v, f, n


def refine(mesh, fn, rounds=3, angle=3.0, eps=0.0012, step=0.006, shortest=0.0022):
    """Move vertices exactly onto fn(p)=0 and take exact normals there. Edges are split wherever the true normal at their midpoint is more
    than `angle` degrees from the interpolated one, so narrow ridges between two vertices are found as well."""
    v, f, _ = mesh

    def grad(p):
        g = np.empty_like(p)
        for a in range(3):
            e = np.zeros(3); e[a] = eps
            g[:, a] = (fn(p + e) - fn(p - e)) / (2 * eps)
        return g

    def unit(g):
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)

    def settle(p):
        for _ in range(2):
            g = grad(p); ln = np.linalg.norm(g, axis=1) + 1e-9
            p = p - (np.clip(fn(p) / ln, -step, step) / ln)[:, None] * g
        return p, unit(grad(p))
    v, n = settle(np.asarray(v, float)); c = np.cos(np.deg2rad(angle)); fine = np.zeros(0, np.int64)
    for _ in range(rounds):
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, inv = np.unique((e[:, 0].astype(np.int64) << 32) + e[:, 1], return_inverse=True); inv = inv.ravel()
        a, b = u >> 32, u & 0xffffffff
        todo = np.flatnonzero(~np.isin(u, fine, assume_unique=True) & (np.linalg.norm(v[a] - v[b], axis=1) > shortest)); cut = np.zeros(len(u), bool)
        for q in np.array_split(todo, len(todo) // 400000 + 1):
            cut[q] = np.sum(unit(grad((v[a[q]] + v[b[q]]) / 2)) * unit(n[a[q]] + n[b[q]]), 1) < c
        fine = u[~cut]
        if not cut.any():
            break
        mid = np.full(len(u), -1, np.int64); mid[cut] = len(v) + np.arange(cut.sum())
        nv, nn = settle((v[a[cut]] + v[b[cut]]) / 2)
        m = mid[inv].reshape(3, -1).T; k = (m >= 0).sum(1); out = [f[k == 0]]
        for r in range(3):                                                              # one edge cut: two triangles; two cut: three
            q = np.roll(f, -r, 1); w = np.roll(m, -r, 1)
            s = (k == 1) & (w[:, 0] >= 0); out += [np.stack([q[s, 0], w[s, 0], q[s, 2]], 1), np.stack([w[s, 0], q[s, 1], q[s, 2]], 1)]
            s = (k == 2) & (w[:, 2] < 0); out += [np.stack([w[s, 0], q[s, 1], w[s, 1]], 1), np.stack([q[s, 0], w[s, 0], w[s, 1]], 1), np.stack([q[s, 0], w[s, 1], q[s, 2]], 1)]
        s = k == 3; q, w = f[s], m[s]
        out += [np.stack([q[:, 0], w[:, 0], w[:, 2]], 1), np.stack([w[:, 0], q[:, 1], w[:, 1]], 1), np.stack([w[:, 2], w[:, 1], q[:, 2]], 1), w]
        v, n, f = np.vstack([v, nv]), np.vstack([n, nn]), np.vstack(out).astype(np.int64)
    return v, f, n


def grad_normals(F, xs, ys, zs, v):
    from scipy.ndimage import map_coordinates
    h = np.array([xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]])
    c = ((v - np.array([xs[0], ys[0], zs[0]])) / h).T
    g = []
    for ax in range(3):
        e = np.zeros((3, 1)); e[ax] = 1.0
        a = map_coordinates(F, c + e, order=1, mode="nearest")
        b = map_coordinates(F, c - e, order=1, mode="nearest")
        g.append((a - b) / (2 * h[ax]))
    n = np.stack(g, 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- exact trimming
def split(mesh, s):
    """Split triangle mesh by per-vertex scalar s. Returns (inside s<0, outside s>0)."""
    v, f, n = mesh
    s = np.asarray(s, float).copy()
    s[np.abs(s) < 1e-7] = 1e-7
    neg = s < 0
    k = neg[f].sum(1)
    keep_in, keep_out = f[k == 3], f[k == 0]
    mix = f[(k == 1) | (k == 2)]
    if len(mix) == 0:
        return compact((v, keep_in, n)), compact((v, keep_out, n))
    # rotate so that the lone vertex is first
    ng = neg[mix]; kk = ng.sum(1)
    lone = np.where(kk == 1, np.argmax(ng, 1), np.argmin(ng, 1))
    idx = (lone[:, None] + np.arange(3)[None]) % 3
    tri = np.take_along_axis(mix, idx, 1)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e = np.vstack([np.stack([a, b], 1), np.stack([a, c], 1)])
    es = np.sort(e, 1)
    uq, inv = np.unique(es, axis=0, return_inverse=True)
    inv = inv.ravel()
    t = s[uq[:, 0]] / (s[uq[:, 0]] - s[uq[:, 1]])
    nv = v[uq[:, 0]] + (v[uq[:, 1]] - v[uq[:, 0]]) * t[:, None]
    nn = n[uq[:, 0]] + (n[uq[:, 1]] - n[uq[:, 0]]) * t[:, None]
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    V = np.vstack([v, nv]); N = np.vstack([n, nn])
    m = len(tri); ab = len(v) + inv[:m]; ac = len(v) + inv[m:]
    T1 = np.stack([a, ab, ac], 1)
    T2 = np.vstack([np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])
    lone_neg = kk == 1
    ln2 = np.r_[lone_neg, lone_neg]
    fin = np.vstack([keep_in, T1[lone_neg], T2[~ln2]])
    fout = np.vstack([keep_out, T1[~lone_neg], T2[ln2]])
    return compact((V, fin, N)), compact((V, fout, N))


def compact(mesh):
    v, f, n = mesh
    if len(f) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    u, inv = np.unique(f, return_inverse=True)
    return v[u], inv.reshape(-1, 3), n[u]


def merge(*ms):
    V, F, N = [], [], []; o = 0
    for v, f, n in ms:
        V.append(v); F.append(f + o); N.append(n); o += len(v)
    return np.vstack(V), np.vstack(F).astype(int), np.vstack(N)


def mirror_y(mesh):
    v, f, n = mesh
    s = np.array([1, -1, 1.0])
    return v * s, f[:, ::-1].copy(), n * s


def offset(mesh, d):
    v, f, n = mesh
    return v + n * d, f, n


def boundary_edges(f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, 1)
    uq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def rim(mesh, depth, direction=None, skip=None):
    """Extrude open edges inward to give a trimmed panel visible thickness."""
    v, f, n = mesh
    e = boundary_edges(f)
    if skip is not None and len(e):
        e = e[~skip(v[e].mean(1))]
    if len(e) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    d = -n if direction is None else np.broadcast_to(np.asarray(direction, float), n.shape)
    a, b = e[:, 0], e[:, 1]
    pa, pb = v[a], v[b]
    qa, qb = pa + d[a] * depth, pb + d[b] * depth
    m = len(e)
    V = np.vstack([pa, pb, qa, qb])
    i = np.arange(m)
    F = np.vstack([np.stack([i + m, i, i + 2 * m], 1), np.stack([i + m, i + 2 * m, i + 3 * m], 1)])
    fn = np.cross(pa - pb, qa - pb); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    acc = np.zeros_like(v); np.add.at(acc, a, fn); np.add.at(acc, b, fn)             # smooth along the edge
    acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12
    na, nb = (np.where(np.sum(acc[k] * fn, 1, keepdims=True) > .75, acc[k], fn) for k in (a, b))   # but keep real corners
    return V, F, np.vstack([na, nb, na, nb])


# ---------------------------------------------------------------- primitives
def tube(path, r, seg=12, closed=False, caps=True, flat=1.0, up=(0, 0, 1)):
    """Sweep an ellipse (r, r*flat) along a 3D path."""
    p = np.asarray(path, float); m = len(p)
    r = np.broadcast_to(np.asarray(r, float), (m,))
    t = np.gradient(p, axis=0) if not closed else (np.roll(p, -1, 0) - np.roll(p, 1, 0))
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    up = np.asarray(up, float)
    s = np.cross(t, up); ln = np.linalg.norm(s, axis=1, keepdims=True)
    s = np.where(ln < 1e-3, np.cross(t, [1.0, 0, 0]), s); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-12
    w = np.cross(s, t)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    nrm = s[:, None] * ca[None, :, None] + w[:, None] * sa[None, :, None] / max(flat, 1e-3)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    V = p[:, None] + r[:, None, None] * (s[:, None] * ca[None, :, None] + w[:, None] * sa[None, :, None] * flat)
    V = V.reshape(-1, 3); N = nrm.reshape(-1, 3)
    F = []
    rng = range(m if closed else m - 1)
    for i in rng:
        j = (i + 1) % m
        for k in range(seg):
            q = (k + 1) % seg
            A, B, C, D = i * seg + k, i * seg + q, j * seg + q, j * seg + k
            F += [[A, B, C], [A, C, D]]
    F = np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fl = np.sum(fn * N[F[:, 0]], 1) < 0
    F[fl] = F[fl][:, ::-1]
    out = (V, F, N)
    if caps and not closed:
        cs = []
        for i, sg in ((0, -1), (m - 1, 1)):
            ring = V[i * seg:(i + 1) * seg]
            VV = np.vstack([ring, p[i]]); NN = np.tile(t[i] * sg, (seg + 1, 1))
            FF = np.array([[k, (k + 1) % seg, seg] for k in range(seg)])
            c = np.cross(VV[FF[0, 1]] - VV[FF[0, 0]], VV[FF[0, 2]] - VV[FF[0, 0]])
            if np.dot(c, t[i] * sg) < 0:
                FF = FF[:, ::-1]
            cs.append((VV, FF, NN))
        out = merge(out, *cs)
    return out


def lathe(prof, seg=96, axis="y", center=(0, 0, 0)):
    """Revolve (radius, axial) polyline. Flat-shaded across sharp profile corners."""
    prof = np.asarray(prof, float)
    parts = []
    a = np.linspace(0, 2 * np.pi, seg + 1)
    ca, sa = np.cos(a), np.sin(a)
    for (r0, h0), (r1, h1) in zip(prof[:-1], prof[1:]):
        dr, dh = r1 - r0, h1 - h0
        L = np.hypot(dr, dh)
        if L < 1e-9:
            continue
        nr, nh = dh / L, -dr / L
        P0 = np.stack([r0 * ca, np.full_like(a, h0), r0 * sa], 1)
        P1 = np.stack([r1 * ca, np.full_like(a, h1), r1 * sa], 1)
        N = np.stack([nr * ca, np.full_like(a, nh), nr * sa], 1)
        m = seg + 1; i = np.arange(seg)
        F = np.vstack([np.stack([i, i + 1, i + 1 + m], 1), np.stack([i, i + 1 + m, i + m], 1)])
        V = np.vstack([P0, P1]); NN = np.vstack([N, N])
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fl = np.sum(fn * NN[F[:, 0]], 1) < 0
        F[fl] = F[fl][:, ::-1]
        parts.append((V, F, NN))
    v, f, n = merge(*parts)
    if axis == "x":
        P = [1, 0, 2]; v, n = v[:, P], n[:, P]; f = f[:, ::-1]
    elif axis == "z":
        P = [0, 2, 1]; v, n = v[:, P], n[:, P]; f = f[:, ::-1]
    return v + np.asarray(center, float), f, n


def box(c, size, bevel=0.0, rot=None):
    """Axis-aligned box, optionally bevelled (rounded superquadric-style corners)."""
    c = np.asarray(c, float); h = np.asarray(size, float) / 2
    b = min(bevel, h.min() * 0.98)
    faces = []
    if b <= 0:
        for ax in range(3):
            for sg in (-1, 1):
                u, w = [i for i in range(3) if i != ax]
                q = np.zeros((4, 3)); q[:, ax] = sg * h[ax]
                q[:, u] = np.array([-1, 1, 1, -1]) * h[u]; q[:, w] = np.array([-1, -1, 1, 1]) * h[w]
                n = np.zeros((4, 3)); n[:, ax] = sg
                f = np.array([[0, 1, 2], [0, 2, 3]])
                if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n[0]) < 0:
                    f = f[:, ::-1]
                faces.append((q, f, n))
        v, f, n = merge(*faces)
    else:
        # rounded box: subdivided cube projected to inner box + sphere
        g = np.unique(np.r_[-1, 1, np.linspace(-1, 1, 3)])
        k = 5
        ang = np.linspace(0, np.pi / 2, k)
        parts = []
        t = np.r_[-np.tan(np.linspace(np.pi / 4, 0, k)), np.tan(np.linspace(0, np.pi / 4, k))]
        inner = np.r_[np.full(k, -1.0), np.full(k, 1.0)]
        for ax in range(3):
            for sg in (-1, 1):
                u, w = [i for i in range(3) if i != ax]
                U, W = np.meshgrid(np.arange(2 * k), np.arange(2 * k), indexing="ij")
                d = np.zeros(U.shape + (3,)); d[..., ax] = sg; d[..., u] = t[U]; d[..., w] = t[W]
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
                base = np.zeros_like(d); base[..., ax] = sg * (h[ax] - b)
                base[..., u] = inner[U] * (h[u] - b); base[..., w] = inner[W] * (h[w] - b)
                P = (base + d * b).reshape(-1, 3); N = d.reshape(-1, 3)
                m = 2 * k
                i, j = np.meshgrid(np.arange(m - 1), np.arange(m - 1), indexing="ij")
                A = (i * m + j).ravel()
                F = np.vstack([np.stack([A, A + m, A + m + 1], 1), np.stack([A, A + m + 1, A + 1], 1)])
                fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
                fl = np.sum(fn * N[F].mean(1), 1) < 0
                F[fl] = F[fl][:, ::-1]
                parts.append((P, F, N))
        v, f, n = merge(*parts)
    if rot is not None:
        R = np.asarray(rot, float); v = v @ R.T; n = n @ R.T
    return v + c, f, n


def rotm(axis, deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def prism(poly, d0, d1, plane="xz", bevel=0.0):
    """Extrude a 2D polygon between two depths. Side walls flat shaded."""
    poly = np.asarray(poly, float)
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area < 0:
        poly = poly[::-1]
    tris = ear_clip(poly)

    def lift(p, d):
        q = np.zeros((len(p), 3))
        a, b, c = {"xz": (0, 2, 1), "yz": (1, 2, 0), "xy": (0, 1, 2)}[plane]
        q[:, a], q[:, b], q[:, c] = p[:, 0], p[:, 1], d
        return q
    parts = []
    axis = {"xz": 1, "yz": 0, "xy": 2}[plane]
    lo, hi = min(d0, d1), max(d0, d1)
    rings = [(poly, lo, -1), (poly, hi, 1)]
    if bevel:
        ip = offset_poly(poly, -bevel)
        rings = [(ip, lo, -1), (ip, hi, 1)]
    for p, d, sg in rings:
        V = lift(p, d); N = np.zeros_like(V); N[:, axis] = sg
        F = tris.copy()
        if np.dot(np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]), N[0]) < 0:
            F = F[:, ::-1]
        parts.append((V, F, N))
    n = len(poly)
    strips = [(poly, lo + bevel, poly, hi - bevel)]
    if bevel:
        strips += [(ip, lo, poly, lo + bevel), (poly, hi - bevel, ip, hi)]
    cen = lift(poly, (lo + hi) / 2).mean(0)
    for p0, z0, p1, z1 in strips:
        A, B = lift(p0, z0), lift(p1, z1)
        for i in range(n):
            j = (i + 1) % n
            q = np.array([A[i], A[j], B[j], B[i]])
            fn = np.cross(q[1] - q[0], q[2] - q[0]); fn /= np.linalg.norm(fn) + 1e-12
            e = poly[j] - poly[i]; outn = lift(np.array([[e[1], -e[0]]]), 0.0)[0]
            f = np.array([[0, 1, 2], [0, 2, 3]])
            if np.dot(fn, outn) < 0:
                fn = -fn; f = f[:, ::-1]
            parts.append((q, f, np.tile(fn, (4, 1))))
    return merge(*parts)


def ear_clip(poly):
    idx = list(range(len(poly))); out = []
    P = np.asarray(poly, float)

    def cr(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; done = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(P[i0], P[i1], P[i2]) <= 1e-14:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if cr(P[i0], P[i1], P[j]) >= 0 and cr(P[i1], P[i2], P[j]) >= 0 and cr(P[i2], P[i0], P[j]) >= 0:
                    ok = False; break
            if ok:
                out.append([i0, i1, i2]); idx.pop(k); done = True; break
        if not done:
            idx.pop(0)
    if len(idx) == 3:
        out.append(idx)
    return np.array(out, int)
