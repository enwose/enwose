"""Audi Q4 e-tron (SUV) exterior surfaces, built from published dimensions.
Axes: x rearward (front axle x=0), y to the car's right (UK driver's side = +y), z up. Metres.
Length 4.588, width 1.865, height 1.632, wheelbase 2.764."""
import numpy as np
from scipy.spatial import cKDTree
from geom import *

WB = 2.764
ZW = 0.372            # wheel centre height / tyre radius
RA = 0.408            # wheel-arch radius
XF, XR = -0.862, 3.726

# ---------------------------------------------------------------- plan outline (widest level)
PLAN = [(-0.862, 0.0), (-0.859, 0.15), (-0.848, 0.30), (-0.824, 0.45), (-0.782, 0.58),
        (-0.712, 0.695), (-0.612, 0.782), (-0.480, 0.843), (-0.320, 0.882), (-0.140, 0.903),
        (0.05, 0.910), (0.35, 0.906), (0.75, 0.902), (1.30, 0.901), (1.85, 0.903),
        (2.35, 0.909), (2.75, 0.914), (3.02, 0.910), (3.22, 0.896), (3.39, 0.868),
        (3.520, 0.812), (3.620, 0.725), (3.682, 0.585), (3.710, 0.41), (3.722, 0.2), (3.726, 0.0)]

I_FRONT = profile([(0.14, .20), (0.19, .115), (0.24, .055), (0.31, .022), (0.40, .006), (0.50, 0.0), (0.62, .004),
                   (0.72, .014), (0.80, .028), (0.87, .048), (0.93, .078), (1.00, .13), (1.10, .24)], .018)
I_REAR = profile([(0.14, .21), (0.20, .135), (0.27, .070), (0.34, .032), (0.43, .010), (0.53, 0.0), (0.62, .002),
                  (0.69, .022), (0.76, .038), (0.88, .040), (0.99, .044), (1.07, .070), (1.16, .13)], .014)

# feature line (shoulder) height along the car
Z_CREASE = profile([(-0.9, .845), (-0.5, .880), (0.0, .912), (0.6, .926), (1.4, .938), (2.2, .955), (2.9, .975), (3.4, .985), (3.8, .985)], .08)
CREASE_SHARP = profile([(-0.9, .55), (-0.4, 1.0), (0.25, 1.0), (0.95, .50), (1.6, .40), (2.2, .75), (2.7, 1.0), (3.3, 1.0), (3.8, .8)], .08)


def side_inset(x, z):
    """How far the body side sits inside the widest plan outline."""
    zc = Z_CREASE(x); t = z - zc
    sh = CREASE_SHARP(x)
    # above the shoulder: a crisp shelf leaning inward, then rolling up to the glass
    tp = 0.5 * (t + np.sqrt(t * t + (0.004 + 0.030 * (1 - sh)) ** 2))
    up = (0.45 + 0.60 * sh) * 0.045 * (1 - np.exp(-tp / 0.045)) + 0.42 * tp + 0.9 * tp * tp
    # below: near vertical, faint undercut under the line
    tb = np.minimum(t, 0)
    under = 0.009 * sh * (1 - np.exp(tb / 0.018)) * np.exp(tb / 0.10)
    # doors: scalloped lower half, flaring to the sill
    dz = z - 0.50
    door = smoothstep(0.42, 0.80, x) * (1 - smoothstep(2.10, 2.42, x))
    scoop = 0.030 * np.exp(-(dz / 0.115) ** 2) * door
    mid = 0.006 * (1 - np.exp(tb / 0.15)) * door
    # rising lower crease
    zl = 0.402 + 0.030 * (x - 0.5)
    tl = z - zl
    crease = -0.010 * np.exp(-np.abs(tl) / 0.035) * door
    # sill turning under
    sill = 0.9 * np.maximum(0.255 - z, 0) + 6.0 * np.maximum(0.255 - z, 0) ** 2
    return up + under + scoop + mid + crease + sill


def blister(x, z, xw, half):
    """quattro shoulders: body swells over the wheel below the shoulder line."""
    zc = Z_CREASE(x)
    a = np.exp(-np.abs((x - xw) / half) ** 3.2)
    b = smoothstep(0.012, -0.030, z - zc)
    c = smoothstep(0.30, 0.62, z)
    return 0.012 * a * b * c


# ---------------------------------------------------------------- top deck and glasshouse
DECK = profile([(-0.95, .800), (-0.86, .868), (-0.76, .925), (-0.62, .966), (-0.42, 1.004), (-0.15, 1.040), (0.12, 1.069), (0.36, 1.090),
                (0.60, 1.100), (1.2, 1.080), (2.2, 1.080), (3.0, 1.100), (3.40, 1.100), (3.62, 1.080), (3.80, 1.03)], .04)

ROOF = profile([(0.00, 0.80), (0.24, 0.970), (0.44, 1.100), (0.70, 1.262), (0.96, 1.415), (1.16, 1.520), (1.30, 1.570), (1.50, 1.598),
                (1.80, 1.612), (2.10, 1.610), (2.45, 1.596), (2.80, 1.572), (3.08, 1.542), (3.26, 1.513), (3.345, 1.470),
                (3.42, 1.375), (3.52, 1.235), (3.62, 1.085), (3.72, 0.93)], .022)

BELT = profile([(-0.1, .755), (0.35, .800), (0.7, .823), (1.2, .834), (1.8, .836), (2.4, .832), (2.9, .815), (3.2, .782), (3.45, .728), (3.7, .65)], .05)


def bonnet(x, y):
    z = DECK(x)
    fr = 1 - smoothstep(0.35, 0.75, x)
    crown = 0.055 * (np.abs(y) / 0.80) ** 2.6 * fr
    # power-dome: two creases converging toward the grille corners
    yc = 0.40 + 0.20 * smoothstep(-0.75, 0.40, x)
    dome = 0.011 * smoothstep(yc + 0.050, yc - 0.012, np.abs(y)) * smoothstep(-0.80, -0.45, x) * fr
    return z - crown + dome


def roof(x, y):
    ay = np.abs(y)
    fr = 1 - smoothstep(0.95, 1.45, x)
    rr = smoothstep(2.95, 3.35, x)
    xs = x - 0.20 * ay ** 2 * fr + 0.18 * ay ** 2 * rr
    crown = 0.048 * (ay / 0.60) ** 2.2 * smoothstep(0.9, 1.5, x)
    return ROOF(xs) - crown * (1 - 0.4 * rr)


def glass_half(x, z):
    t = z - 1.05
    return BELT(x) - 0.36 * t - 0.26 * t * np.maximum(t, 0)


# ---------------------------------------------------------------- regions (2D trims)
ARCHES = [(0.0, ZW), (WB, ZW)]

# side glass outline x,z
DLO = np.array([(0.560, 1.060), (0.780, 1.205), (1.000, 1.340), (1.180, 1.440), (1.330, 1.495), (1.560, 1.522), (1.900, 1.528), (2.250, 1.520),
                (2.600, 1.500), (2.880, 1.468), (3.020, 1.420), (3.110, 1.330), (3.040, 1.215), (2.900, 1.128), (2.40, 1.106), (1.60, 1.084), (0.90, 1.066)])
FDOOR = np.array([(0.470, 0.300), (0.452, 0.560), (0.470, 0.860), (0.505, 1.020), (0.575, 1.085), (0.770, 1.222), (0.985, 1.354), (1.165, 1.455),
                  (1.318, 1.512), (1.520, 1.541), (1.665, 1.545), (1.690, 1.30), (1.700, 1.05), (1.702, 0.60), (1.660, 0.300)])
RDOOR = np.array([(1.670, 0.300), (1.708, 0.60), (1.706, 1.05), (1.696, 1.30), (1.671, 1.545), (1.90, 1.547), (2.25, 1.539), (2.585, 1.520),
                  (2.610, 1.30), (2.600, 1.10), (2.545, 0.90), (2.395, 0.700), (2.325, 0.520), (2.300, 0.300)])

# front view y,z (half)
GRILLE = np.array([(0.0, 0.372), (0.325, 0.372), (0.470, 0.492), (0.492, 0.735), (0.395, 0.838), (0.0, 0.846)])
LAMP = np.array([(0.528, 0.742), (0.512, 0.812), (0.640, 0.838), (0.760, 0.862), (0.838, 0.880), (0.866, 0.868), (0.846, 0.812), (0.780, 0.764), (0.690, 0.734), (0.600, 0.724)])
INTAKE = np.array([(0.572, 0.318), (0.590, 0.478), (0.662, 0.592), (0.772, 0.640), (0.800, 0.598), (0.782, 0.430), (0.722, 0.322)])


def lower_body(X, Y, Z):
    """X (nx,1,1), Y (1,ny,1), Z (1,1,nz) -> implicit function, negative inside."""
    x, y, z = X[:, 0, 0], Y[0, :, 0], Z[0, 0, :]
    out = curve(PLAN, 900, sigma=6)
    full = np.vstack([out, out[::-1][1:-1] * [1, -1]])
    gx, gy = np.meshgrid(x, y, indexing="ij")
    tr = cKDTree(full)
    d, i = tr.query(np.stack([gx.ravel(), gy.ravel()], 1), k=1)
    # smooth signed distance using local tangent plane of the outline
    tn = np.roll(full, -3, 0) - np.roll(full, 3, 0)
    nn = np.stack([tn[:, 1], -tn[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    cen = np.array([1.4, 0.0])
    sg = np.sign(np.sum(nn * (full - cen), 1)); nn *= sg[:, None]
    q = np.stack([gx.ravel(), gy.ravel()], 1) - full[i]
    near = np.sum(q * nn[i], 1)
    sd = np.where(d < 0.02, near, np.sign(near) * d).reshape(gx.shape)

    xx, zz = np.meshgrid(x, z, indexing="ij")
    wf = 1 - smoothstep(-0.80, -0.36, xx)
    wr = smoothstep(3.24, 3.66, xx)
    ins = wf * I_FRONT(zz) + wr * I_REAR(zz) + (1 - wf - wr) * side_inset(xx, zz)
    ins = ins - blister(xx, zz, 0.0, 0.60) - blister(xx, zz, WB, 0.66)
    # soft flare round the arches
    for cx, cz in ARCHES:
        r = np.hypot(xx - cx, zz - cz) - RA
        ins = ins - 0.007 * np.exp(-np.maximum(r, 0) / 0.030) * smoothstep(0.16, 0.34, zz)
    side = sd[:, :, None] + ins[:, None, :]
    top = bonnet(gx, gy)[:, :, None] - Z
    fr = (1 - smoothstep(-0.45, 0.45, x))[:, None, None]
    k = 0.050 + 0.060 * fr * smoothstep(-0.80, -0.45, x)[:, None, None]
    body = smax(side, -top * 0.97, k)
    return smax(body, 0.185 - Z, 0.05)


def glasshouse(X, Y, Z):
    x, y, z = X[:, 0, 0], Y[0, :, 0], Z[0, 0, :]
    gx, gy = np.meshgrid(x, y, indexing="ij")
    xx, zz = np.meshgrid(x, z, indexing="ij")
    R = roof(gx, gy)
    sl = np.gradient(R, x, axis=0)
    top = (Z - R[:, :, None]) / np.sqrt(1 + sl * sl)[:, :, None]
    side = np.abs(Y) * 0.93 - 0.93 * glass_half(xx, zz)[:, None, :]
    k = 0.045 + 0.045 * (smoothstep(1.1, 1.6, x) * (1 - 0.35 * smoothstep(2.9, 3.4, x)))[:, None, None]
    return smax(smax(top, side, k), 1.00 - Z, 0.02)


def body_field(h=0.008):
    xs = np.arange(-0.93, 3.80 + h, h); ys = np.arange(-3 * h, 1.0 + h, h); zs = np.arange(0.14, 1.68 + h, h)
    X, Y, Z = xs[:, None, None], ys[None, :, None], zs[None, None, :]
    L = lower_body(X, Y, Z)
    G = glasshouse(X, Y, Z)
    F = smin(L, G, 0.030)
    return F.astype(np.float32), xs, ys, zs


def maps(F, xs, ys, zs):
    """Outer-surface look-ups: X_front(y,z), Y_side(x,z), Z_top(x,y)."""
    from scipy.interpolate import RegularGridInterpolator as RGI

    def first(Fa, ax):
        neg = Fa < 0
        i = np.argmax(neg, 0); ok = neg.any(0); i = np.maximum(i, 1)
        a = np.take_along_axis(Fa, (i - 1)[None], 0)[0]; b = np.take_along_axis(Fa, i[None], 0)[0]
        t = a / (a - b + 1e-12)
        return np.where(ok, ax[i - 1] + t * (ax[i] - ax[i - 1]), np.nan)

    def fill(A):
        from scipy.ndimage import distance_transform_edt
        bad = np.isnan(A)
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        return A[tuple(idx)]
    xf = first(F, xs)
    ysd = first(np.moveaxis(F, 1, 0)[::-1], ys[::-1])
    zt = first(np.moveaxis(F, 2, 0)[::-1], zs[::-1])
    kw = dict(bounds_error=False, fill_value=None)
    fx, fy, fz = RGI((ys, zs), fill(xf), **kw), RGI((xs, zs), fill(ysd), **kw), RGI((xs, ys), fill(zt), **kw)
    st = lambda a, b: np.stack(np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float)), -1)
    ev = lambda f, s: f(s).reshape(s.shape[:-1])          # keeps scalars scalar
    return (lambda y, z: ev(fx, st(np.abs(y), z))), (lambda x, z: ev(fy, st(x, z))), (lambda x, y: ev(fz, st(x, np.abs(y))))


def skin(h=0.008):
    F, xs, ys, zs = body_field(h)
    m = isosurface(F, xs, ys, zs)
    m, _ = split(m, -m[0][:, 1])
    return m


if __name__ == "__main__":
    import sys, time
    t = time.time()
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.012
    m = skin(h)
    v = m[0]
    print("verts", len(v), "faces", len(m[1]), "time", round(time.time() - t, 1))
    print("x", v[:, 0].min().round(3), v[:, 0].max().round(3), "L", np.ptp(v[:, 0]).round(3), "W", (2 * v[:, 1].max()).round(3), "z", v[:, 2].min().round(3), v[:, 2].max().round(3))
    np.savez(sys.argv[2], v=m[0], f=m[1], n=m[2])
