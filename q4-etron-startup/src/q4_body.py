"""Audi Q4 e-tron (SUV) exterior surfaces.
Proportions, outlines and feature lines are measured from Audi's published dimension drawing (length 4588, width 1865,
height 1632, wheelbase 2764); surfaces between the drawn lines are modelled by eye.
Axes: x rearward (front axle x=0), y to the car's right (UK driver's side = +y), z up. Metres."""
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from scipy.spatial import cKDTree
from geom import *

WB = 2.764
ZW = 0.368            # wheel centre height / tyre radius
RA = 0.435            # wheel-arch opening radius
RC = 0.490            # outer edge of the arch moulding
XF, XR = -0.862, 3.726
ARCHES = [(0.0, ZW), (WB, ZW)]
HANDLES = [(1.442, 0.970), (2.436, 0.986)]

# ---------------------------------------------------------------- plan outline (widest level), nose to tail
PLAN = [(-0.862, 0.0), (-0.860, 0.15), (-0.850, 0.30), (-0.838, 0.42), (-0.817, 0.52), (-0.785, 0.605), (-0.755, 0.660), (-0.725, 0.712), (-0.695, 0.754),
        (-0.665, 0.789), (-0.635, 0.817), (-0.605, 0.842), (-0.575, 0.859), (-0.545, 0.871), (-0.500, 0.885), (-0.450, 0.896), (-0.400, 0.902), (-0.200, 0.916),
        (0.0, 0.922), (0.20, 0.927), (0.45, 0.930), (0.80, 0.928), (1.20, 0.927), (1.60, 0.923), (1.90, 0.916), (2.20, 0.910), (2.60, 0.908), (3.00, 0.906),
        (3.12, 0.901), (3.20, 0.888), (3.29, 0.865), (3.38, 0.833), (3.47, 0.787), (3.53, 0.747), (3.59, 0.694), (3.65, 0.604), (3.685, 0.520), (3.708, 0.38), (3.720, 0.20), (3.726, 0.0)]

# ---------------------------------------------------------------- nose: inset from the outline, by height (rows) and half-width (columns)
NOSE_Y = [0.0, 0.15, 0.30, 0.42, 0.52, 0.62, 0.72, 0.80, 0.86, 0.90]
NOSE = {0.140: (.30, .30, .30, .29, .28, .26, .24, .20, .17, .15),
        0.200: (.19, .19, .19, .185, .175, .16, .135, .105, .085, .07),
        0.240: (.065, .065, .065, .067, .070, .070, .065, .052, .040, .032),
        0.268: (.006, .006, .007, .009, .013, .017, .021, .024, .025, .024),
        0.285: (.001, .001, .002, .004, .008, .013, .018, .022, .023, .022),
        0.310: (.004, .004, .005, .008, .012, .018, .022, .023, .023, .021),
        0.350: (.012, .012, .014, .018, .024, .030, .030, .026, .022, .019),
        0.430: (.006, .006, .008, .014, .022, .030, .026, .014, .010, .009),
        0.490: (.008, .008, .010, .016, .024, .031, .023, .010, .007, .008),
        0.560: (.012, .012, .013, .019, .028, .035, .026, .010, .006, .008),
        0.650: (.013, .013, .016, .024, .037, .043, .033, .018, .010, .009),
        0.720: (.016, .016, .020, .032, .048, .060, .052, .034, .021, .015),
        0.780: (.021, .021, .026, .040, .058, .076, .070, .051, .036, .026),
        0.820: (.030, .030, .036, .050, .066, .083, .080, .063, .048, .035),
        0.850: (.048, .048, .053, .062, .076, .092, .090, .076, .058, .044),
        0.880: (.068, .068, .073, .082, .092, .104, .102, .090, .072, .056),
        0.930: (.115, .115, .120, .130, .140, .146, .134, .120, .096, .078),
        1.000: (.20, .20, .20, .20, .20, .20, .19, .18, .15, .13),
        1.120: (.36, .36, .36, .36, .36, .36, .34, .32, .28, .25)}
NOSE_TOL = 0.002
I_REAR = profile([(0.14, .55), (0.22, .40), (0.25, .315), (0.28, .205), (0.31, .110), (0.34, .058), (0.37, .018), (0.40, .004), (0.47, .001), (0.55, .003), (0.58, .010),
                  (0.61, .026), (0.70, .031), (0.73, .058), (0.79, .080), (0.82, .097), (0.88, .108), (0.94, .117), (0.97, .100), (1.00, .068), (1.03, .067),
                  (1.06, .087), (1.09, .110), (1.12, .142), (1.17, .21), (1.25, .33)], .007)

# ---------------------------------------------------------------- flank: feature lines (height) and how far each sits inside the outline
Z_FEAT = profile([(-0.4, .872), (0.28, .906), (1.35, .957), (2.32, .989), (2.9, 1.005), (3.7, 1.01)], .08)          # line through the door handles
SHARP = profile([(-0.4, 0), (0.22, 0), (0.42, 1), (2.30, 1), (2.60, 0), (3.7, 0)], .05)
Z_BELT = profile([(-0.4, 1.02), (0.06, 1.052), (0.20, 1.086), (0.30, 1.103), (0.42, 1.106), (0.65, 1.094), (0.90, 1.085), (1.34, 1.105), (1.63, 1.115), (2.20, 1.137), (2.60, 1.150),
                  (2.90, 1.157), (3.30, 1.155), (3.7, 1.10)], .05)
Y_BELT = profile([(-0.4, .775), (0.06, .795), (0.20, .780), (0.30, .780), (0.42, .797), (0.65, .812), (0.90, .816), (1.50, .806), (2.00, .792), (2.20, .783), (2.40, .772), (2.60, .757),
                  (2.80, .742), (2.90, .732), (3.10, .715), (3.30, .695), (3.50, .650), (3.7, .56)], .05)
Z_FOLD = profile([(0.0, .455), (0.55, .490), (1.35, .543), (2.25, .597), (2.9, .62), (3.27, .690), (3.7, .715)], .05)   # top of the lower-door ledge
Z_CLAD = profile([(0.40, .355), (0.53, .360), (0.80, .418), (1.10, .445), (1.35, .4625), (1.70, .482), (1.95, .488), (2.06, .474), (2.20, .421), (2.34, .419)], .012)   # joint of the sill moulding
Z_SILL = profile([(0.40, .250), (0.52, .252), (0.75, .275), (1.35, .295), (1.95, .309), (2.10, .300), (2.28, .266), (2.4, .262)], .03)

# muscles over the wheels: height where they start to roll in, and how far they are sunk into the flank along the car
FM_Z = profile([(-0.70, .67), (-0.50, .735), (-0.36, .792), (-0.20, .826), (0.0, .862), (0.47, .895), (0.90, .900), (1.6, .90)], .06)
FM_I = profile([(-0.7, .004), (0.25, .004), (0.47, .006), (0.62, .012), (0.89, .031), (1.10, .060), (1.6, .16)], .06)
RM_Z = profile([(1.6, .895), (2.70, .895), (3.00, .877), (3.15, .861), (3.35, .846), (3.7, .83)], .06)
RM_I = profile([(1.6, .13), (2.00, .046), (2.19, .013), (2.40, .003), (2.60, .003), (3.7, .003)], .05)


def soft(a, w):
    """max(a, 0) with a rounded corner of width w."""
    return 0.5 * (a + np.sqrt(a * a + w * w))


def flank(x, z, half):
    """Inset of the car's side from the widest outline: recessed doors between proud arches and sill, with a muscle over each wheel."""
    zf, zb = Z_FEAT(x), Z_BELT(x)
    fi, bi = 0.031, half - Y_BELT(x)
    u = z - zf
    w = 0.004 + 0.050 * (1 - SHARP(x))
    tp = 0.5 * (u + np.sqrt(u * u + w * w))
    q = np.clip(tp / (zb - zf), 0, 3)
    base = fi + (bi - fi) * (0.82 * q + 0.18 * q * q)
    v = np.maximum(-u, 0)
    base = base + 0.0042 * SHARP(x) * (1 - np.exp(-v / 0.010)) * np.exp(-v / 0.05)
    base = base + DOOR(np.clip(v / (zf - Z_FOLD(x)), 0, 1.6))
    sl = 0.28 + 0.24 * smoothstep(0.45, 2.0, x)
    out = smin(base, sl * soft(z - (Z_FOLD(x) - 0.0385 / sl), 0.012), 0.012)                                     # lower ledge, facing further up toward the rear
    for (cx, cz), r in zip(ARCHES, (0.511, 0.511)):
        d = np.hypot(x - cx, np.maximum(z - cz, 0) + 0.12 * np.minimum(z - cz, 0))
        out = smin(out, 0.95 * soft(d - r, 0.012) - 0.0035 * smoothstep(RC + 0.007, RC - 0.007, d), 0.012)       # flared arches with their moulding
    ahead = 0.05 * smoothstep(-0.42, -0.30, x)                                                                   # ahead of the front wheel the wing runs straight down into the bumper
    for zz, ii, c, lo in ((FM_Z(x), FM_I(x), 2.9, ahead), (RM_Z(x), RM_I(x), 2.5, 0.05)):
        out = smin(out, ii + c * np.maximum(z - zz, 0) ** 2 + lo * smoothstep(zz - 0.02, zz - 0.24, z), 0.014)
    for hx, hz in HANDLES:                                                                                       # hand recess behind each door handle
        out = out + 0.020 * np.clip(1 - ((x - hx) / 0.122) ** 2 - ((z - hz) / 0.036) ** 2, 0, 1) ** 1.5
    return out


DOOR = profile([(-0.3, 0), (0.0, 0), (0.12, .0008), (0.35, -.003), (0.60, -.001), (0.84, .0065), (1.0, .0075), (1.6, .0075)], .04)


def insets(out, z):
    """Inset table: outline sample x height."""
    xo, yo = out[:, 0], out[:, 1]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(xo), np.diff(yo)))]
    X, Z = np.meshgrid(xo, z, indexing="ij")
    side = flank(X, Z, np.maximum(yo, 0.3)[:, None])
    zs = np.array(sorted(NOSE)); V = np.array([NOSE[k] for k in zs])
    grow = np.maximum.accumulate(yo[: np.argmax(yo) + 1]); col = np.interp(NOSE_Y, grow, s[: len(grow)])
    lip = PchipInterpolator(col, PchipInterpolator(zs, V, axis=0)(np.clip(z, zs[0], zs[-1])), axis=1)(np.clip(s, 0, col[-1])).T
    k = zs > 0.4                                                                    # above the lip: one fair surface through the measurements (tolerance NOSE_TOL)
    fair = RectBivariateSpline(np.r_[-col[4:0:-1], col], zs[k], np.hstack([V[k][:, 4:0:-1], V[k]]).T, s=NOSE_TOL ** 2 * k.sum() * (len(col) + 4))
    fair = fair(np.clip(s, 0, col[-1]), np.clip(z, zs[k][0], zs[k][-1]))
    up = smoothstep(0.43, 0.50, z)[None]
    nose = gaussian_filter(lip * (1 - up) + fair * up, (0.026 / np.median(np.diff(s)), 0.0045 / (z[1] - z[0])), mode="nearest")
    # the fold running from the lamp's inner corner under the lamp and out to the side intake
    hz = np.interp(yo, [0.50, 0.535, 0.80, 0.86], [0.640, 0.652, 0.684, 0.700])[:, None]
    on = (smoothstep(0.515, 0.560, yo) * (1 - smoothstep(0.74, 0.82, yo)))[:, None]
    nose = nose + 0.017 * on * smoothstep(0.003, -0.007, Z - hz) * np.exp(-np.maximum(hz - Z, 0) / 0.075)
    # facet leading into the side intake
    yl = np.interp(z, [0.395, 0.49, 0.665], [0.800, 0.652, 0.748])[None]
    facet = np.clip((yo[:, None] - yl) * 0.24, 0, 0.026) * smoothstep(0.392, 0.415, Z) * (1 - smoothstep(0.655, 0.685, Z))
    nose = nose + facet * (1 - smoothstep(0.822, 0.838, yo))[:, None]
    wf = (1 - smoothstep(-0.56, -0.40, xo))[:, None]; wr = smoothstep(3.32, 3.62, xo)[:, None]
    ins = wf * nose + wr * I_REAR(Z) + (1 - wf - wr) * side
    # sill and bumper ends turn under
    a, b = smoothstep(0.36, 0.50, xo), smoothstep(2.26, 2.40, xo)
    zl = (0.262 * (1 - a) + Z_SILL(xo) * a * (1 - b) + 0.300 * b)[:, None]
    dz = np.maximum(zl - Z, 0)
    return ins + (1 - wf) * (0.55 * dz + 9.0 * dz ** 2)


# ---------------------------------------------------------------- bonnet, cowl, belt shelf
DECK = faired([(-0.95, .700), (-0.86, .795), (-0.80, .857), (-0.75, .917), (-0.70, .946), (-0.65, .968), (-0.60, .986), (-0.50, 1.015), (-0.40, 1.038), (-0.30, 1.056), (-0.20, 1.071),
                (-0.10, 1.084), (0.0, 1.096), (0.06, 1.103), (0.15, 1.113), (0.25, 1.120), (0.60, 1.120)], [(-0.60, 0.15, 4)], .012)
CROWN = profile([(-0.95, .20), (-0.80, .175), (-0.74, .148), (-0.53, .095), (-0.30, .060), (-0.10, .052), (0.10, .050), (0.60, .050)], .05)
DOME_IN = profile([(-0.95, .41), (-0.69, .432), (-0.50, .460), (-0.30, .492), (-0.10, .525), (0.0, .565), (0.10, .650), (0.20, .740), (0.4, .80)], .03)
DOME_OUT = profile([(-0.95, .20), (-0.70, .445), (-0.60, .590), (-0.50, .685), (-0.40, .730), (-0.30, .755), (-0.10, .774), (0.10, .784), (0.4, .79)], .03)
COWL_LINE = profile([(0, .0585), (.20, .062), (.40, .080), (.53, .108), (.63, .155), (.68, .197), (.72, .232), (.755, .300), (.80, .420), (1.2, .420)], .008)     # rear edge of the bonnet and wings


def deck(x, y):
    """Upper limit of the lower body: bonnet, then the slot below the windscreen, then a narrow shelf along the window line."""
    ay = np.abs(y)
    bon = DECK(x) - CROWN(x) * (ay / 0.80) ** (2.2 + 2.4 * smoothstep(-0.70, 0.24, x))              # flatter across toward the windscreen
    a, b = ay - DOME_IN(x), DOME_OUT(x) - ay
    bon = bon - 0.0075 * smoothstep(-0.030, 0.070, a) * smoothstep(-0.020, 0.080, b) * smoothstep(-0.72, -0.58, x)
    d = x - COWL_LINE(ay)
    bon = bon - 0.056 * smoothstep(0.0, 0.020, d) * (1 - smoothstep(0.42, 0.75, ay))                 # the slot fades out toward the wings
    belt = Z_BELT(x) + np.minimum(0.60 * (Y_BELT(x) - ay), 0.030 * smoothstep(0.34, 0.56, x))
    k = smoothstep(0.10, 0.36, x) * smoothstep(0.70, 0.77, ay) + smoothstep(0.36, 0.60, x) * (1 - smoothstep(0.70, 0.77, ay))
    return bon * (1 - k) + belt * k


# ---------------------------------------------------------------- glasshouse
ROOF = faired([(-0.10, .940), (0.0, 1.000), (0.095, 1.056), (0.19, 1.110), (0.25, 1.143), (0.30, 1.172), (0.35, 1.200), (0.40, 1.227), (0.45, 1.253), (0.50, 1.279), (0.55, 1.303), (0.60, 1.328),
                (0.70, 1.375), (0.80, 1.420), (0.90, 1.462), (1.00, 1.502), (1.05, 1.519), (1.10, 1.533), (1.20, 1.556), (1.30, 1.571), (1.40, 1.583), (1.50, 1.591), (1.65, 1.599), (1.80, 1.602),
                (2.00, 1.600), (2.20, 1.593), (2.40, 1.581), (2.60, 1.563), (2.75, 1.541), (2.87, 1.518), (2.97, 1.484), (3.05, 1.446), (3.136, 1.401), (3.20, 1.366), (3.30, 1.301), (3.40, 1.236),
                (3.50, 1.167), (3.55, 1.135), (3.60, 1.090), (3.65, 1.035), (3.72, .95)], [(0.095, 1.00, 3), (1.20, 2.60, 4), (3.05, 3.50, 2)], .030)
SPOIL = profile([(2.60, 1.563), (2.75, 1.541), (2.87, 1.524), (3.00, 1.504), (3.10, 1.490), (3.20, 1.473), (3.25, 1.463), (3.40, 1.436)], .02)          # spoiler top
UNDER = profile([(2.60, 1.50), (2.90, 1.455), (3.04, 1.408), (3.15, 1.416), (3.245, 1.441), (3.40, 1.480)], .02)                                   # spoiler underside
GLASS_Y = profile([(0.0, .66), (0.10, .705), (0.20, .748), (0.30, .776), (0.42, .789), (0.55, .791), (0.80, .789), (1.35, .790), (1.60, .786), (2.00, .776), (2.20, .769), (2.40, .758), (2.60, .746),
                   (2.80, .734), (2.90, .727), (3.10, .712), (3.30, .690), (3.50, .655), (3.7, .60)], .05)


def roof(x, y):
    ay = np.abs(y)
    f = 1 - smoothstep(1.00, 1.55, x); r = smoothstep(2.70, 3.10, x)
    q = ay / (0.755 - 0.1554 * (np.clip(x, 0.0, 1.6) - 0.30))                               # 1 at the edge of the windscreen
    xs = x - 0.120 * q ** 2 * f + 0.58 * ay ** 3.05 * r                                     # both screens wrap round at their edges
    return ROOF(xs) - 0.026 * (ay / 0.585) ** 2.2 * smoothstep(1.0, 1.45, x)


def glass_half(x, z):
    t = z - 1.10
    return GLASS_Y(x) - 0.1744 * t - 0.42 * np.maximum(t, 0) ** 2


# ---------------------------------------------------------------- regions (2D trims), all x,z unless noted
DLO = np.array([(0.402, 1.112), (0.592, 1.217), (0.812, 1.326), (0.960, 1.388), (1.102, 1.438), (1.220, 1.470), (1.342, 1.492), (1.492, 1.509), (1.700, 1.519), (1.922, 1.521), (2.130, 1.512), (2.332, 1.498),
                (2.560, 1.478), (2.650, 1.468), (2.690, 1.442), (2.891, 1.206), (2.893, 1.176), (2.868, 1.164), (2.472, 1.153), (1.627, 1.124), (1.342, 1.115), (0.892, 1.094), (0.650, 1.102)])
B_CUT = np.array([(1.631, .235), (1.592, .387), (1.603, .479), (1.584, .543), (1.606, .650), (1.612, .780), (1.620, .905), (1.640, 1.030), (1.684, 1.232), (1.726, 1.516), (1.729, 1.5375)])         # split between the doors
_a = np.deg2rad(np.linspace(114, 173.5, 14))
_arc = np.stack([WB + (RC + .002) * np.cos(_a), ZW + (RC + .002) * np.sin(_a)], 1)
B_CUT = curve(B_CUT, 90, sigma=2.2)
FDOOR = np.vstack([B_CUT, [(1.490, 1.528), (1.339, 1.511), (1.215, 1.4885), (1.096, 1.456), (0.953, 1.406), (0.803, 1.343), (0.592, 1.237), (0.573, 1.170), (0.547, 1.104), (0.518, 1.015), (0.490, .934), (0.476, .820),
                                (0.479, .700), (0.487, .593), (0.504, .420), (0.542, .235)]])
RDOOR = np.vstack([B_CUT[::-1] + [0.0001, 0], [(2.280, .235), (2.274, .400)], _arc[::-1], [(2.599, .934), (2.622, 1.000), (2.624, 1.055), (2.564, 1.161), (2.397, 1.478), (2.380, 1.512), (2.130, 1.531), (1.922, 1.540)]])
B_POST = np.array([(1.655, 1.56), (1.649, 1.500), (1.579, 1.200), (1.555, 1.080), (1.753, 1.080), (1.767, 1.130), (1.786, 1.500), (1.790, 1.56)])            # black posts between the panes
C_POST = np.array([(2.288, 1.56), (2.314, 1.487), (2.474, 1.150), (2.505, 1.080), (2.610, 1.080), (2.566, 1.161), (2.399, 1.475), (2.355, 1.56)])
TAIL = np.array([(3.139, 1.052), (3.165, 1.073), (3.340, 1.078), (3.510, 1.056), (3.900, 1.046), (3.900, .982), (3.600, .966), (3.440, .948), (3.302, .940), (3.215, .990)])
FLAP = np.array([(2.738, .975), (2.752, 1.030), (2.785, 1.072), (2.850, 1.090), (2.985, 1.098), (3.012, 1.080), (3.014, 1.045), (2.985, 1.000), (2.940, .982), (2.850, .976)])          # charging flap, right rear wing

# front view y,z (half)
GRILLE = np.array([(0.0, .500), (0.310, .500), (0.360, .509), (0.400, .540), (0.470, .620), (0.505, .720), (0.510, .785), (0.495, .800), (0.420, .834), (0.360, .840), (0.0, .840)])
GRILLE_O = np.array([(0.0, .466), (0.310, .466), (0.362, .473), (0.420, .530), (0.492, .620), (0.516, .705), (0.520, .790), (0.505, .809), (0.425, .845), (0.380, .851), (0.0, .854)])
LAMP_F = np.array([(0.452, .879), (0.600, .819), (0.600, .746), (0.800, .784), (0.970, .820), (0.970, .990), (0.825, .952), (0.730, .930)])                       # headlamp seen from the front ...
LAMP_S = np.array([(-1.00, .700), (-0.703, .742), (-0.532, .796), (-0.352, .924), (-0.352, .934), (-0.364, .945), (-0.500, .930), (-0.738, .884), (-1.00, .884)])     # ... and from the side
_vz = np.linspace(0.394, 0.668, 40)
_vi = profile([(.394, .809), (.43, .829), (.47, .841), (.52, .846), (.57, .843), (.62, .834), (.668, .814)], .012)(_vz)                # edge between intake and blade
_vo = profile([(.394, .835), (.43, .856), (.47, .868), (.52, .873), (.57, .870), (.62, .860), (.668, .840)], .012)(_vz)                # outer edge of the blade
VENT = np.vstack([np.stack([_vi, _vz], 1)[::-1], [(0.776, .428), (0.750, .500), (0.746, .600), (0.758, .668)]])
VENT_BLADE = np.vstack([np.stack([_vi, _vz], 1), np.stack([_vo, _vz], 1)[::-1]])
MASK = np.array([(0.380, .800), (0.400, .853), (0.452, .880), (0.600, .8185), (0.600, .7460), (0.537, .6545), (0.806, .6805), (0.806, .6690), (0.548, .6415), (0.500, .630), (0.420, .630)])
INTAKE = np.array([(0.0, .301), (0.655, .306), (0.668, .338), (0.660, .346), (0.500, .404), (0.400, .431), (0.0, .434)])


DS, DZ, ZT = 0.00125, 0.0015, (0.10, 1.30)          # spacing of the side-surface table along the outline and in height


def _outline():
    p = curve(PLAN, 5500, sigma=26)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], int(round(s[-1] / DS)) + 1)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


class _Side:
    """The side surface as a table: inset from the outline, by position along the outline and height."""
    def __init__(self):
        self.out = out = _outline(); n = len(out)
        ext = np.vstack([out[1:9][::-1] * [1, -1], out, out[-9:-1][::-1] * [1, -1]])
        t = (ext[9:9 + n] - ext[7:7 + n]); self.ds = np.linalg.norm(np.diff(out, axis=0), axis=1).mean()
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True); self.n = np.stack([-self.t[:, 1], self.t[:, 0]], 1)
        self.n *= np.sign(np.sum(self.n * (out - [1.4, 0.0]), 1))[:, None]
        d2 = (ext[12:12 + n] - 2 * ext[8:8 + n] + ext[4:4 + n]) / (4 * self.ds) ** 2; self.k = -np.sum(d2 * self.n, 1)        # curvature, positive where convex
        self.z = np.arange(ZT[0], ZT[1] + DZ / 2, DZ); tab = insets(out, self.z); self.tab = tab.astype(np.float32); self.cub = spline_filter(tab, 3, mode="nearest"); self.tree = cKDTree(out)

    def plan(self, x, ay):
        """Signed distance to the outline (negative inside) and fractional position along it."""
        p = np.stack([np.ravel(x), np.ravel(ay)], 1); d, i = self.tree.query(p, workers=-1); r = p - self.out[i]
        near = np.sum(r * self.n[i], 1); sd = np.where(d < 0.02, near, np.sign(near) * d)
        u = np.sum(r * self.t[i], 1) / np.clip(1 + self.k[i] * np.clip(near, -0.2, 0.05), 0.4, None)
        return sd, np.clip(i + np.clip(u / self.ds, -1, 1), 0, len(self.out) - 1.001)


_side = None


def side_table():
    global _side
    if _side is None:
        _side = _Side()
    return _side


def _lower(side, x, z, dk):
    body = smax(side, (z - dk) * 0.92, 0.034 - 0.022 * smoothstep(0.05, 0.50, x))
    return smax(body, 0.196 - z, 0.03)


def _glass(x, ay, z, R, sl, gh, sp, un):
    top = (z - R) / np.sqrt(1 + sl * sl)
    g = smax(smax(top, 0.93 * (ay - gh), 0.052), 1.00 - z, 0.02)
    # roof spoiler
    tip = 2.95 + 0.295 * (1 - np.minimum(ay / 0.592, 1.0) ** 2.6) ** (1 / 2.6); crown = 0.026 * (ay / 0.585) ** 2.2
    s = smax(smax(z - (sp - crown), (un - 0.6 * crown) - z, 0.010), np.maximum(x - tip, ay - 0.592), 0.014)
    return smin(g, np.maximum(s, 2.72 - x), 0.012)


def roof_slope(x, y, e=0.004):
    return (roof(x + e, y) - roof(x - e, y)) / (2 * e)


def body_at(p):
    """Implicit function of the whole body at points (n,3); negative inside."""
    S = side_table(); x, ay, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    sd, u = S.plan(x, ay)
    tab = map_coordinates(S.cub, [u, np.clip((z - ZT[0]) / DZ, 0, len(S.z) - 1)], order=3, mode="nearest", prefilter=False)
    return smin(_lower(sd + tab, x, z, deck(x, ay)), _glass(x, ay, z, roof(x, ay), roof_slope(x, ay), glass_half(x, z), SPOIL(x), UNDER(x)), 0.014)


def body_grid(xs, ys, zs):
    S = side_table(); gx, gy = np.meshgrid(xs, np.abs(ys), indexing="ij")
    sd, u = (q.reshape(gx.shape) for q in S.plan(gx, gy)); i = u.astype(int); a = (u - i)[:, :, None].astype(np.float32)
    w = np.clip((zs - ZT[0]) / DZ, 0, len(S.z) - 1.001); k = w.astype(int); b = (w - k).astype(np.float32); T = S.tab[:, k] * (1 - b) + S.tab[:, k + 1] * b
    X, AY, Z = xs[:, None, None], np.abs(ys)[None, :, None], zs[None, None, :]
    low = _lower(sd[:, :, None].astype(np.float32) + T[i] * (1 - a) + T[i + 1] * a, X, Z, deck(gx, gy)[:, :, None])
    up = _glass(X, AY, Z, roof(gx, gy)[:, :, None], roof_slope(gx, gy)[:, :, None], glass_half(X, Z), SPOIL(xs)[:, None, None], UNDER(xs)[:, None, None])
    return smin(low, up, 0.014).astype(np.float32)


def body_field(h=0.008):
    xs = np.arange(-0.93, 3.80 + h, h); ys = np.arange(-3 * h, 1.0 + h, h); zs = np.arange(0.14, 1.68 + h, h)
    return body_grid(xs, ys, zs), xs, ys, zs


def skin_of(F, xs, ys, zs):
    """Right-hand half of the outer skin, exactly on the surface and finer along the creases."""
    m = refine(isosurface(F, xs, ys, zs), body_at)
    m, _ = split(m, -m[0][:, 1])
    return m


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
    return skin_of(*body_field(h))


if __name__ == "__main__":
    import sys, time
    t = time.time()
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.012
    m = skin(h)
    v = m[0]
    print("verts", len(v), "faces", len(m[1]), "time", round(time.time() - t, 1))
    print("x", v[:, 0].min().round(3), v[:, 0].max().round(3), "L", np.ptp(v[:, 0]).round(3), "W", (2 * v[:, 1].max()).round(3), "z", v[:, 2].min().round(3), v[:, 2].max().round(3))
    np.savez(sys.argv[2], v=m[0], f=m[1], n=m[2])
