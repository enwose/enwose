"""e-tron platform for the opening shot: battery, drive units, suspension, HV cables, badge."""
import numpy as np
from geom import *
from q4_body import WB, ZW
from q4_parts import rings

BX0, BX1, BY, BZ0, BZ1 = 0.470, 2.180, 0.720, 0.190, 0.335     # battery case


def rrect(x0, x1, y, r, n=8, notch=0.0):
    pts = []
    for cx, cy, a0 in ((x1 - r, y - r, 0), (x0 + r, y - r, 90), (x0 + r, -y + r, 180), (x1 - r, -y + r, 270)):
        for a in np.deg2rad(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts)


def build():
    P = {}
    # tray, side rails, lid
    P["bat_tray"] = (prism(rrect(BX0, BX1, BY, 0.07), BZ0, BZ1 - 0.02, "xy", 0.008), "cast")
    rails = []
    for sy in (-1, 1):
        rails.append(box((1.325, sy * (BY + 0.040), 0.262), (1.62, 0.052, 0.120), 0.010))
        for z in (0.232, 0.292):
            rails.append(box((1.325, sy * (BY + 0.068), z), (1.60, 0.012, 0.016), 0.004))
        for x in np.linspace(0.58, 2.07, 11):
            rails.append(lathe([(0, 0.012), (0.011, 0.012), (0.013, 0.008), (0.013, 0)], 14, "z", (x, sy * (BY + 0.040), 0.322)))
    P["bat_rails"] = (merge(*rails), "alu")
    P["bat_deck"] = (prism(rrect(BX0 + 0.030, BX1 - 0.030, BY - 0.028, 0.05), BZ1 - 0.03, BZ1 - 0.006, "xy", 0.006), "satin_black")
    # cell modules: 2 x 6, each a finned black casting over a lit core
    mods, cores, bolts, seams = [], [], [], []
    X = np.linspace(BX0 + 0.145, BX1 - 0.145, 6); px = X[1] - X[0]
    for i, x in enumerate(X):
        for sy in (-1, 1):
            yc = sy * 0.432
            cores.append(box((x, yc, BZ1 + 0.004), (px - 0.045, 0.470, 0.016), 0.003))
            for k in range(9):
                yy = yc + (k - 4) * 0.0535
                mods.append(box((x, yy, BZ1 + 0.013), (px - 0.030, 0.0335, 0.030), 0.006))
            for ex in (-1, 1):
                mods.append(box((x + ex * (px / 2 - 0.018), yc, BZ1 + 0.012), (0.018, 0.500, 0.034), 0.005))
                for ey in (-1, 1):
                    bolts.append(lathe([(0, 0.010), (0.0075, 0.010), (0.009, 0.007), (0.009, 0)], 10, "z", (x + ex * (px / 2 - 0.018), yc + ey * 0.262, BZ1 + 0.008)))
    P["bat_mods"] = (merge(*mods), "module"); P["bat_cores"] = (merge(*cores), "core"); 
    # centre spine that carries the badge (stands in for the RS7's engine cover)
    prof = [(BX0 - 0.02, 0.128), (BX0 + 0.05, 0.150), (1.30, 0.142), (BX1 - 0.08, 0.120), (BX1 - 0.01, 0.092)]
    ring = np.array(prof + [(a, -b) for a, b in prof[::-1]])
    P["spine"] = (prism(ring, BZ1 - 0.01, BZ1 + 0.058, "xy", 0.012), "spine")
    ribs = []
    for y in (-0.040, 0.040):
        ribs.append(box((1.42, y, BZ1 + 0.0595), (1.00, 0.012, 0.006), 0.0025))
    P["spine_ribs"] = (merge(*ribs), "satin_black")
    ed = []
    for sy in (-1, 1):
        pts = np.array([(a, sy * (b + 0.006), BZ1 + 0.052) for a, b in prof])
        ed.append(tube(curve(pts, 60), 0.0055, 10))
        for x in np.linspace(0.62, 2.0, 7):
            yb = np.interp(x, [p[0] for p in prof], [p[1] for p in prof])
            bolts.append(lathe([(0, 0.010), (0.007, 0.010), (0.0085, 0.007), (0.0085, 0)], 12, "z", (x, sy * (yb - 0.018), BZ1 + 0.056)))
    P["spine_edge"] = (merge(*ed), "chrome"); P["bat_bolts"] = (merge(*bolts), "bright")

    # drive units
    def motor(cx, cy, cz, R, L, name, big):
        pr = [(0, L / 2 + .012), (R * .45, L / 2 + .012), (R * .50, L / 2), (R * .92, L / 2 - .004), (R, L / 2 - .02), (R, -L / 2 + .02), (R * .92, -L / 2 + .004), (0, -L / 2)]
        parts = [lathe(pr, 72, "y", (cx, cy, cz))]
        for k in np.linspace(-L / 2 + .045, L / 2 - .045, 9 if big else 6):
            parts.append(lathe([(R, k - .004), (R + .009, k - .003), (R + .009, k + .003), (R, k + .004)], 72, "y", (cx, cy, cz)))
        parts.append(lathe([(0, .09), (R * .80, .09), (R * .86, .07), (R * .86, -.07), (0, -.09)], 60, "y", (cx + (0.13 if cx < 1 else -0.13), cy + L * .32, cz - .015)))
        P[name] = (merge(*parts), "cast")
        P[name + "_inv"] = (merge(box((cx + .02, cy - .04, cz + R + .055), (.30, .34, .085), .018), *[box((cx + .02 + dx, cy - .04, cz + R + .101), (.012, .28, .010), .003) for dx in np.linspace(-.11, .11, 7)]), "satin_black")
    motor(0.045, 0.02, 0.372, 0.118, 0.30, "motor_f", False)
    motor(WB - 0.03, 0.02, 0.372, 0.138, 0.36, "motor_r", True)

    # subframes + suspension
    sub, arms, spr, damp = [], [], [], []
    for x0, s in ((0.0, 1), (WB, -1)):
        for dx in (-0.235, 0.235):
            sub.append(tube(curve([(x0 + dx, -.52, .26), (x0 + dx, -.28, .222), (x0 + dx, .28, .222), (x0 + dx, .52, .26)], 40), .026, 12))
        for sy in (-1, 1):
            sub.append(tube(curve([(x0 - .33, sy * .40, .27), (x0, sy * .43, .235), (x0 + .33, sy * .40, .27)], 24), .024, 12))
            for dx in (-.17, .15):
                arms.append(tube(curve([(x0 + dx, sy * .42, .252), (x0 + dx * .55, sy * .57, .262), (x0 + dx * .1, sy * .685, .285)], 20), np.linspace(.019, .013, 20), 10))
            arms.append(tube([(x0, sy * .16, ZW), (x0, sy * .70, ZW)], .0155, 14))
            for yb in (.21, .60):
                arms.append(lathe([(0.016, -.045), (.036, -.035), (.040, 0), (.036, .035), (.016, .045)], 24, "y", (x0, sy * yb, ZW)))
            arms.append(box((x0, sy * .688, ZW), (.10, .045, .20), .018))
            t = np.linspace(0, 1, 150); a = t * 2 * np.pi * 5.5
            c0 = np.array([x0 + s * .055, sy * .60, .36]); c1 = np.array([x0 + s * .085, sy * .545, .74])
            ax = (c1 - c0) / np.linalg.norm(c1 - c0); u = np.cross(ax, [1, 0, 0]); u /= np.linalg.norm(u); w = np.cross(ax, u)
            cp = c0 + (c1 - c0) * (0.24 + 0.72 * t[:, None])
            spr.append(tube(cp + .062 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w), .0068, 8))
            damp.append(tube([c0, c0 + (c1 - c0) * .58], .026, 16)); damp.append(tube([c0 + (c1 - c0) * .55, c1], .011, 12))
            damp.append(lathe([(0, .02), (.070, .012), (.074, 0), (0, -.006)], 28, "z", c1 + [0, 0, .004]))
    P["subframes"] = (merge(*sub), "satin_black"); P["arms"] = (merge(*arms), "alu"); P["springs"] = (merge(*spr), "spring"); P["dampers"] = (merge(*damp), "alu")

    # front structure ahead of the battery: crash beam, longitudinals, radiator, reservoirs
    fs = [tube(curve([(-.60, -.62, .50), (-.665, -.30, .505), (-.675, 0, .505), (-.665, .30, .505), (-.60, .62, .50)], 40), .034, 14, flat=1.5)]
    for sy in (-1, 1):
        fs.append(tube(curve([(-.60, sy * .50, .50), (-.25, sy * .50, .51), (.20, sy * .50, .50), (.46, sy * .54, .36)], 30), .040, 14, flat=1.25))
    P["structure"] = (merge(*fs), "alu")
    P["radiator"] = (merge(box((-.545, 0, .47), (.045, .86, .36), .010), *[box((-.572, 0, z), (.006, .82, .004), .001) for z in np.linspace(.315, .625, 16)]), "satin_black")

    # high-voltage cables (orange, as on every e-tron)
    cab = []
    for dy in (-.030, .0, .030):
        cab.append(tube(curve([(.50, .0 + dy, .372), (.40, .03 + dy, .41), (.28, .055 + dy, .50), (.17, .02 + dy, .548), (.10, -.02 + dy, .552)], 50), .0115, 12))
    for dy in (-.022, .022):
        cab.append(tube(curve([(2.15, .02 + dy, .370), (2.28, .05 + dy, .42), (2.44, .05 + dy, .52), (2.60, .0 + dy, .572)], 50), .0115, 12))
    cab.append(tube(curve([(.16, -.20, .555), (.20, -.33, .60), (.12, -.43, .62), (-.10, -.44, .60), (-.32, -.40, .58), (-.44, -.30, .60)], 60), .010, 12))
    cab.append(tube(curve([(.12, .17, .556), (.05, .30, .60), (.02, .315, .61)], 30), .010, 12))
    P["hv"] = (merge(*cab), "orange")
    con = [box((.505, 0, .372), (.05, .12, .034), .008), box((2.145, .02, .370), (.05, .10, .034), .008), box((.11, -.02, .552), (.05, .11, .032), .008)]
    P["hv_conn"] = (merge(*con), "orange")
    cool = []
    for sy, a in ((-1, .10), (1, .06)):
        cool.append(tube(curve([(.47, sy * .24, .33), (.36, sy * .30, .40), (.10, sy * .33, .44), (-.20, sy * .30, .46), (-.50, sy * .26, .50)], 60), .014, 12))
    P["coolant"] = (merge(*cool), "rubber")

    # badge on the spine: rings face up, read from the front of the car
    v, f, n = rings((0, 0, 0), 0.0860, 0.0088, depth=0.62, seg=128, tseg=16)
    # local (-x normal, y right, z up) -> normal +z, text reads when looking rearward/down from the nose
    vv = np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1); nn = np.stack([n[:, 2], n[:, 1], -n[:, 0]], 1)
    P["badge_rings"] = ((vv + [BADGE_X, 0, BZ1 + 0.0605], f, nn), "chrome")
    return P


BADGE_X = 0.800


if __name__ == "__main__":
    import pickle
    import sys
    parts = {k: (m, mat, "chassis") for k, (m, mat) in build().items()}
    pickle.dump(parts, open(sys.argv[1] + "/chassis.pkl", "wb"))
    print("chassis parts", len(parts), "faces", sum(len(p[0][1]) for p in parts.values()))
