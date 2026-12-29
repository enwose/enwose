"""Single source of truth for timing: camera, lights, door, screens. Times in seconds.

  0.0  black; the rings catch the light
  0.9  platform lights up and the battery charges
  1.4  camera pulls back
  2.1  bodywork forms over the platform
  3.0  headlights on; swing round the car in the rain
  4.5  along the side; the driver's door opens
  5.6  into the cabin
  6.7  the MMI wakes
  7.8  the screen fills the picture and is the home screen from here on
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d

FPS = 30
DUR = 9.0
N_FRAMES = int(DUR * FPS)
T_FULL = 7.95                 # from here on the frame *is* the home screen (2D)
STRIP_Z = 2.95
HINGE = (0.520, 0.862, 0.70)
CHASSIS_OFF = 3.30
CABIN_ON = 2.72
FORMED = 3.08                 # bodywork complete; plain materials from here
# MMI display: 11.6 in, 1764 x 824 active area, turned toward the driver
MMI_C = (0.948, 0.000, 0.992)
MMI_W, MMI_H = 0.2670, 0.2670 * 824 / 1764
MMI_YAW, MMI_TILT = np.deg2rad(7.0), np.deg2rad(8.0)

HV_Y, HV_Z = -.012, .8610      # climate bar
ETRON, ETRON_YAW = (.9790, -.252, .9180), np.deg2rad(-2.8)       # small badge on the passenger's side


def t_of(frame):
    return (frame - 1) / FPS


def ramp(t, a, b):
    x = float(np.clip((t - a) / (b - a), 0, 1))
    return x * x * x * (x * (6 * x - 15) + 10)


def track(keys, smooth=0.10):
    """C2 track through keys: monotone cubic, then lightly smoothed in time."""
    k = np.array([[a, *np.atleast_1d(b)] for a, b in keys], float)
    tt = np.arange(k[0, 0] - 1.0, k[-1, 0] + 1.0, 0.005)
    p = PchipInterpolator(k[:, 0], k[:, 1:])(np.clip(tt, k[0, 0], k[-1, 0]))
    p = gaussian_filter1d(p, smooth / 0.005, axis=0, mode="nearest")
    cs = CubicSpline(tt, p)
    return lambda t: cs(t)


# ---------------------------------------------------------------- lights
def studio(t):        # strips and walls
    return 0.03 * ramp(t, .15, .75) + 0.97 * ramp(t, .95, 1.75)


def room(t):          # walls and light line come up as the bodywork forms
    return studio(t) * ramp(t, 2.25, 3.05)


def glint(t):         # light bar sweeping over the rings in the dark
    return ramp(t, .10, .30) * (1 - ramp(t, .95, 1.20))


def glint_x(t):
    return -1.55 + 3.6 * float(np.clip((t - .10) / 1.05, 0, 1))


def key(t):           # overhead key for the platform only
    return ramp(t, .85, 1.6) * (1 - ramp(t, 1.75, 2.30))


def outside(t):       # light only the bodywork needs; off once the camera is in the cabin
    return studio(t) * (1 - ramp(t, 5.70, 6.05))


def ceiling(t):       # tubes over the car
    return studio(t) * (1 - ramp(t, 5.80, 6.30))


def unseen(t):        # parts behind the camera once it is in the cabin
    return t > 6.05


def samples(t):
    return 14 if t < 5.9 else 12


def form_glow(t):     # brightness of the forming edge
    return 5.0 - 3.6 * ramp(t, 2.42, 2.72)


def charge_front(t):  # x position of the charge wave through the pack
    return 0.30 + 2.2 * ramp(t, .80, 2.05)


def core_gain(t):
    return ramp(t, .75, 1.1) * (1 - ramp(t, 2.30, 2.75))


def letter(t):
    return .16 * ramp(t, .85, 1.25)


def form_plane(t):    # bodywork visible where x + .55 z > this value
    return 3.0 + (-1.35 - 3.0) * ramp(t, 1.95, 3.05) if t > 1.90 else 99.0


def drl(t):
    # double-tap welcome sequence
    a = ramp(t, 2.95, 3.10) * (1 - .75 * ramp(t, 3.14, 3.22)) + .75 * ramp(t, 3.26, 3.42)
    return 26.0 * min(a, 1.0) + .02


def lamp_eye(t):
    return 5.0 * ramp(t, 3.30, 3.60)


def tail(t):
    return .10 + 2.2 * ramp(t, 3.05, 3.4)


def rain(t):
    return .55 * ramp(t, 2.3, 3.2) * (1 - ramp(t, 6.05, 6.55))


def ambient(t):
    return 1.7 * ramp(t, 5.0, 5.8)


def icons(t):
    return .85 * ramp(t, 5.2, 5.9)


def cabin_fill(t):
    return ramp(t, 4.7, 5.7)


def cluster(t):
    return ramp(t, 5.25, 5.75)


def mmi_wake(t):      # progress of the tile cascade
    return float(np.clip((t - 6.65) / 0.95, 0, 1))


def door_angle(t):    # radians; +y side door swings outward about the front hinge
    return np.deg2rad(68.0) * ramp(t, 4.45, 5.60)


# ---------------------------------------------------------------- camera
_n = np.array([np.cos(MMI_YAW) * np.cos(MMI_TILT), np.sin(MMI_YAW) * np.cos(MMI_TILT), np.sin(MMI_TILT)])
END_LENS = 34.0
END_LOC = tuple(np.array(MMI_C) + _n * (0.0004 + MMI_W * END_LENS / 36.0))      # screen exactly fills the frame
NEAR = tuple(np.array(MMI_C) + _n * 0.42)

#            t     position                    look-at                 lens  roll
CAM = [
    (0.00, (0.500, 0.000, 0.985), (0.738, 0.000, 0.392), 50.0, 0),
    (0.80, (0.440, 0.000, 1.000), (0.742, 0.000, 0.392), 46.0, 0),
    (1.40, (0.150, 0.030, 1.170), (0.800, 0.000, 0.380), 37.0, 0),
    (1.90, (-0.750, 0.120, 1.700), (0.760, 0.010, 0.400), 33.0, 0),
    (2.40, (-2.100, 0.450, 2.050), (0.620, 0.040, 0.560), 33.0, 0),
    (2.90, (-3.300, 1.350, 1.700), (0.600, 0.060, 0.700), 35.0, 0),
    (3.40, (-3.650, 2.750, 1.180), (0.720, 0.080, 0.720), 36.0, 0),
    (3.90, (-2.650, 4.150, 0.940), (0.950, 0.060, 0.740), 37.0, 0),
    (4.40, (-0.700, 4.700, 0.920), (1.120, 0.050, 0.790), 37.0, 0),
    (4.90, (0.850, 3.750, 1.020), (1.150, 0.100, 0.880), 35.0, 0),
    (5.35, (1.480, 2.300, 1.170), (1.120, 0.250, 1.000), 28.0, 0),
    (5.75, (1.560, 1.180, 1.215), (1.020, 0.120, 1.040), 23.0, 0),
    (6.15, (1.520, 0.600, 1.205), (0.950, 0.080, 1.055), 21.5, 0),
    (6.60, (1.480, 0.270, 1.165), (0.930, 0.030, 1.035), 23.0, 0),
    (7.15, tuple(np.array(NEAR) + [0.10, 0.035, 0.020]), MMI_C, 29.0, 0),
    (7.75, END_LOC, MMI_C, END_LENS, 0),
    (8.40, END_LOC, MMI_C, END_LENS, 0),
]
_loc = track([(k[0], k[1]) for k in CAM], .10)
_tgt = track([(k[0], k[2]) for k in CAM], .10)
_len = track([(k[0], k[3]) for k in CAM], .10)
_rol = track([(k[0], k[4]) for k in CAM], .10)


def camera(t):
    return tuple(map(float, _loc(t))), tuple(map(float, _tgt(t))), float(_rol(t)[0]), float(_len(t)[0])
