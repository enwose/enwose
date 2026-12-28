"""Bakes the noise used by the hall into images, so rays do cheap look-ups instead of procedural noise."""
import sys
import numpy as np
from PIL import Image


def fbm(n, base, octaves, seed, gain=.5):
    """Tileable fractal noise on an n x n grid, 0..1, by filtering white noise in frequency space."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n) * n
    r = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    amp = np.zeros_like(r)
    for o in range(octaves):
        k = base * 2 ** o
        amp += gain ** o * np.exp(-((r - k) / (.45 * k)) ** 2) / k
    amp[0, 0] = 0
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * amp).real
    x = (x - x.mean()) / x.std()
    return np.clip(.5 + x * .18, 0, 1)


def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def save(a, p):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(p)


if __name__ == "__main__":
    out = sys.argv[1]
    n = 2048
    m = fbm(n, 9, 6, 11, .66)                         # 40 m tile: standing water, ragged shores
    save(ss(m, .52, .575), out + "/puddle.png")
    fine = .62 * fbm(n, 60, 5, 5, .62) + .38 * fbm(n, 18, 3, 6)
    save(fine, out + "/asphalt.png")                  # 4 m tile: aggregate and wet film
    # wall: black above the line, blue wash beneath it
    H, W = 512, 2048
    z = (1 - (np.arange(H) + .5) / H)[:, None] * 9.0; dz = z - 2.95
    u = np.linspace(0, 2 * np.pi, W)[None]
    cloud = np.asarray(Image.fromarray((fbm(1024, 4, 4, 21) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), float) / 255
    var = np.clip(.42 + 1.25 * cloud + .22 * np.sin(2 * u + .6) + .10 * np.sin(5 * u), .1, 2)
    below = np.exp(-np.maximum(-dz, 0) / 1.15) * (dz <= 0); above = .30 * np.exp(-np.maximum(dz, 0) / .55) * (dz > 0)
    lum = (below + above) * var
    col = np.stack([lum * .26, lum * .50, lum * 1.0], -1) / 2.2
    Image.fromarray((np.clip(col, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)).save(out + "/wall.png")
