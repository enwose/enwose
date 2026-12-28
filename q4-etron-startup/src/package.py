"""Finishes the rendered frames and writes the deliverables, then checks them.

package.py WORK FRAMES MASKS OUT [--procs 4]

For each Q4 e-tron screen size: an MP4 and an Android bootanimation.zip.
"""
import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

import post
import timeline as T

SIZES = {"11.6in": (1764, 824), "10.1in": (1540, 720)}
PART0_END = T.N_FRAMES - 20                 # film plus a short hold; the last frame then repeats for as long as booting takes


def one(job):
    f, frames, masks, work, tmp = job
    x = Image.fromarray(post.finish(f, frames, masks, work))
    for name, size in SIZES.items():
        y = x if x.size == size else x.resize(size, Image.LANCZOS)
        y.save(f"{tmp}/{name}/{f:04d}.png", compress_level=1)
    return f


def mp4(src, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(T.FPS), "-i", f"{src}/%04d.png",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
                    "-profile:v", "high", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-movflags", "+faststart", dst], check=True)


def bootzip(src, dst, size):
    def jpg(f, q):
        b = io.BytesIO(); Image.open(f"{src}/{f:04d}.png").convert("RGB").save(b, "JPEG", quality=q, subsampling=0 if q > 93 else 2); return b.getvalue()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:          # Android requires the archive to be stored, not compressed
        z.writestr("desc.txt", f"{size[0]} {size[1]} {T.FPS}\nc 1 0 part0\np 0 0 part1\n")
        for i, f in enumerate(range(1, PART0_END + 1)):
            z.writestr(f"part0/{i:04d}.jpg", jpg(f, 91))
        z.writestr("part1/0000.jpg", jpg(T.N_FRAMES, 96))


def check_zip(p, size):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None, "corrupt entry"
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()), "entries must be stored"
        d = z.read("desc.txt").decode(); assert d.endswith("\n")
        head, *parts = d.split("\n")[:-1]
        assert head == f"{size[0]} {size[1]} {T.FPS}", head
        n = {}
        for ln in parts:
            typ, cnt, pause, path = ln.split(); assert typ in "cp" and int(cnt) >= 0 and int(pause) >= 0
            names = [q for q in z.namelist() if q.startswith(path + "/")]
            assert names == sorted(names) and names, path
            for q in names:
                im = Image.open(io.BytesIO(z.read(q))); assert im.size == size and im.mode == "RGB", (q, im.size, im.mode); im.load()
            n[path] = len(names)
    assert n == {"part0": PART0_END, "part1": 1}, n
    return n


def check_mp4(p, size):
    q = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,color_space", "-of", "default=nw=1", p], capture_output=True, text=True, check=True).stdout
    d = dict(ln.split("=") for ln in q.split())
    assert (int(d["width"]), int(d["height"])) == size and int(d["nb_read_frames"]) == T.N_FRAMES and d["pix_fmt"] == "yuv420p" and d["r_frame_rate"] == f"{T.FPS}/1", d
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("work", "frames", "masks", "out"):
        ap.add_argument(k)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    need = [f for f in range(1, T.N_FRAMES + 1) if T.t_of(f) < T.T_FULL]
    miss = [f for f in need if not os.path.exists(f"{a.frames}/{f:04d}.png")]
    if miss:
        sys.exit(f"{len(miss)} rendered frames missing, first {miss[:5]}")
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="q4film_")
    try:
        for name in SIZES:
            os.makedirs(f"{tmp}/{name}")
        with ProcessPoolExecutor(a.procs) as ex:
            list(ex.map(one, [(f, a.frames, a.masks, a.work, tmp) for f in range(1, T.N_FRAMES + 1)], chunksize=4))
        for name, size in SIZES.items():
            tag = f"{name}_{size[0]}x{size[1]}"
            v, z = f"{a.out}/q4-etron-startup_{tag}.mp4", f"{a.out}/bootanimation_{tag}.zip"
            mp4(f"{tmp}/{name}", v); bootzip(f"{tmp}/{name}", z, size)
            print(f"{os.path.basename(v)}  {os.path.getsize(v) / 1e6:.1f} MB  {check_mp4(v, size)}")
            print(f"{os.path.basename(z)}  {os.path.getsize(z) / 1e6:.1f} MB  {check_zip(z, size)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
