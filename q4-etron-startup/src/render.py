"""Renders the 3D frames.   render.py WORK FONTS OUT FIRST LAST [--pct 100] [--spp 16] [--step 1] [--mask]

Resumable: frames that already exist are skipped. --mask renders where the two screens are visible
(red = MMI, green = instrument cluster) so post.py can lay the live graphics into the shot."""
import argparse, os, time
import bpy
import scene, timeline as T

ap = argparse.ArgumentParser()
for k in ("work", "fonts", "out"):
    ap.add_argument(k)
ap.add_argument("first", type=int); ap.add_argument("last", type=int)
ap.add_argument("--pct", type=int, default=100); ap.add_argument("--spp", type=int, default=0); ap.add_argument("--step", type=int, default=1)
ap.add_argument("--mask", action="store_true"); ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
frames = [f for f in range(T.N_FRAMES + 2) if T.t_of(f - 1) <= T.T_FULL]      # key the whole film even for a partial render: curve handles depend on their neighbours
sc = scene.build(a.work, a.fonts, frames, pct=a.pct, spp=a.spp or 16, parts=("ext", "cabin") if a.mask else ("ext", "chassis", "cabin"))
if a.threads:
    sc.render.threads_mode = "FIXED"; sc.render.threads = a.threads
if a.mask:
    def flat(name, col):
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (*col, 1); e.inputs[1].default_value = 1
        nt.links.new(e.outputs[0], scene.surface_socket(nt)); return m
    K, R, G = flat("k", (0, 0, 0)), flat("r", (1, 0, 0)), flat("g", (0, 1, 0))
    for o in list(bpy.data.objects):
        if o.type == "LIGHT" or o.name.startswith(("glass", "lamp_lens", "rain", "floor", "wall", "line", "tube", "band", "glow", "nose", "glint", "key")):
            bpy.data.objects.remove(o); continue
        if o.type in ("MESH", "FONT"):
            o.data.materials.clear(); o.data.materials.append(R if o.name == "screen_mmi" else G if o.name == "screen_cluster" else K)
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    sc.view_settings.view_transform = "Raw"; sc.view_settings.look = "None"; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0
order = list(range(a.first, a.last + 1, a.step))
if not a.mask:                               # coarse to fine, so problems anywhere in the film show up early
    order.sort(key=lambda f: next(i for i, s in enumerate((16, 8, 4, 2, 1)) if (f - 9) % s == 0))
for f in order:
    p = f"{a.out}/{f:04d}.png"
    if os.path.exists(p) or T.t_of(f) >= T.T_FULL:
        continue
    t0 = time.time(); sc.cycles.samples = a.spp or T.samples(T.t_of(f)); sc.frame_set(f); sc.render.filepath = p[:-4] + ".part.png"; bpy.ops.render.render(write_still=True)
    os.replace(p[:-4] + ".part.png", p); print(f"frame {f} {time.time() - t0:.1f}s", flush=True)
