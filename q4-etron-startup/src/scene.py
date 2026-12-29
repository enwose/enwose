"""Builds the Blender scene: materials, wet hall, light strips, rain, car, animation."""
import math
import os
import pickle
import sys

import bpy
import addon_utils  # only importable once bpy has loaded
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as T  # noqa: E402


# ---------------------------------------------------------------- helpers
def new_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def pbr(name, col, rough=.5, metal=0.0, coat=0.0, emit=0.0, ecol=None, alpha=1.0, spec=.5):
    m, nt, b = new_mat(name)
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .012
    b.inputs["Alpha"].default_value = alpha
    if emit:
        b.inputs["Emission Color"].default_value = (*(ecol or col), 1); b.inputs["Emission Strength"].default_value = emit
    return m


def N(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def math_node(nt, op, a, b=None, c=None, clamp=False):
    n = N(nt, "ShaderNodeMath", operation=op, use_clamp=clamp)
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if hasattr(x, "links"):
            nt.links.new(x, n.inputs[i])
        else:
            n.inputs[i].default_value = x
    return n.outputs[0]


def surface_socket(nt):
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    return out.inputs["Surface"]


class Anim:
    """Registers shader sockets / object channels and bakes one key per frame."""
    def __init__(self):
        self.items = []

    def socket(self, sock, fn):
        self.items.append((sock, "default_value", fn))

    def prop(self, owner, path, fn):
        self.items.append((owner, path, fn))

    def bake(self, frames):
        for owner, path, fn in self.items:
            for f in frames:
                v = fn(T.t_of(f))
                setattr(owner, path, v)
                owner.keyframe_insert(path, frame=f)


SLOPE = 0.55


def reveal(mat, anim, fn):
    """Bodywork forms from the tail toward the nose: hide everything ahead of a moving plane, with a glowing edge."""
    nt = mat.node_tree
    surf = surface_socket(nt); src = surf.links[0].from_socket
    geo = N(nt, "ShaderNodeNewGeometry"); sep = N(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    d = math_node(nt, "ADD", sep.outputs["X"], math_node(nt, "MULTIPLY", sep.outputs["Z"], SLOPE))
    thr = N(nt, "ShaderNodeValue"); anim.socket(thr.outputs[0], fn)
    diff = math_node(nt, "SUBTRACT", d, thr.outputs[0])          # >0 visible
    vis = math_node(nt, "GREATER_THAN", diff, 0.0)
    mix = N(nt, "ShaderNodeMixShader"); tr = N(nt, "ShaderNodeBsdfTransparent")
    nt.links.new(vis, mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1])
    e = N(nt, "ShaderNodeEmission"); e.inputs[0].default_value = (.75, .90, 1, 1)
    k = math_node(nt, "EXPONENT", math_node(nt, "MULTIPLY", diff, -38.0))
    gg = N(nt, "ShaderNodeValue"); anim.socket(gg.outputs[0], T.form_glow); nt.links.new(math_node(nt, "MULTIPLY", k, gg.outputs[0]), e.inputs[1])
    add = N(nt, "ShaderNodeAddShader"); nt.links.new(src, add.inputs[0]); nt.links.new(e.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], surf)


def thin_glass(name, tint, refl=1.0, rough=0.0):
    """Single-sheet glazing: fresnel reflection over tinted transmission (no refraction)."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    geo = N(nt, "ShaderNodeNewGeometry"); dot = N(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(geo.outputs["Normal"], dot.inputs[0]); nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
    g = math_node(nt, "SUBTRACT", 1.0, math_node(nt, "ABSOLUTE", dot.outputs["Value"]), clamp=True)
    F = math_node(nt, "ADD", .075, math_node(nt, "MULTIPLY", math_node(nt, "POWER", g, 5.0), .90))      # both faces of the pane
    gl = N(nt, "ShaderNodeBsdfAnisotropic"); gl.inputs["Roughness"].default_value = rough
    tr = N(nt, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*tint, 1)
    mx = N(nt, "ShaderNodeMixShader")
    nt.links.new(math_node(nt, "MULTIPLY", F, refl, clamp=True), mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(gl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], surface_socket(nt))
    return m


# ---------------------------------------------------------------- materials
# the eight colours a 2022 car could be ordered in (base colour, metallic, roughness); colours matched by eye. Choose with Q4_PAINT=name
PAINTS = {"mythos_black": ((.0016, .0019, .0024), 0, .30), "glacier_white": ((.72, .74, .76), 0, .35), "typhoon_grey": ((.060, .064, .070), .8, .32), "floret_silver": ((.42, .44, .46), .85, .32),
          "geyser_blue": ((.13, .19, .25), .75, .32), "navarra_blue": ((.004, .012, .055), .6, .32), "aurora_violet": ((.030, .014, .050), .7, .32), "stone_grey": ((.22, .23, .24), 0, .35)}


def materials(anim, work):
    M = {}
    # body paint: mirror black under clear coat
    m, nt, b = new_mat("paint")
    col, metal, rough = PAINTS[os.environ.get("Q4_PAINT", "mythos_black")]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = .25
    b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = .010
    M["paint"] = m
    M["gloss_black"] = pbr("gloss_black", (.003, .003, .004), .06)
    M["satin_black"] = pbr("satin_black", (.010, .010, .011), .40)
    M["bright"] = pbr("bright", (.42, .44, .47), .24, 1)
    M["dark_chrome"] = pbr("dark_chrome", (.20, .21, .225), .15, 1)
    M["chrome"] = pbr("chrome", (.88, .90, .93), .10, 1); M["badge"] = pbr("badge", (.88, .90, .93), .34, 1, emit=.035)
    M["grille"] = pbr("grille", (.10, .105, .112), .40, 1); M["silver"] = pbr("silver", (.60, .62, .65), .33, 1)
    M["dark_grey"] = pbr("dark_grey", (.030, .032, .037), .42, .5, coat=.2); M["red"] = pbr("red", (.55, .006, .008), .25)
    M["glass_far"] = thin_glass("glass_far", (.10, .11, .12), .05)          # windows on the passenger's side: only ever seen from inside, where they would mirror the studio lights
    M["glass"] = thin_glass("glass", (.10, .11, .12)); M["glass_ws"] = thin_glass("glass_ws", (.62, .66, .68))
    M["lens"] = thin_glass("lens", (.95, .97, 1.0), .9)
    M["lamp_dark"] = pbr("lamp_dark", (.012, .012, .014), .22); M["lamp_dim"] = pbr("lamp_dim", (.16, .17, .18), .30, .6)
    for nm, col, fn in (("drl", (.84, .92, 1.0), T.drl), ("lamp_eye", (.80, .90, 1.0), T.lamp_eye)):
        m = pbr(nm, (.02, .02, .02), .12, emit=1, ecol=col); M[nm] = m
        anim.socket(m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"], fn)
    # the tail lamp is a thin skin: it glows outward only, or its back would show through the cabin from the front
    m = pbr("tail", (.16, .002, .002), .12, emit=1, ecol=(1.0, .015, .008)); M["tail"] = m; nt = m.node_tree
    geo = N(nt, "ShaderNodeNewGeometry"); out = N(nt, "ShaderNodeVectorMath", operation="SUBTRACT"); out.inputs[1].default_value = (2.4, 0, .9)
    dot = N(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT"); nt.links.new(geo.outputs["Position"], out.inputs[0])
    nt.links.new(out.outputs["Vector"], dot.inputs[0]); nt.links.new(geo.outputs["Normal"], dot.inputs[1])
    lit = N(nt, "ShaderNodeValue"); anim.socket(lit.outputs[0], T.tail)
    nt.links.new(math_node(nt, "MULTIPLY", math_node(nt, "GREATER_THAN", dot.outputs["Value"], 0.0), lit.outputs[0]), nt.nodes["Principled BSDF"].inputs["Emission Strength"])
    M["tyre"] = pbr("tyre", (.010, .010, .011), .50)
    M["rim_bright"] = pbr("rim_bright", (.60, .62, .65), .36, .85, coat=.4); M["rim_dark"] = pbr("rim_dark", (.012, .013, .014), .22, coat=.6)
    M["disc"] = pbr("disc", (.13, .135, .145), .34, 1); M["caliper"] = pbr("caliper", (.045, .046, .05), .32, .7)
    M["void"] = pbr("void", (.0006, .0006, .0006), 1, spec=0)
    # platform
    M["cast"] = pbr("cast", (.33, .345, .365), .36, 1); M["alu"] = pbr("alu", (.56, .58, .61), .27, 1)
    M["module"] = pbr("module", (.010, .010, .012), .46)          # satin: a gloss coat makes the ceiling lights blink from slat to slat
    M["spine"] = pbr("spine", (.006, .006, .0075), .30, coat=.5)
    M["spring"] = pbr("spring", (.05, .05, .055), .3, .4); M["rubber"] = pbr("rubber", (.012, .012, .013), .45)
    M["orange"] = pbr("orange", (.95, .20, .012), .38)
    m = pbr("letter", (.86, .88, .92), .26, 1, emit=1, ecol=(.86, .92, 1)); M["letter"] = m
    anim.socket(m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"], T.letter)
    # cell cores: a charge front running rearward through the pack
    m, nt, b = new_mat("core"); b.inputs["Base Color"].default_value = (.05, .002, .002, 1)
    geo = N(nt, "ShaderNodeNewGeometry"); sep = N(nt, "ShaderNodeSeparateXYZ"); nt.links.new(geo.outputs["Position"], sep.inputs[0])
    fv = N(nt, "ShaderNodeValue"); anim.socket(fv.outputs[0], T.charge_front)
    dd = math_node(nt, "SUBTRACT", fv.outputs[0], sep.outputs["X"])
    on = math_node(nt, "MULTIPLY", dd, 6.0, clamp=True)
    edge = math_node(nt, "EXPONENT", math_node(nt, "MULTIPLY", math_node(nt, "ABSOLUTE", dd), -9.0))
    gain = N(nt, "ShaderNodeValue"); anim.socket(gain.outputs[0], T.core_gain)
    st = math_node(nt, "MULTIPLY", math_node(nt, "ADD", math_node(nt, "MULTIPLY", on, 1.05), math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", edge, on), 3.2)), gain.outputs[0])
    b.inputs["Emission Color"].default_value = (1, .012, .003, 1); nt.links.new(st, b.inputs["Emission Strength"])
    M["core"] = m
    # interior set
    M["dash"] = pbr("dash", (.016, .016, .0175), .52); M["leather"] = pbr("leather", (.013, .013, .0145), .40)
    for k in ("dash", "leather"):
        nt = M[k].node_tree; b = nt.nodes["Principled BSDF"]; tc = N(nt, "ShaderNodeTexCoord"); mp = N(nt, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (4.5,) * 3
        im = N(nt, "ShaderNodeTexImage"); im.image = bpy.data.images.load(f"{work}/asphalt.png", check_existing=True); im.image.colorspace_settings.name = "Non-Color"; im.projection = "BOX"; im.projection_blend = .2
        nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], im.inputs[0])
        bp = N(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .0016; nt.links.new(im.outputs[0], bp.inputs["Height"]); nt.links.new(bp.outputs[0], b.inputs["Normal"])
    M["piano"] = pbr("piano", (.003, .003, .004), .05); M["trim_alu"] = pbr("trim_alu", (.34, .36, .39), .26, 1); M["headliner"] = pbr("headliner", (.010, .010, .011), .9, spec=.1)
    M["decor"] = pbr("decor", (.022, .023, .025), .10, .3, coat=1); M["wedge"] = pbr("wedge", (.30, .31, .325), .42, .9); M["sw_silver"] = pbr("sw_silver", (.46, .47, .49), .36, .95)
    M["stitch"] = pbr("stitch", (.17, .175, .185), .7)
    m = pbr("ambient", (.45, .02, .01), .5, emit=1, ecol=(1, .014, .004)); M["ambient"] = m
    anim.socket(m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"], T.ambient)
    m = pbr("icon", (.5, .5, .5), .5, emit=1, ecol=(.86, .92, 1)); M["icon"] = m
    anim.socket(m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"], T.icons)
    m = pbr("icon_red", (.5, .02, .01), .5, emit=1, ecol=(1, .02, .006)); M["icon_red"] = m
    anim.socket(m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"], T.icons)
    return M


def screen_mat(name):
    """Dark glass panel. The live graphics are composited in post.py, tracked to this camera, so they stay sharp."""
    return pbr(name, (.0015, .0015, .002), .07)


# ---------------------------------------------------------------- mesh loading
def add_mesh(name, mesh, mat, coll, uv=None):
    v, f, n = mesh
    me = bpy.data.meshes.new(name)
    v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if n is not None:
        me.normals_split_custom_set_from_vertices(np.asarray(n, np.float32).tolist())
    if uv is not None:
        l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", np.asarray(uv, np.float32)[f.ravel()].ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me); coll.objects.link(o)
    return o


def plane(name, size, loc, rot, mat, coll):
    sx, sy = size[0] / 2, size[1] / 2
    v = np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], float)
    o = add_mesh(name, (v, np.array([[0, 1, 2], [0, 2, 3]]), None), mat, coll, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    o.location = loc; o.rotation_euler = rot
    return o


def text(name, body, font, size, extrude, bevel, mat, coll, spacing=1.0):
    cu = bpy.data.curves.new(name, "FONT"); cu.body = body; cu.font = bpy.data.fonts.load(font, check_existing=True)
    cu.size = size; cu.extrude = extrude; cu.bevel_depth = bevel; cu.bevel_resolution = 2; cu.align_x = "CENTER"; cu.align_y = "CENTER"; cu.space_character = spacing
    cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu); coll.objects.link(o)
    return o


# ---------------------------------------------------------------- environment
def hall(anim, M, coll, work, car):
    # wet floor: near-black asphalt, mirror-flat standing water
    m, nt, b = new_mat("floor")
    tc = N(nt, "ShaderNodeTexCoord")

    def img(file, scale, cs="Non-Color"):
        mp = N(nt, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale, scale, scale); nt.links.new(tc.outputs["Object"], mp.inputs[0])
        im = N(nt, "ShaderNodeTexImage"); im.image = bpy.data.images.load(f"{work}/{file}"); im.image.colorspace_settings.name = cs; im.interpolation = "Cubic"
        nt.links.new(mp.outputs[0], im.inputs[0]); return im.outputs[0]
    pud = img("puddle.png", 1 / 40.0); fine = img("asphalt.png", 1 / 4.0)

    def lerp(a, b_):
        return math_node(nt, "ADD", a, math_node(nt, "MULTIPLY", pud, b_ - a))
    # roughness falls first and reflectivity follows, so puddles have no bright shoreline
    dry = math_node(nt, "POWER", math_node(nt, "SUBTRACT", 1.0, pud), 2.0); wet = math_node(nt, "POWER", pud, 4.0)
    nt.links.new(math_node(nt, "ADD", .025, math_node(nt, "MULTIPLY", dry, .50)), b.inputs["Roughness"])
    nt.links.new(math_node(nt, "ADD", .09, math_node(nt, "MULTIPLY", wet, .46)), b.inputs["Specular IOR Level"])
    b.inputs["Base Color"].default_value = (.0022, .0026, .0032, 1)
    bp = N(nt, "ShaderNodeBump"); bp.inputs["Distance"].default_value = .010; nt.links.new(lerp(.42, .018), bp.inputs["Strength"])
    nt.links.new(fine, bp.inputs["Height"]); nt.links.new(bp.outputs[0], b.inputs["Normal"])
    plane("floor", (70, 70), (1.4, 0, 0), (0, 0, 0), m, coll)

    # walls with a cool wash around the light line
    m = bpy.data.materials.new("wall"); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    uv = N(nt, "ShaderNodeTexCoord"); im = N(nt, "ShaderNodeTexImage"); im.image = bpy.data.images.load(f"{work}/wall.png"); im.interpolation = "Cubic"; im.extension = "EXTEND"
    nt.links.new(uv.outputs["UV"], im.inputs[0])
    e = N(nt, "ShaderNodeEmission"); nt.links.new(im.outputs[0], e.inputs[0]); anim.socket(e.inputs[1], lambda t: .30 * T.room(t))
    nt.links.new(e.outputs[0], surface_socket(nt)); m.cycles.emission_sampling = "NONE"
    X0, X1, Y = -10.5, 13.0, 8.5
    def wall(name, p0, p1):                        # upright quad, u along the wall, v up
        v = np.array([(*p0, 0), (*p1, 0), (*p1, 9.0), (*p0, 9.0)], float)
        add_mesh(name, (v, np.array([[0, 1, 2], [0, 2, 3]]), None), m, coll, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    wall("wall_r", (X0, Y), (X1, Y)); wall("wall_l", (X1, -Y), (X0, -Y)); wall("wall_f", (X0, -Y), (X0, Y)); wall("wall_b", (X1, Y), (X1, -Y))

    def emitter(name, size, loc, rot, strength, col=(.80, .915, 1.0), cam=True, fn=T.studio, glossy=True, diffuse=True):
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        e = N(nt, "ShaderNodeEmission"); e.inputs[0].default_value = (*col, 1); nt.links.new(e.outputs[0], surface_socket(nt))
        anim.socket(e.inputs[1], lambda t, s=strength, f=fn: s * f(t))
        o = plane(name, size, loc, rot, m, coll); anim.prop(o, "hide_render", lambda t, f=fn: f(t) < 1e-3); o.visible_camera = cam; o.visible_glossy = glossy; o.visible_diffuse = diffuse
        return o
    z = T.STRIP_Z
    emitter("line_r", (X1 - X0, .085), ((X0 + X1) / 2, Y - .06, z), (math.pi / 2, 0, 0), 17, fn=T.room)
    emitter("line_l", (X1 - X0, .085), ((X0 + X1) / 2, -Y + .06, z), (-math.pi / 2, 0, 0), 17, fn=T.room)
    emitter("line_f", (.085, 2 * Y), (X0 + .06, 0, z), (0, math.pi / 2, 0), 17, fn=T.room); emitter("line_b", (.085, 2 * Y), (X1 - .06, 0, z), (0, -math.pi / 2, 0), 17, fn=T.room)
    # overhead tubes: the long curves over bonnet and screen
    for i, y in enumerate((-1.25, 0.0, 1.25, 3.5, -3.5)):
        emitter(f"tube{i}", (12.5, .085), (1.0, y, 3.75), (math.pi, 0, 0), 34, cam=False, fn={0.0: lambda t: T.ceiling(t) * T.ramp(t, 2.1, 2.9), 3.5: lambda t: T.room(t) * (1 - T.ramp(t, 5.8, 6.3))}.get(abs(y), T.ceiling))
    # the first glint: a light bar passes over the badge
    o = emitter("glint", (.16, 1.5), (0, 0, 2.3), (math.pi, 0, 0), 14, cam=False, fn=T.glint)
    anim.prop(o, "location", lambda t: Vector((T.glint_x(t), 0, 2.3)))
    # tall graded light walls beside the car: the broad soft sweep along the doors
    def graded(name, p0, p1, z0, z1, strength, fn=T.studio, power=2.2):
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        tc = N(nt, "ShaderNodeTexCoord"); sp = N(nt, "ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["UV"], sp.inputs[0])
        edge = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", sp.outputs["X"], math_node(nt, "SUBTRACT", 1.0, sp.outputs["X"])), 4.0)
        k = math_node(nt, "MULTIPLY", math_node(nt, "POWER", sp.outputs["Y"], power), math_node(nt, "POWER", edge, .6))
        g = N(nt, "ShaderNodeValue"); anim.socket(g.outputs[0], lambda t: strength * fn(t))
        e = N(nt, "ShaderNodeEmission"); e.inputs[0].default_value = (.80, .915, 1, 1); nt.links.new(math_node(nt, "MULTIPLY", k, g.outputs[0]), e.inputs[1])
        tr = N(nt, "ShaderNodeBsdfTransparent"); ad = N(nt, "ShaderNodeAddShader"); nt.links.new(tr.outputs[0], ad.inputs[0]); nt.links.new(e.outputs[0], ad.inputs[1]); nt.links.new(ad.outputs[0], surface_socket(nt))
        v = np.array([(*p0, z0), (*p1, z0), (*p1, z1), (*p0, z1)], float)
        o = add_mesh(name, (v, np.array([[0, 1, 2], [0, 2, 3]]), None), m, coll, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]])); o.visible_camera = False
        o.light_linking.receiver_collection = car; anim.prop(o, "hide_render", lambda t, f=fn: f(t) < 1e-3)
        return o
    graded("band1", (-4.5, 7.6), (7.5, 7.6), .25, 1.95, 3.0, T.outside); graded("band-1", (7.5, -7.6), (-4.5, -7.6), .25, 1.95, 2.6, T.outside)
    def lightfloor(name, quad, strength):
        o = graded(name, (0, 0), (0, 0), 0, 1, strength, T.outside, .75)
        co = np.array([(x, y, .015) for x, y in quad], np.float32)
        o.data.vertices.foreach_set("co", co.ravel()); o.data.update(); o.visible_shadow = False; o.visible_diffuse = False
    lightfloor("glow_r", ((-1.6, 1.0), (4.8, 1.0), (4.8, 5.4), (-1.6, 5.4)), 5.0)
    lightfloor("glow_f", ((-1.2, -2.4), (-1.2, 2.4), (-6.2, 2.8), (-6.2, -2.8)), 3.2)
    graded("nose", (-8.6, -3.4), (-8.6, 3.4), .4, 1.9, 3.6, T.outside)
    # soft key over the platform for the opening
    emitter("key", (1.6, 1.0), (.9, 0, 2.5), (math.pi, 0, 0), 2.6, cam=False, fn=T.key)

    # rain
    rng = np.random.default_rng(4)
    n = 2600; H = 5.0
    px, py, pz = rng.uniform(-7, 9.5, n), rng.uniform(-6.5, 6.5, n), rng.uniform(0, H, n)
    keep = ~((px > -1.0) & (px < 3.9) & (np.abs(py) < 1.12)); path = np.array([T.camera(t)[0][:2] for t in np.arange(2.2, 5.6, .05)])
    near = np.min(np.hypot(px[:, None] - path[None, :, 0], py[:, None] - path[None, :, 1]), 1)
    keep &= (near > 2.4)
    px, py, pz = px[keep], py[keep], pz[keep]; n = len(px)
    L = rng.uniform(.22, .42, n); r = .0008
    V, F = [], []
    for dup in (0, H):
        for k in range(n):
            o = len(V)
            for q in range(3):
                a = 2 * math.pi * q / 3
                V.append((px[k] + r * math.cos(a), py[k] + r * math.sin(a), pz[k] + dup)); V.append((px[k] + .012 * L[k] + r * math.cos(a), py[k] + r * math.sin(a), pz[k] + dup + L[k]))
            for q in range(3):
                w = (q + 1) % 3
                F += [(o + 2 * q, o + 2 * w, o + 2 * w + 1), (o + 2 * q, o + 2 * w + 1, o + 2 * q + 1)]
    m = bpy.data.materials.new("rain"); m.use_nodes = True; nt = m.node_tree
    for q in list(nt.nodes):
        if q.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(q)
    e = N(nt, "ShaderNodeEmission"); e.inputs[0].default_value = (.72, .86, 1, 1); tr = N(nt, "ShaderNodeBsdfTransparent"); mx = N(nt, "ShaderNodeMixShader"); mx.inputs[0].default_value = .17
    nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(e.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], surface_socket(nt)); anim.socket(e.inputs[1], T.rain)
    o = add_mesh("rain", (np.array(V), np.array(F), None), m, coll); o.visible_glossy = False; o.visible_diffuse = False; o.visible_shadow = False
    o.cycles.use_motion_blur = False; anim.prop(o, "hide_render", lambda t: T.rain(t) < 1e-3)
    anim.prop(o, "delta_location", lambda t: Vector((0, 0, -((t * 7.3) % H))))


# ---------------------------------------------------------------- scene
def build(work, fonts, frames, res=(1764, 824), pct=100, spp=48, parts=("ext", "chassis", "cabin")):
    bpy.ops.wm.read_factory_settings(use_empty=True); addon_utils.enable("cycles")
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; coll = sc.collection
    anim = Anim(); M = materials(anim, work)
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.0010, .0016, .0030, 1)
    car = bpy.data.collections.new("car")           # what the light walls are linked to
    hall(anim, M, coll, work, car)

    # exterior copies of shared materials get the "forming" mask
    ext = {}

    def ext_mat(k):
        if k not in ext:
            m = M[k].copy(); m.name = "ext_" + k
            # copied emission sockets need their own animation entry
            for owner, path, fn in list(anim.items):
                if getattr(owner, "node", None) is not None and owner.id_data == M[k].node_tree:
                    nd = m.node_tree.nodes[owner.node.name]
                    tgt = nd.outputs[0] if owner.is_output else nd.inputs[owner.identifier if owner.identifier in nd.inputs else owner.name]
                    anim.socket(tgt, fn)
            reveal(m, anim, T.form_plane)
            ext[k] = m
        return ext[k]
    door = bpy.data.objects.new("door_hinge", None); door.location = T.HINGE; coll.objects.link(door)
    if "ext" in parts:
        P = pickle.load(open(f"{work}/ext.pkl", "rb"))
        for k, (mesh, mk, g) in P.items():
            if g == "wheels":
                car.objects.link(add_mesh(k, mesh, M[mk], coll)); continue
            reach = float(np.max(mesh[0][:, 0] + SLOPE * mesh[0][:, 2]))      # when the forming plane first touches this part
            for solid in (False, True):                                       # masked copy while forming, plain copy afterwards
                mat = ext_mat(mk) if not solid else M["glass_far" if k in ("glass_fr_door_L", "glass_side_L") else mk]
                o = add_mesh(k + ("" if solid else "_f"), mesh, mat, coll); car.objects.link(o)
                if g == "door":
                    o.parent = door; o.matrix_parent_inverse = Matrix.Translation(-Vector(T.HINGE))
                anim.prop(o, "hide_render", (lambda t, u=k.startswith(("glass_side", "glass_rear", "glass_roof")): t < T.FORMED or (u and T.unseen(t))) if solid else (lambda t, r=reach: t >= T.FORMED or T.form_plane(t) >= r))
        anim.prop(door, "rotation_euler", lambda t: Vector((0, 0, T.door_angle(t))))
    if "chassis" in parts:
        P = pickle.load(open(f"{work}/chassis.pkl", "rb"))
        cg = []
        for k, (mesh, mk, g) in P.items():
            cg.append(add_mesh(k, mesh, M[mk], coll))
        # lettering on the spine, reading from the nose
        R = Matrix(((0, 1, 0), (-1, 0, 0), (0, 0, 1))).to_4x4()
        o = text("txt_model", "Q4 e-tron", f"{fonts}/ArchivoExp-SemiBold.ttf", .0615, .0022, .0009, M["letter"], coll, 1.02)
        o.matrix_world = Matrix.Translation((.688, 0, .3955)) @ R; cg.append(o)
        for o in cg:                                   # platform is hidden once the car is sealed
            anim.prop(o, "hide_render", lambda t: t > T.CHASSIS_OFF)
    if "cabin" in parts and os.path.exists(f"{work}/cabin.pkl"):
        import cabin_scene
        cabin_scene.add(work, fonts, anim, M, coll, door, add_mesh, screen_mat, text)

    # camera
    cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); coll.objects.link(co); sc.camera = co
    cam.sensor_width = 36; cam.clip_start = .01; cam.clip_end = 100
    prev = None
    for f in frames:
        t = T.t_of(f); loc, tgt, roll, lens = T.camera(t)
        q = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y") @ Matrix.Rotation(roll, 3, "Z").to_quaternion()
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        prev = q
        co.rotation_mode = "QUATERNION"; co.location = loc; co.rotation_quaternion = q; cam.lens = lens
        co.keyframe_insert("location", frame=f); co.keyframe_insert("rotation_quaternion", frame=f); cam.keyframe_insert("lens", frame=f)
    anim.bake(frames)

    r = sc.render; r.resolution_x, r.resolution_y = res; r.resolution_percentage = pct; r.fps = T.FPS
    r.use_persistent_data = True; r.image_settings.file_format = "PNG"; r.image_settings.color_depth = "8"; r.film_transparent = False
    c = sc.cycles; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True
    c.use_light_tree = False
    for m in bpy.data.materials:                 # small glowing details are seen, not sampled as lamps
        if any(k in m.name for k in ("drl", "lamp_eye", "tail", "icon", "ambient", "rain", "scr_")):
            m.cycles.emission_sampling = "NONE"
    c.max_bounces = 4; c.diffuse_bounces = 1; c.glossy_bounces = 3; c.transparent_max_bounces = 14; c.transmission_bounces = 2; c.sample_clamp_indirect = 4.0; c.caustics_reflective = False; c.caustics_refractive = False
    r.use_motion_blur = True; r.motion_blur_shutter = .42
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = 0.0
    return sc
