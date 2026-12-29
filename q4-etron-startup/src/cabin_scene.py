"""Adds the cabin meshes, live screens and cabin lighting to the scene."""
import pickle
import bpy
from mathutils import Matrix, Vector
import timeline as T


def add(work, fonts, anim, M, coll, door, add_mesh, screen_mat, text):
    cab, scr = pickle.load(open(f"{work}/cabin.pkl", "rb"))
    objs = []
    for k, (mesh, mk, g) in cab.items():
        o = add_mesh("cab_" + k, mesh, M[mk], coll)
        if g == "door":
            o.parent = door; o.matrix_parent_inverse = Matrix.Translation(-Vector(T.HINGE))
        objs.append(o)
    for k in ("mmi", "cluster"):
        mesh, uv = scr[k]
        o = add_mesh("screen_" + k, mesh, screen_mat("scr_" + k), coll, uv=uv); objs.append(o)
    # temperature read-outs on the climate bar (reads from the seats: right = +y)
    R = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_4x4()
    for y in (T.HV_Y - .072, T.HV_Y + .072):
        o = text(f"temp{y}", "21.0", f"{fonts}/ArchivoSemiExp-Medium.ttf", .0100, .0001, 0, M["icon"], coll)
        o.matrix_world = Matrix.Translation((.9402, y, T.HV_Z + .0065)) @ R; objs.append(o)
    o = text("etron_dash", "e-tron", f"{fonts}/ArchivoExp-Medium.ttf", .0110, .0002, 0, M["badge"], coll)
    o.matrix_world = Matrix.Translation(T.ETRON) @ Matrix.Rotation(T.ETRON_YAW, 4, "Z") @ R; objs.append(o)
    for o in objs:                       # nothing inside is needed before the body forms
        anim.prop(o, "hide_render", lambda t, b=o.name.startswith("cab_bench"): t < T.CABIN_ON or (b and T.unseen(t)))

    def area(name, loc, look, size, power, col, fn, glossy=False):
        l = bpy.data.lights.new(name, "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = size; l.color = col
        o = bpy.data.objects.new(name, l); o.location = loc; o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y"); coll.objects.link(o); o.visible_camera = False; o.visible_glossy = glossy
        anim.prop(l, "energy", lambda t, p=power, f=fn: p * f(t))
    # cool spill through screen, roof and open door, warm-red lift from the contour lighting
    cool = (.72, .85, 1.0)
    area("cab_top", (1.45, 0, 1.46), (1.10, 0, .8), (.9, .55), 13, cool, T.cabin_fill)
    area("cab_line", (1.72, 0, 1.44), (1.00, 0, .98), (1.15, .035), 4.0, cool, T.cabin_fill, True)
    area("cab_side", (1.55, .98, 1.38), (1.05, .1, .85), (.7, .5), 9, cool, T.cabin_fill)
    area("cab_ws", (.72, 0, 1.24), (1.0, 0, .95), (1.1, .25), 3.0, cool, T.cabin_fill)
    area("cab_red", (1.03, 0, .955), (1.6, 0, .75), (1.3, .02), .55, (1.0, .03, .01), lambda t: T.ambient(t) / 1.7)
