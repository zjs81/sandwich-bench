"""SO-ARM101 photoreal simulator for Blender (Cycles + OptiX on RTX) with MuJoCo physics.

Run:  blender --python blender/so101_sim.py      (or ./run_blender.sh)
"""
import math
import os
import sys
import time

import bpy
import bmesh
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(HERE, "pylibs"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
from sim_core import Sim, JOINTS, CUBE_COLORS  # noqa: E402

TEX = os.path.join(ROOT, "public", "textures")
HDRI = {"Loft studio": os.path.join(ROOT, "public", "hdri", "studio.hdr"), "Small room": os.path.join(ROOT, "public", "hdri", "room.hdr")}
FILAMENTS = {
    "HF Yellow": (0.95, 0.56, 0.012),
    "Matte White": (0.80, 0.78, 0.74),
    "Galaxy Black": (0.012, 0.012, 0.014),
    "Orange": (0.95, 0.16, 0.012),
    "Sky Blue": (0.04, 0.28, 0.68),
    "Red": (0.55, 0.018, 0.015),
}

STATE = {"sim": None, "bodies": {}, "last": None, "syncing": False, "fps": 0.0, "ratio": 1.0}


# =========================================================== materials
def _nodes(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return nt, bsdf


def layer_lines(nt, bsdf, axis, layer_h=0.0002, strength=0.35):
    """FDM layer lines: a rounded bead profile repeated every layer_h along the print axis."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, -300)
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = axis
    dot.location = (-700, -300)
    nt.links.new(tc.outputs["Object"], dot.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 1.0 / layer_h
    mul.location = (-520, -300)
    nt.links.new(dot.outputs["Value"], mul.inputs[0])
    frac = nt.nodes.new("ShaderNodeMath")
    frac.operation = "FRACT"
    frac.location = (-360, -300)
    nt.links.new(mul.outputs[0], frac.inputs[0])
    # bead: sqrt(1 - (2t-1)^2)
    a = nt.nodes.new("ShaderNodeMath")
    a.operation = "MULTIPLY_ADD"
    a.inputs[1].default_value = 2.0
    a.inputs[2].default_value = -1.0
    a.location = (-200, -300)
    nt.links.new(frac.outputs[0], a.inputs[0])
    sq = nt.nodes.new("ShaderNodeMath")
    sq.operation = "POWER"
    sq.inputs[1].default_value = 2.0
    sq.location = (-50, -300)
    nt.links.new(a.outputs[0], sq.inputs[0])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    inv.location = (100, -300)
    nt.links.new(sq.outputs[0], inv.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.00004
    bump.location = (250, -300)
    bump.name = "LayerBump"
    nt.links.new(inv.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])


def make_pla(name, color, axis):
    mat = bpy.data.materials.new(name)
    nt, bsdf = _nodes(mat)
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["IOR"].default_value = 1.46
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    bsdf.inputs["Subsurface Weight"].default_value = 0.08
    bsdf.inputs["Subsurface Radius"].default_value = (0.002, 0.0015, 0.001)
    bsdf.inputs["Subsurface Scale"].default_value = 1.0
    layer_lines(nt, bsdf, axis)
    return mat


def make_servo():
    mat = bpy.data.materials.new("STS3215")
    nt, bsdf = _nodes(mat)
    bsdf.inputs["Base Color"].default_value = (0.012, 0.012, 0.013, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Specular IOR Level"].default_value = 0.4
    # faint moulding texture
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4000.0
    noise.location = (-300, -250)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.location = (0, -250)
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return mat


def load_img(name, srgb=True):
    img = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    return img


def make_wood():
    mat = bpy.data.materials.new("Wood")
    nt, bsdf = _nodes(mat)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.4, 1.4, 1.4)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    imgs = {}
    for k, srgb in (("diff", True), ("rough", False), ("nor_gl", False)):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = load_img(f"wood_{k}.jpg", srgb)
        n.projection = "BOX"
        n.projection_blend = 0.2
        nt.links.new(mp.outputs[0], n.inputs[0])
        imgs[k] = n
    nt.links.new(imgs["diff"].outputs[0], bsdf.inputs["Base Color"])
    nt.links.new(imgs["rough"].outputs[0], bsdf.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(imgs["nor_gl"].outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
    bsdf.inputs["Coat Weight"].default_value = 0.15
    bsdf.inputs["Coat Roughness"].default_value = 0.35
    return mat


def cutting_mat_image():
    W, H = 2048, 1366
    px_per_mm = W / 450.0
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    xmm, ymm = x / px_per_mm, y / px_per_mm
    rng = np.random.default_rng(3)
    small = rng.random((48, 72)).astype(np.float32)
    # bilinear upsample for mottling
    gy, gx = np.linspace(0, 47, H), np.linspace(0, 71, W)
    y0, x0 = np.floor(gy).astype(int), np.floor(gx).astype(int)
    y1, x1 = np.minimum(y0 + 1, 47), np.minimum(x0 + 1, 71)
    fy, fx = (gy - y0)[:, None], (gx - x0)[None, :]
    noise = (small[y0][:, x0] * (1 - fx) + small[y0][:, x1] * fx) * (1 - fy) + (small[y1][:, x0] * (1 - fx) + small[y1][:, x1] * fx) * fy
    base = np.array([0x1D, 0x4A, 0x3C], np.float32) / 255.0
    col = base[None, None, :] * (0.88 + 0.24 * noise[..., None])

    def line(mm):
        cm = mm / 10.0
        d = np.abs(cm - np.round(cm)) * px_per_mm * 10
        major = (np.round(cm) % 5) == 0
        w = np.where(major, 1.6, 0.7)
        return np.clip(w + 0.5 - d, 0, 1)

    a = np.maximum(line(xmm), line(ymm))[..., None] * 0.55
    col = col * (1 - a) + np.array([0.84, 0.9, 0.8], np.float32) * a
    t1 = np.abs(ymm - xmm * 300 / 450)
    t2 = np.abs(ymm - (300 - xmm * 300 / 450))
    dash = (xmm % 6) < 3.5
    da = (np.clip(1 - np.minimum(t1, t2) * px_per_mm * 0.6, 0, 1) * dash * 0.5)[..., None]
    col = col * (1 - da) + np.array([0.94, 0.78, 0.31], np.float32) * da
    rgba = np.concatenate([col, np.ones((H, W, 1), np.float32)], -1)
    img = bpy.data.images.new("CuttingMat", W, H, alpha=False)
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], dtype=np.float32).ravel())  # Blender images start bottom-left
    img.pack()
    return img


def make_cutting_mat():
    mat = bpy.data.materials.new("CuttingMat")
    nt, bsdf = _nodes(mat)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = cutting_mat_image()
    tex.interpolation = "Cubic"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # map object XY (mat spans 0.3 x 0.45 m, long side along Y) to 0..1
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.vector_type = "POINT"
    # object coords in metres (scale applied): x in +-0.15, y in +-0.225; image width runs along y
    mp.inputs["Scale"].default_value = (1 / 0.3, 1 / 0.45, 1)
    mp.inputs["Rotation"].default_value = (0, 0, math.pi / 2)
    mp.inputs["Location"].default_value = (0.5, 0.5, 0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], tex.inputs[0])
    nt.links.new(tex.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    return mat


# =========================================================== sandwich look
def make_bread():
    mat = bpy.data.materials.new("Bread")
    nt, bsdf = _nodes(mat)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    # crust on the sides and a rim on the faces; crumb inside
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep.inputs[0])
    absz = nt.nodes.new("ShaderNodeMath")
    absz.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["Z"], absz.inputs[0])
    side = nt.nodes.new("ShaderNodeMath")
    side.operation = "LESS_THAN"
    side.inputs[1].default_value = 0.7
    nt.links.new(absz.outputs[0], side.inputs[0])
    sepo = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sepo.inputs[0])
    ax = nt.nodes.new("ShaderNodeMath")
    ax.operation = "ABSOLUTE"
    nt.links.new(sepo.outputs["X"], ax.inputs[0])
    ay = nt.nodes.new("ShaderNodeMath")
    ay.operation = "ABSOLUTE"
    nt.links.new(sepo.outputs["Y"], ay.inputs[0])
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    nt.links.new(ax.outputs[0], mx.inputs[0])
    nt.links.new(ay.outputs[0], mx.inputs[1])
    rim = nt.nodes.new("ShaderNodeMath")
    rim.operation = "GREATER_THAN"
    rim.inputs[1].default_value = 0.0215
    nt.links.new(mx.outputs[0], rim.inputs[0])
    crust = nt.nodes.new("ShaderNodeMath")
    crust.operation = "MAXIMUM"
    nt.links.new(side.outputs[0], crust.inputs[0])
    nt.links.new(rim.outputs[0], crust.inputs[1])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 300
    crumb = nt.nodes.new("ShaderNodeValToRGB")
    crumb.color_ramp.elements[0].color = (0.72, 0.55, 0.32, 1)
    crumb.color_ramp.elements[1].color = (0.88, 0.76, 0.52, 1)
    nt.links.new(noise.outputs["Fac"], crumb.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(crust.outputs[0], mix.inputs["Factor"])
    nt.links.new(crumb.outputs[0], mix.inputs["A"])
    mix.inputs["B"].default_value = (0.42, 0.2, 0.06, 1)
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 900
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    bump.inputs["Distance"].default_value = 0.0004
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Subsurface Weight"].default_value = 0.15
    bsdf.inputs["Subsurface Radius"].default_value = (0.002, 0.0015, 0.001)
    return mat


def make_food(name, c1, c2, scale, rough=0.45, sss=0.3, coat=0.15, wave=False):
    mat = bpy.data.materials.new(name)
    nt, bsdf = _nodes(mat)
    tex = nt.nodes.new("ShaderNodeTexWave" if wave else "ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    if wave:
        tex.wave_type = "RINGS"
        tex.inputs["Distortion"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Subsurface Weight"].default_value = sss
    bsdf.inputs["Subsurface Radius"].default_value = (0.003, 0.0015, 0.001)
    bsdf.inputs["Coat Weight"].default_value = coat
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return mat


def make_plate():
    mat = bpy.data.materials.new("Ceramic")
    nt, bsdf = _nodes(mat)
    bsdf.inputs["Base Color"].default_value = (0.86, 0.86, 0.84, 1)
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Coat Weight"].default_value = 0.8
    bsdf.inputs["Coat Roughness"].default_value = 0.03
    return mat


FOOD_LOOK = {
    "ham": dict(c1=(0.55, 0.08, 0.1), c2=(0.8, 0.3, 0.32), scale=140, rough=0.4, sss=0.35, coat=0.3),
    "cheese": dict(c1=(0.95, 0.42, 0.0), c2=(1.0, 0.58, 0.02), scale=60, rough=0.5, sss=0.45, coat=0.1),
    "lettuce": dict(c1=(0.04, 0.25, 0.01), c2=(0.22, 0.55, 0.04), scale=40, rough=0.35, sss=0.3, coat=0.35, wave=True),
}


def build_sandwich(sim, coll, body_empty):
    from sim_core import SANDWICH, BREAD, PLATE

    m = sim.model
    px, py = SANDWICH["plate"]
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=PLATE[0], depth=2 * PLATE[1], location=(px, py, 0.0015 + PLATE[1]))
    plate = bpy.context.active_object
    plate.name = "Plate"
    bev = plate.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0025
    bev.segments = 4
    plate.data.shade_smooth()
    plate.data.materials.append(make_plate())
    bread = make_bread()
    for b in ("bread_bottom", "bread_top"):
        bpy.ops.mesh.primitive_cube_add(size=1)
        ob = bpy.context.active_object
        ob.name = b
        ob.scale = (2 * BREAD[0], 2 * BREAD[1], 2 * BREAD[2])
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bev = ob.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.003
        bev.segments = 4
        ob.data.shade_smooth()
        ob.data.materials.append(bread)
        ob.parent = body_empty(m.body(b).id)
        ob.location = (0, 0, 0)
    cloth = {}
    for c, info in sim.cloth.items():
        f = info["fid"]
        n = info["n"]
        ea, en = m.flex_elemdataadr[f], m.flex_elemnum[f]
        faces = m.flex_elem[ea : ea + 3 * en].reshape(-1, 3).tolist()
        verts = sim.cloth_verts(c)
        me = bpy.data.meshes.new(c)
        me.from_pydata(verts.tolist(), [], faces)
        uv = me.uv_layers.new(name="UV")
        lo, hi = verts[:, :2].min(0), verts[:, :2].max(0)
        for poly in me.polygons:
            for li in poly.loop_indices:
                v = verts[me.loops[li].vertex_index, :2]
                uv.data[li].uv = (v - lo) / (hi - lo)
        me.shade_smooth()
        ob = bpy.data.objects.new(c.title(), me)
        coll.objects.link(ob)
        sol = ob.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = 0.0013
        sol.offset = 0
        sub = ob.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 2
        sub.render_levels = 2
        ob.data.materials.append(make_food(c.title(), **FOOD_LOOK[c]))
        cloth[c] = ob
    STATE["cloth"] = cloth


def build_suction_cup(sim, body_empty):
    """Retractable suction tool: Actuonix L12-style linear actuator on a bracket outside the fixed finger,
    with a brass rod carrying a black silicone bellows cup (the cup parts ride on the 'suction' slide body)."""
    from sim_core import CUP_R, SLIDE_X

    gb = body_empty(sim.gripper_body)
    sb = body_empty(sim.model.body("suction").id)

    def mat(name, color, metal=0.0, rough=0.5):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        nt, bsdf = _nodes(m)
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Roughness"].default_value = rough
        return m

    sil = mat("Silicone", (0.03, 0.03, 0.035), 0.0, 0.55)
    brass = mat("Brass", (0.75, 0.55, 0.25), 1.0, 0.3)
    alu = mat("AnodizedAlu", (0.05, 0.05, 0.06), 1.0, 0.35)
    plastic = mat("ActuatorPlastic", (0.08, 0.08, 0.09), 0.0, 0.45)

    parts = []  # (object, material, parent)
    # sliding parts, in the suction body frame (origin = cup lip)
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=CUP_R, radius2=CUP_R * 0.7, depth=0.003, location=(0, 0, 0.0015))
    parts.append((bpy.context.active_object, sil, sb))
    for k in range(3):
        bpy.ops.mesh.primitive_torus_add(major_radius=CUP_R * 0.62, minor_radius=0.0016, location=(0, 0, 0.0045 + k * 0.0028), major_segments=48, minor_segments=12)
        parts.append((bpy.context.active_object, sil, sb))
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.002, depth=0.04, location=(0, 0, 0.012 + 0.02))
    parts.append((bpy.context.active_object, brass, sb))
    # static actuator housing + mounting bracket, in the gripper frame
    bpy.ops.mesh.primitive_cube_add(size=1, location=(SLIDE_X, 0, -0.045))
    housing = bpy.context.active_object
    housing.scale = (0.015, 0.018, 0.05)
    bev = housing.modifiers.new("Bevel", "BEVEL")
    bev.width, bev.segments = 0.0012, 3
    parts.append((housing, plastic, gb))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(SLIDE_X + 0.009, 0, -0.058))
    br = bpy.context.active_object
    br.scale = (0.016, 0.016, 0.003)
    parts.append((br, alu, gb))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(SLIDE_X + 0.009, 0, -0.034))
    br2 = bpy.context.active_object
    br2.scale = (0.016, 0.016, 0.003)
    parts.append((br2, alu, gb))
    for ob, m, parent in parts:
        ob.name = "SuctionTool"
        ob.data.materials.append(m)
        ob.data.shade_smooth()
        ob.parent = parent  # created at parent-local coordinates
        ob.matrix_parent_inverse.identity()


def add_agent_cameras(coll):
    """Two calibrated exterior cameras for the agent (stereo pair, no depth of field)."""
    from mathutils import Vector

    look_at = Vector((0.2, 0.0, 0.0))
    cams = {}
    for name, loc in (("left", (0.52, 0.30, 0.36)), ("right", (0.52, -0.30, 0.36))):
        cd = bpy.data.cameras.new(f"AgentCam_{name}")
        cd.lens = 26
        cd.sensor_fit = "HORIZONTAL"
        cd.sensor_width = 36
        cd.clip_start = 0.01
        co = bpy.data.objects.new(f"AgentCam_{name}", cd)
        co.location = loc
        co.rotation_mode = "QUATERNION"
        co.rotation_quaternion = (look_at - Vector(loc)).to_track_quat("-Z", "Y")
        coll.objects.link(co)
        cams[name] = co
    STATE["agent_cams"] = cams


# =========================================================== scene
def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for b in list(coll):
            coll.remove(b)


def mujoco_mesh(m, mid, name):
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    verts = m.mesh_vert[va : va + vn].astype(float)
    faces = m.mesh_face[fa : fa + fn]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(None)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(32))
    ext = verts.max(0) - verts.min(0)
    axis = [0.0, 0.0, 0.0]
    axis[int(np.argmin(ext))] = 1.0  # print (layer) axis: thinnest dimension, as printed flat
    return me, tuple(axis)


def build_scene(sim):
    clear_scene()
    scene = bpy.context.scene
    m = sim.model
    coll = scene.collection

    servo = make_servo()
    pla_mats = {}
    color = FILAMENTS[scene.so101.filament] if hasattr(scene, "so101") else FILAMENTS["HF Yellow"]

    def pla(axis):
        if axis not in pla_mats:
            pla_mats[axis] = make_pla(f"PLA_{'XYZ'[axis.index(1.0)]}", color, axis)
        return pla_mats[axis]

    bodies = {}

    def body_empty(bid):
        if bid not in bodies:
            e = bpy.data.objects.new("body_" + mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid), None)
            e.empty_display_size = 0.01
            e.hide_viewport = False
            e.rotation_mode = "QUATERNION"
            coll.objects.link(e)
            bodies[bid] = e
        return bodies[bid]

    meshes = {}
    for g in range(m.ngeom):
        if m.geom_group[g] != 2 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        mname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        if mid not in meshes:
            meshes[mid] = mujoco_mesh(m, mid, mname)
        me, axis = meshes[mid]
        ob = bpy.data.objects.new(mname, me)
        matname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, m.geom_matid[g]) or ""
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = servo if "sts3215" in matname else pla(axis)
        ob.parent = body_empty(m.geom_bodyid[g])
        ob.rotation_mode = "QUATERNION"
        ob.location = m.geom_pos[g]
        ob.rotation_quaternion = m.geom_quat[g]
        coll.objects.link(ob)

    # cubes (rounded, printed)
    s = sim.cube_size
    for i, bid in enumerate(sim.cube_ids):
        bpy.ops.mesh.primitive_cube_add(size=s)
        cube = bpy.context.active_object
        cube.name = f"Cube_{i}"
        bev = cube.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.0018
        bev.segments = 4
        cube.data.shade_smooth()
        cube.data.materials.append(make_pla(f"CubePLA_{i}", CUBE_COLORS[i], (0.0, 0.0, 1.0)))
        cube.parent = body_empty(bid)
        cube.location = (0, 0, 0)

    if sim.task_name == "sandwich":
        build_sandwich(sim, coll, body_empty)
    if sim.has_suction:
        build_suction_cup(sim, body_empty)
    add_agent_cameras(coll)

    # desk & mat
    bpy.ops.mesh.primitive_cube_add(size=1)
    desk = bpy.context.active_object
    desk.name = "Desk"
    desk.scale = (1.6, 0.9, 0.04)
    desk.location = (0.1, 0, -0.02)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = desk.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.004
    bev.segments = 3
    desk.data.materials.append(make_wood())
    bpy.ops.mesh.primitive_cube_add(size=1)
    mat = bpy.context.active_object
    mat.name = "CuttingMat"
    mat.scale = (0.3, 0.45, 0.0015)
    mat.location = (0.14, 0, 0.00075)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat.data.materials.append(make_cutting_mat())

    # IK target handle
    tgt = bpy.data.objects.new("IK_Target", None)
    tgt.empty_display_type = "SPHERE"
    tgt.empty_display_size = 0.008
    tgt.location = sim.grasp_pos()
    tgt.hide_render = True
    coll.objects.link(tgt)

    # key light: large soft box up and to the side
    ld = bpy.data.lights.new("KeyLight", "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = 0.7, 0.45
    ld.energy = 35
    ld.color = (1.0, 0.95, 0.9)
    lo = bpy.data.objects.new("KeyLight", ld)
    lo.location = (-0.35, 0.55, 0.9)
    coll.objects.link(lo)
    track = lo.constraints.new("TRACK_TO")
    track.target = body_empty(sim.model.body("base").id)

    # camera for final (F12) renders
    cd = bpy.data.cameras.new("Camera")
    cd.lens = 40
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 5.6
    co = bpy.data.objects.new("Camera", cd)
    co.location = (0.66, -0.52, 0.42)
    coll.objects.link(co)
    focus = bpy.data.objects.new("Focus", None)
    focus.location = (0.12, 0.0, 0.1)
    coll.objects.link(focus)
    cd.dof.focus_object = focus
    t = co.constraints.new("TRACK_TO")
    t.target = focus
    scene.camera = co

    STATE["bodies"] = bodies
    setup_world(scene)
    setup_cycles(scene)
    sync_transforms(sim)


def setup_world(scene):
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.name = "HDRI"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.name = "HDRIMapping"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], env.inputs["Vector"])
    nt.links.new(env.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    bg.name = "Background"
    set_hdri(scene)


def set_hdri(scene):
    nt = scene.world.node_tree
    p = scene.so101
    nt.nodes["HDRI"].image = bpy.data.images.load(HDRI[p.hdri], check_existing=True)
    nt.nodes["HDRIMapping"].inputs["Rotation"].default_value = (0, 0, math.radians(p.hdri_rotation))
    nt.nodes["Background"].inputs["Strength"].default_value = p.hdri_strength


def setup_cycles(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                print(f"[SO-101] Cycles on {backend}: {[d.name for d in gpus]}")
                break
        except TypeError:
            continue
    c = scene.cycles
    c.preview_samples = 48
    c.samples = 512
    c.use_preview_adaptive_sampling = True
    c.use_adaptive_sampling = True
    c.use_preview_denoising = True
    c.preview_denoiser = "OPTIX" if prefs.compute_device_type == "OPTIX" else "OPENIMAGEDENOISE"
    c.preview_denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.preview_denoising_start_sample = 1
    c.use_denoising = True
    c.denoiser = c.preview_denoiser
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.blur_glossy = 1.0
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080


def sync_transforms(sim):
    d = sim.data
    for bid, e in STATE["bodies"].items():
        e.location = d.xpos[bid]
        e.rotation_quaternion = d.xquat[bid]
    for c, ob in STATE.get("cloth", {}).items():
        ob.data.vertices.foreach_set("co", sim.cloth_verts(c).astype(np.float32).ravel())
        ob.data.update()
    plate = bpy.data.objects.get("Plate")
    if plate is not None:
        pid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        plate.location = sim.model.geom_pos[pid]


def setup_view():
    """Rendered (Cycles/OptiX) viewport framed on the arm, overlays trimmed."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.type = "RENDERED"
            space.lens = 50
            space.clip_start = 0.005
            space.overlay.show_floor = False
            space.overlay.show_axis_x = space.overlay.show_axis_y = False
            space.overlay.show_relationship_lines = False
            space.overlay.show_object_origins = False
            space.overlay.show_outline_selected = False
            space.overlay.show_extras = False  # hide camera/light outlines (re-enabled in IK mode)
            space.show_region_ui = True
            space.show_region_toolbar = False
            r3d = space.region_3d
            r3d.view_perspective = "PERSP"
            r3d.view_location = (0.13, 0.0, 0.11)
            r3d.view_distance = 0.95
            from mathutils import Euler

            r3d.view_rotation = Euler((math.radians(66), 0, math.radians(48)), "XYZ").to_quaternion()
            for region in area.regions:
                if region.type == "UI":
                    try:
                        region.active_panel_category = "SO-101"
                    except Exception:
                        pass
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = None
    return None


# =========================================================== simulation loop
def tick():
    sim = STATE["sim"]
    scene = bpy.context.scene
    if sim is None or not scene.so101.running or STATE.get("agent_control"):
        STATE["last"] = None
        return 0.1
    now = time.perf_counter()
    dt = 1 / 60 if STATE["last"] is None else now - STATE["last"]
    STATE["last"] = now
    p = scene.so101
    if p.mode == "IK":
        sim.ik_target = np.array(bpy.data.objects["IK_Target"].location)
    t0 = time.perf_counter()
    sim.step(min(dt, 1 / 20) * p.time_scale)
    STATE["ratio"] = 0.9 * STATE["ratio"] + 0.1 * (dt / max(time.perf_counter() - t0, 1e-6))
    STATE["fps"] = 0.9 * STATE["fps"] + 0.1 * (1 / max(dt, 1e-3))
    sync_transforms(sim)
    # mirror commanded targets into the UI sliders (without feeding back)
    STATE["syncing"] = True
    for i, n in enumerate(JOINTS):
        setattr(p, n, float(sim.target[i]))
    STATE["syncing"] = False
    for a in bpy.context.window_manager.windows[0].screen.areas if bpy.context.window_manager.windows else []:
        if a.type == "VIEW_3D":
            for r in a.regions:
                if r.type == "UI":
                    r.tag_redraw()
    return 1 / 60


# =========================================================== UI
def _joint_update(name):
    def upd(self, context):
        sim = STATE["sim"]
        if STATE["syncing"] or sim is None:
            return
        if name != "gripper" and self.mode != "JOINTS":
            self.mode = "JOINTS"
        sim.set_target(JOINTS.index(name), getattr(self, name))

    return upd


def _mode_update(self, context):
    sim = STATE["sim"]
    if sim is None:
        return
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.spaces.active.overlay.show_extras = self.mode == "IK"
    if self.mode == "DEMO":
        sim.start_demo()
    elif self.mode == "IK":
        sim.stop_demo()
        sim.mode = "ik"
        tgt = bpy.data.objects["IK_Target"]
        tgt.location = sim.grasp_pos()
        for o in context.view_layer.objects:
            o.select_set(False)
        tgt.select_set(True)
        context.view_layer.objects.active = tgt
    else:
        sim.stop_demo()
        sim.mode = "joints"


def _mass_update(self, context):
    sim = STATE["sim"]
    if sim is None:
        return
    m = sim.model
    for bid in sim.cube_ids:
        ratio = self.cube_mass / 1000.0 / m.body_mass[bid]
        m.body_mass[bid] *= ratio
        m.body_inertia[bid] *= ratio


def _filament_update(self, context):
    c = FILAMENTS[self.filament]
    for mat in bpy.data.materials:
        if mat.name.startswith("PLA_"):
            mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*c, 1)


def _layer_update(self, context):
    for mat in bpy.data.materials:
        if mat.name.startswith(("PLA_", "CubePLA_")):
            mat.node_tree.nodes["LayerBump"].inputs["Strength"].default_value = self.layer_lines


def _hdri_update(self, context):
    set_hdri(context.scene)


def _speed_update(self, context):
    if STATE["sim"]:
        STATE["sim"].speed = self.servo_speed


def _lim(i):
    return dict(min=-3.2, max=3.2)


class SO101Props(bpy.types.PropertyGroup):
    running: bpy.props.BoolProperty(name="Run physics", default=True)
    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[("JOINTS", "Joints", "Command each servo"), ("IK", "IK target", "Arm follows the IK_Target empty (press G to move it)"), ("DEMO", "Pick & place demo", "Scripted stacking task")],
        update=_mode_update,
    )
    servo_speed: bpy.props.FloatProperty(name="Servo speed", default=1.0, min=0.1, max=2.0, update=_speed_update)
    time_scale: bpy.props.FloatProperty(name="Time scale", default=1.0, min=0.1, max=2.0, description="Simulation speed relative to real time")
    cube_mass: bpy.props.FloatProperty(name="Cube mass (g)", default=25.0, min=1.0, max=500.0, update=_mass_update)
    filament: bpy.props.EnumProperty(name="Filament", items=[(k, k, "") for k in FILAMENTS], update=_filament_update)
    layer_lines: bpy.props.FloatProperty(name="Layer lines", default=0.35, min=0, max=1.5, update=_layer_update)
    hdri: bpy.props.EnumProperty(name="HDRI", items=[(k, k, "") for k in HDRI], update=_hdri_update)
    hdri_rotation: bpy.props.FloatProperty(name="HDRI rotation", default=110, min=0, max=360, update=_hdri_update)
    hdri_strength: bpy.props.FloatProperty(name="HDRI strength", default=1.0, min=0, max=4, update=_hdri_update)


for _i, _n in enumerate(JOINTS):
    SO101Props.__annotations__[_n] = bpy.props.FloatProperty(name=_n.replace("_", " ").title(), default=0.0, update=_joint_update(_n), **_lim(_i))


class SO101_OT_home(bpy.types.Operator):
    bl_idname = "so101.home"
    bl_label = "Home pose"

    def execute(self, context):
        sim = STATE["sim"]
        context.scene.so101.mode = "JOINTS"
        sim.target[:] = sim.home
        return {"FINISHED"}


class SO101_OT_reset(bpy.types.Operator):
    bl_idname = "so101.reset"
    bl_label = "Reset cubes"

    def execute(self, context):
        STATE["sim"].reset_cubes()
        sync_transforms(STATE["sim"])
        return {"FINISHED"}


class SO101_OT_reset_all(bpy.types.Operator):
    bl_idname = "so101.reset_all"
    bl_label = "Reset everything"

    def execute(self, context):
        context.scene.so101.mode = "JOINTS"
        STATE["sim"].reset()
        sync_transforms(STATE["sim"])
        return {"FINISHED"}


TELEOP_KEYS = {
    "Q": (0, +1), "A": (0, -1),
    "W": (1, +1), "S": (1, -1),
    "E": (2, +1), "D": (2, -1),
    "R": (3, +1), "F": (3, -1),
    "T": (4, +1), "G": (4, -1),
    "Y": (5, +1), "H": (5, -1),
}


class SO101_OT_teleop(bpy.types.Operator):
    """Keyboard teleop: Q/A pan, W/S lift, E/D elbow, R/F wrist flex, T/G roll, Y/H gripper. Esc to exit."""

    bl_idname = "so101.teleop"
    bl_label = "Keyboard teleop"

    def modal(self, context, event):
        if event.type == "ESC":
            context.workspace.status_text_set(None)
            context.window_manager.event_timer_remove(self._timer)
            return {"FINISHED"}
        if event.type in TELEOP_KEYS:
            if event.value == "PRESS":
                self.held.add(event.type)
            elif event.value == "RELEASE":
                self.held.discard(event.type)
            return {"RUNNING_MODAL"}
        if event.type == "TIMER":
            sim = STATE["sim"]
            rate = 1.2 * (2.5 if event.shift else 1.0) / 30
            for k in self.held:
                j, sgn = TELEOP_KEYS[k]
                sim.set_target(j, sim.target[j] + sgn * rate)
            return {"PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def invoke(self, context, event):
        context.scene.so101.mode = "JOINTS"
        self.held = set()
        self._timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("Teleop: Q/A pan · W/S lift · E/D elbow · R/F wrist · T/G roll · Y/H gripper · Shift = fast · Esc = exit")
        return {"RUNNING_MODAL"}


class SO101_PT_panel(bpy.types.Panel):
    bl_label = "SO-ARM101 Sim"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SO-101"

    def draw(self, context):
        p = context.scene.so101
        sim = STATE["sim"]
        col = self.layout.column()
        col.prop(p, "running", toggle=True, icon="PAUSE" if p.running else "PLAY")
        col.prop(p, "mode")
        if p.mode == "IK":
            col.label(text="Select IK_Target, press G to move it", icon="INFO")
        row = col.row(align=True)
        row.operator("so101.home")
        row.operator("so101.reset")
        col.operator("so101.teleop", icon="KEYINGSET")
        col.separator()
        box = col.box()
        box.label(text="Servo targets (rad)")
        for n in JOINTS:
            box.prop(p, n, slider=True)
        col.prop(p, "servo_speed")
        col.prop(p, "time_scale")
        col.prop(p, "cube_mass")
        col.separator()
        col.label(text="Look")
        col.prop(p, "filament")
        col.prop(p, "layer_lines")
        col.prop(p, "hdri")
        col.prop(p, "hdri_rotation")
        col.prop(p, "hdri_strength")
        if sim is not None:
            col.separator()
            held = sim.held_cube()
            if sim.task_name != "cubes":
                objs = sim.held_objects()
            q = sim.q()
            col.label(text=f"Physics {STATE['ratio']:.0f}x realtime · UI {STATE['fps']:.0f} Hz")
            if sim.task_name == "cubes":
                col.label(text="Holding: " + (["red", "blue", "green"][held] + " cube" if held is not None else "nothing"))
            else:
                col.label(text="Holding: " + (", ".join(objs) or "nothing"))
            if STATE.get("agent_control"):
                col.label(text="Agent in control: " + STATE.get("agent_status", ""), icon="LIGHT")
            g = sim.grasp_pos() * 100
            col.label(text=f"Grasp point: {g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f} cm")
            tau = np.abs(sim.data.actuator_force)
            col.label(text=f"Max servo load: {tau.max():.2f} / 2.94 N·m")
            col.operator("so101.reset_all")


CLASSES = [SO101Props, SO101_OT_home, SO101_OT_reset, SO101_OT_reset_all, SO101_OT_teleop, SO101_PT_panel]


def register():
    for c in CLASSES:
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
        bpy.utils.register_class(c)
    bpy.types.Scene.so101 = bpy.props.PointerProperty(type=SO101Props)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    opts = {"task": os.environ.get("SO101_TASK", "cubes"), "agent_port": None}
    i = 0
    while i < len(argv):
        if argv[i] == "--task":
            opts["task"] = argv[i + 1]
            i += 1
        elif argv[i] == "--agent":
            opts["agent_port"] = int(argv[i + 1]) if i + 1 < len(argv) and argv[i + 1].isdigit() else 8765
            i += 1 if i + 1 < len(argv) and argv[i + 1].isdigit() else 0
        i += 1
    return opts


def main():
    register()
    opts = parse_args()
    sim = Sim(task=opts["task"])
    if opts["task"] == "sandwich":
        sim.set_grip_force(1.0)
    STATE["sim"] = sim
    scene = bpy.context.scene
    STATE["syncing"] = True
    for i, n in enumerate(JOINTS):
        setattr(scene.so101, n, float(sim.target[i]))
    STATE["syncing"] = False
    build_scene(sim)
    # the sliders' limits come from the robot
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    bpy.app.timers.register(tick, first_interval=0.5, persistent=True)
    if not bpy.app.background:
        bpy.app.timers.register(setup_view, first_interval=0.2)
    print(f"[SO-101] ready (task={opts['task']})")
    if opts["agent_port"]:
        import agent_server

        agent_server.start(STATE, sync_transforms, opts["agent_port"])


if __name__ == "__main__":
    main()
