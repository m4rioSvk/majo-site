"""Builds models/clock.glb, the astronomical clock in the hero.

    pip install bpy pillow          # bpy is Blender as a Python module; it needs a matching Python version
    python models/source/clock.py   # writes models/source/clock.raw.glb
    cd models && npx @gltf-transform/cli optimize source/clock.raw.glb clock.glb --compress false \\
        --texture-compress webp --flatten false --join false --simplify false --palette false
    npx @gltf-transform/cli meshopt clock.glb clock.glb --level medium --quantize-normal 12

The clock lies in the XY plane and faces +Z, which is also how Three.js sees it.
Every moving part is one named object, and main.js animates them by name.
"""
import math
import os
import random
import tempfile
from math import cos, pi, sin, tau

import bpy  # must come before bmesh and mathutils
import bmesh
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "clock.raw.glb")
FONTS = "/usr/share/fonts/truetype/"
SERIF = FONTS + "liberation/LiberationSerif-Bold.ttf"
SYMBOLS = FONTS + "dejavu/DejaVuSans-Bold.ttf"  # has the zodiac signs

ROMAN = "I II III IV V VI VII VIII IX X XI XII".split() * 2
SKY_R = 1.95      # painted sky disc
RAIL_R = 3.02     # keep in step with RAIL_R in main.js
GEAR_MODULE = 0.025  # pitch radius = teeth * module / 2, so any two gears mesh

random.seed(11)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# --- Materials ---------------------------------------------------------------
def material(name, color, metal=0.0, rough=0.4, coat=0.0, emit=0.0, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    i = bsdf.inputs
    i["Base Color"].default_value = (*color, 1)
    i["Metallic"].default_value = metal
    i["Roughness"].default_value = rough
    i["Coat Weight"].default_value = coat
    if emit:
        i["Emission Color"].default_value = (*color, 1)
        i["Emission Strength"].default_value = emit
    if image:
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(image)
        uvs = m.node_tree.nodes.new("ShaderNodeUVMap")
        uvs.uv_map = "UVMap"
        m.node_tree.links.new(uvs.outputs["UV"], tex.inputs["Vector"])
        m.node_tree.links.new(tex.outputs["Color"], i["Base Color"])
    return m


def paint_sky(size=1024, up=2):
    """Day, twilight and night, laid out like the real dial, plus gold stars."""
    s = size * up
    px = lambda x, y: (s / 2 + x / SKY_R * s / 2, s / 2 - y / SKY_R * s / 2)

    def disc(draw, x, y, r, fill):
        cx, cy = px(x, y)
        rr = r / SKY_R * s / 2
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=fill)

    img = Image.new("RGB", (s, s), (10, 34, 92))
    d = ImageDraw.Draw(img)
    for k in range(60, 0, -1):  # daylight glow around the noon side
        t = k / 60
        disc(d, 0, 0.55, 2.3 * t, tuple(int(a + (b - a) * t) for a, b in zip((58, 128, 214), (10, 34, 92))))
    for k in range(30, 0, -1):  # twilight crescent
        t = k / 30
        disc(d, 0, -0.93 - 0.19 * (1 - t), 0.8 + 0.22 * t,
             tuple(int(a + (b - a) * t) for a, b in zip((214, 92, 38), (120, 50, 74))))
    for k in range(40, 0, -1):  # night
        t = k / 40
        disc(d, 0, -1.12, 0.8 * t, tuple(int(a + (b - a) * t) for a, b in zip((5, 8, 26), (12, 20, 54))))
    img = img.filter(ImageFilter.GaussianBlur(3 * up))
    d = ImageDraw.Draw(img)

    def star(x, y, r):
        cx, cy = px(x, y)
        rr = r / SKY_R * s / 2
        pts = [(cx + (rr if k % 2 == 0 else rr * 0.24) * sin(tau * k / 8),
                cy - (rr if k % 2 == 0 else rr * 0.24) * cos(tau * k / 8)) for k in range(8)]
        d.polygon(pts, fill=(236, 190, 104))

    for _ in range(46):
        a, r = random.uniform(0, tau), 0.76 * math.sqrt(random.random())
        star(r * cos(a), -1.12 + r * sin(a), random.choice((0.014, 0.02, 0.036)))
    for _ in range(90):
        a, r = random.uniform(-0.35, pi + 0.35), random.uniform(1.36, 1.88)
        star(r * cos(a), r * sin(a), random.choice((0.012, 0.018, 0.034)))
    path = os.path.join(tempfile.mkdtemp(), "sky.png")
    img.resize((size, size), Image.LANCZOS).save(path)
    return path


brass = material("brass", (0.83, 0.55, 0.23), 1, 0.24)
copper = material("copper", (0.76, 0.34, 0.19), 1, 0.3)
steel = material("steel", (0.45, 0.51, 0.6), 1, 0.3)
enamel = material("enamel", (0.010, 0.026, 0.075), 0.1, 0.28, coat=1)
sky = material("sky", (1, 1, 1), 0.0, 0.42, coat=0.6, image=paint_sky())
glass = material("glass", (0.8, 0.93, 1), 0, 0.05)
sunlit = material("sun", (1, 0.42, 0.08), 0, 0.4, emit=1)
jewel = material("jewel", (0.03, 0.5, 1), 0, 0.3, emit=1)
moon_lit = material("moon", (0.88, 0.85, 0.76), 0, 0.6)
moon_dark = material("moon_dark", (0.012, 0.018, 0.04), 0.2, 0.4)

# --- Geometry helpers. Everything made between two part() calls is joined. ----
I4 = Matrix.Identity(4)
current = []


def move(x=0, y=0, z=0, turn=0):
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(turn, 4, "Z")


def facing(direction):
    return Vector(direction).normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()


def add(bm, mat, at=I4, bevel=0.0, segments=2):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("m")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("m", me)
    scene.collection.objects.link(ob)
    me.materials.append(mat)
    md = ob.modifiers.new("bevel", "BEVEL")
    md.width = bevel or 0.0002
    md.segments = segments if bevel else 1
    md.limit_method = "ANGLE"
    md.angle_limit = math.radians(35)
    md.harden_normals = True
    ob.matrix_world = at
    current.append(ob)
    return ob


def lathe(profile, mat, at=I4, seg=128, bevel=0.0, segments=2):
    """Spins (radius, z) points around Z. Radius 0 closes the shape on the axis."""
    bm = bmesh.new()
    rows = [[bm.verts.new((0, 0, z))] if r < 1e-6 else
            [bm.verts.new((r * cos(tau * i / seg), r * sin(tau * i / seg), z)) for i in range(seg)]
            for r, z in profile]
    pairs = list(zip(rows, rows[1:]))
    if len(rows[0]) > 1:
        pairs.append((rows[-1], rows[0]))
    for a, b in pairs:
        for i in range(seg):
            j = (i + 1) % seg
            face = list(dict.fromkeys((a[i % len(a)], a[j % len(a)], b[j % len(b)], b[i % len(b)])))
            if len(face) > 2:
                bm.faces.new(face)
    return add(bm, mat, at, bevel, segments)


def disc(r, h, mat, at=I4, seg=128, bevel=0.0):
    return lathe([(0, 0), (r, 0), (r, h), (0, h)], mat, at, seg, bevel)


def ring(inner, outer, h, mat, at=I4, seg=160, bevel=0.0, segments=2):
    return lathe([(inner, 0), (outer, 0), (outer, h), (inner, h)], mat, at, seg, bevel, segments)


def box(sx, sy, sz, mat, at=I4, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, (v.co.z + 0.5) * sz))
    return add(bm, mat, at, bevel, 1)


def prism(points, h, mat, at=I4, bevel=0.0):
    bm = bmesh.new()
    lo = [bm.verts.new((x, y, 0)) for x, y in points]
    hi = [bm.verts.new((x, y, h)) for x, y in points]
    bm.faces.new(lo)
    bm.faces.new(hi)
    for i in range(len(lo)):
        j = (i + 1) % len(lo)
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    return add(bm, mat, at, bevel, 1)


def ball(r, mat, at=I4, u=20, v=12):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r)
    return add(bm, mat, at)


def text(s, size, mat, at, font=SERIF):
    c = bpy.data.curves.new("t", "FONT")
    c.body, c.size, c.extrude = s, size, 0.012
    c.align_x = c.align_y = "CENTER"
    c.resolution_u = 4
    c.font = bpy.data.fonts.load(font, check_existing=True)
    c.materials.append(mat)
    ob = bpy.data.objects.new("t", c)
    scene.collection.objects.link(ob)
    ob.matrix_world = at
    current.append(ob)


def gear(teeth, h, mat, spokes, hub, module=GEAR_MODULE):
    pitch = teeth * module / 2
    tip, root, inner = pitch + module * 0.9, pitch - module * 1.1, pitch - module * 1.1 - max(0.05, pitch * 0.14)
    outline = [(r, tau * (t + f) / teeth) for t in range(teeth)
               for f, r in ((0.02, root), (0.24, root), (0.42, tip), (0.70, tip), (0.88, root))]
    n = len(outline)
    bm = bmesh.new()
    out = [[bm.verts.new((r * cos(a), r * sin(a), z)) for r, a in outline] for z in (0, h)]
    inn = [[bm.verts.new((inner * cos(a), inner * sin(a), z)) for _, a in outline] for z in (0, h)]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((out[0][i], out[0][j], out[1][j], out[1][i]))
        bm.faces.new((inn[0][j], inn[0][i], inn[1][i], inn[1][j]))
        bm.faces.new((out[1][i], out[1][j], inn[1][j], inn[1][i]))
        bm.faces.new((out[0][j], out[0][i], inn[0][i], inn[0][j]))
    add(bm, mat, bevel=0.004, segments=1)
    ring(inner + 0.012, inner + 0.03, h * 1.25, mat, move(z=-h * 0.125), 96, 0.004, 1)
    lathe([(hub * 0.4, -h * 0.3), (hub, -h * 0.3), (hub, h * 1.1), (hub * 0.7, h * 1.4), (hub * 0.4, h * 1.4)],
          mat, seg=48, bevel=0.006)
    ball(hub * 0.42, steel, move(z=h * 1.1))
    for s in range(spokes):  # tapered spokes
        a, b = hub * 0.36, hub * 0.2
        prism([(hub * 0.8, -a), (inner + 0.02, -b), (inner + 0.02, b), (hub * 0.8, a)], h * 0.7, mat,
              move(turn=tau * s / spokes) @ move(z=h * 0.15), 0.006)


def part(name, at=(0, 0, 0), parent=None):
    """Joins everything built since the last call into one mesh, under a pivot called name.

    The mesh gets its own node because compression moves and scales mesh nodes, and the
    pivot has to stay clean for main.js to turn it.
    """
    bpy.ops.object.select_all(action="DESELECT")
    for ob in current:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = current[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.name = ob.data.name = name + "Mesh"
    pivot = bpy.data.objects.new(name, None)
    scene.collection.objects.link(pivot)
    pivot.location = at
    pivot.parent = parent
    ob.parent = pivot
    current.clear()
    return pivot


# --- Dial --------------------------------------------------------------------
lathe([(0, -0.16), (2.5, -0.16), (2.62, -0.1), (2.62, -0.03), (0, -0.03)], enamel, seg=192, bevel=0.01)
face = disc(SKY_R, 0.03, sky, move(z=-0.02), 160)
uv = face.data.uv_layers.new(name="UVMap")
for loop in face.data.loops:
    p = face.data.vertices[loop.vertex_index].co
    uv.data[loop.index].uv = (0.5 + p.x / SKY_R / 2, 0.5 + p.y / SKY_R / 2)
ring(1.93, 2.0, 0.08, brass, move(z=-0.02), bevel=0.014)
for r, y in ((1.02, -0.93), (0.8, -1.12)):
    ring(r - 0.012, r + 0.012, 0.03, brass, move(y=y), 128, 0.005, 1)
for r in (0.66, 1.3):
    ring(r - 0.009, r + 0.009, 0.022, brass, move(z=0.008), 128, 0.004, 1)
for k in range(12):  # hour lines, leaving the night disc clear
    a = pi * k / 11
    box(1.28, 0.013, 0.016, brass, move(turn=a) @ move(x=1.3, z=0.008), 0.003)
for k in range(24):  # sunburst around the axle
    a, w = tau * k / 24, 0.034 if k % 2 else 0.05
    prism([(0.3, -w / 2), (0.64 if k % 2 else 0.54, 0), (0.3, w / 2)], 0.016, brass, move(turn=a) @ move(z=0.008))
ring(2.0, 2.56, 0.08, enamel, move(z=-0.02), 192, 0.012)
for r in (2.115, 2.45):
    ring(r - 0.006, r + 0.006, 0.012, brass, move(z=0.055), 192)
for i, numeral in enumerate(ROMAN):  # 24 hours, noon at the top
    a = pi / 2 - tau * (i + 1) / 24
    text(numeral, 0.23, brass, move(2.28 * cos(a), 2.28 * sin(a), 0.07, a - pi / 2))
    b = a + tau / 48
    prism([(-0.03, 0), (0, -0.05), (0.03, 0), (0, 0.05)], 0.016, brass, move(2.28 * cos(b), 2.28 * sin(b), 0.06, b - pi / 2))
for i in range(144):
    a, ln = tau * i / 144, 0.07 if i % 6 == 0 else 0.035
    box(0.01 if i % 6 else 0.016, ln, 0.014, brass, move(turn=a) @ move(2.095 - ln / 2, 0, 0.056, pi / 2))
lathe([(2.53, -0.18), (2.66, -0.18), (2.7, -0.12), (2.7, 0.0), (2.66, 0.09), (2.61, 0.12), (2.56, 0.1), (2.53, 0.05)],
      brass, seg=192, bevel=0.012)
for i in range(96):  # studs on the bezel
    a = tau * i / 96
    ball(0.017, brass, move(2.615 * cos(a), 2.615 * sin(a), 0.12), 8, 6)
part("Dial")

# --- Zodiac ring ---------------------------------------------------------------
ring(1.02, 1.36, 0.05, enamel, seg=128, bevel=0.008)
for r in (1.0, 1.37):
    lathe([(r - 0.032, -0.02), (r + 0.032, -0.02), (r + 0.032, 0.06), (r + 0.012, 0.08), (r - 0.012, 0.08), (r - 0.032, 0.06)],
          brass, seg=128, bevel=0.006)
for i in range(12):
    a, b = tau * i / 12, tau * (i + 0.5) / 12
    box(0.33, 0.016, 0.018, brass, move(turn=a) @ move(x=1.185, z=0.048), 0.003)
    text(chr(0x2648 + i), 0.23, brass, move(1.185 * cos(b), 1.185 * sin(b), 0.058, b - pi / 2), SYMBOLS)
for i in range(72):
    a = tau * i / 72
    box(0.03, 0.007, 0.01, brass, move(turn=a) @ move(x=1.325, z=0.047))
for i in range(3):  # sickle-shaped spokes
    pts = [(0.08 + 0.92 * t, 0.2 * sin(pi * t)) for t in (k / 12 for k in range(13))]
    w = [0.05 - 0.028 * sin(pi * k / 12) for k in range(13)]
    prism([(x, y - h) for (x, y), h in zip(pts, w)] + [(x, y + h) for (x, y), h in reversed(list(zip(pts, w)))],
          0.035, brass, move(turn=tau * i / 3), 0.006)
ring(0.05, 0.15, 0.07, brass, move(z=-0.015), 48, 0.01)
part("Zodiac", (0.0, 0.0, 0.42))

# --- Gear train. Positions are pitch-exact so the teeth mesh; main.js turns them. ---
pitch = lambda n, m=GEAR_MODULE: n * m / 2


def polar(origin, r, deg):
    return (origin[0] + r * cos(math.radians(deg)), origin[1] + r * sin(math.radians(deg)), origin[2])


g0 = (0, 0, 0.16)
g1 = polar(g0, pitch(48) + pitch(26), 168)
g2 = polar(g1, pitch(26) + pitch(20), 215)
g3 = polar(g0, pitch(48) + pitch(34), -56)
for name, teeth, mat, spokes, hub, at in (("Gear48", 48, brass, 6, 0.12, g0), ("Gear26", 26, copper, 5, 0.075, g1),
                                          ("Gear20", 20, steel, 4, 0.06, g2), ("Gear34", 34, copper, 5, 0.09, g3)):
    gear(teeth, 0.06, mat, spokes, hub)
    part(name, at)
for name, teeth, mat, spokes, hub, at in (("BackGear72", 72, copper, 7, 0.2, (-2.2, -1.75, -0.62)),
                                          ("BackGear56", 56, brass, 6, 0.18, (2.3, 1.85, -0.62)),
                                          ("BackGear40", 40, steel, 5, 0.14, (2.4, -1.95, -0.56))):
    gear(teeth, 0.11, mat, spokes, hub, module=0.04)
    part(name, at)

# --- Hands, each pointing along +X ---------------------------------------------


def hand_bar(length, tail, w):
    prism([(-tail, -w * 0.9), (0, -w * 0.6), (length, -w * 0.35), (length, w * 0.35), (0, w * 0.6), (-tail, w * 0.9)],
          0.028, brass, bevel=0.007)
    ring(0.05, 0.125, 0.055, brass, move(z=-0.012), 48, 0.01)
    ring(0.03, 0.07, 0.035, brass, move(x=-tail, z=-0.003), 32, 0.006)


hand_bar(1.5, 0.42, 0.055)
lathe([(0, 0), (0.15, 0), (0.165, 0.03), (0.12, 0.075), (0, 0.095)], sunlit, move(x=1.62, z=-0.01), 48)
ring(0.16, 0.195, 0.07, brass, move(x=1.62, z=-0.01), 64, 0.01)
for k in range(24):
    a, ln, w = tau * k / 24, 0.15 if k % 2 == 0 else 0.09, 0.024
    prism([(0.19, -w), (0.19 + ln, 0), (0.19, w)], 0.024, brass, move(x=1.62) @ move(turn=a), 0.004)
part("HandSun", (0, 0, 0.60))

hand_bar(1.42, 0.42, 0.05)
ring(0.175, 0.205, 0.05, steel, move(x=1.62, z=-0.01), 64, 0.01)
hand_moon = part("HandMoon", (0, 0, 0.72))
moon = ball(0.165, moon_lit, u=48, v=24)  # the +X half is lit
moon.data.materials.append(moon_dark)
for p in moon.data.polygons:
    if p.center.x < 0:
        p.material_index = 1
part("Moon", (1.62, 0, 0.02), hand_moon)

hand_bar(1.72, 0.5, 0.06)
prism([(1.66, -0.02), (1.72, -0.085), (1.8, -0.06), (2.02, 0), (1.8, 0.06), (1.72, 0.085), (1.66, 0.02)], 0.03, brass, bevel=0.007)
ball(0.035, jewel, move(x=1.76, z=0.03))
part("HandTime", (0, 0, 0.84))

lathe([(0, -0.1), (0.045, -0.1), (0.045, 0.9), (0.085, 0.92), (0.085, 0.98), (0.05, 1.02), (0, 1.03)], brass, seg=40, bevel=0.006)
ball(0.06, jewel, move(z=1.05), 28, 16)
part("Axle")

# --- Glass message rail ----------------------------------------------------------
bm = bmesh.new()
N, K = 192, 16
grid = [[bm.verts.new(((RAIL_R + 0.085 * cos(tau * k / K)) * cos(tau * i / N), (RAIL_R + 0.085 * cos(tau * k / K)) * sin(tau * i / N),
                       0.085 * sin(tau * k / K))) for k in range(K)] for i in range(N)]
for i in range(N):
    for k in range(K):
        bm.faces.new((grid[i][k], grid[(i + 1) % N][k], grid[(i + 1) % N][(k + 1) % K], grid[i][(k + 1) % K]))
add(bm, glass)
part("RailGlass", (0, 0, 0.12))
for i in range(12):
    a = tau * (i + 0.5) / 12
    collar = Matrix.Translation((RAIL_R * cos(a), RAIL_R * sin(a), 0)) @ facing((-sin(a), cos(a), 0))
    lathe([(0.084, -0.09), (0.104, -0.09), (0.104, -0.05), (0.128, -0.04), (0.128, 0.04), (0.104, 0.05), (0.104, 0.09), (0.084, 0.09)],
          brass, collar, 32, 0.005, 1)
    box(0.24, 0.045, 0.045, brass, move(turn=a) @ move(x=2.795, z=-0.022), 0.01)
    ball(0.034, brass, move(2.685 * cos(a), 2.685 * sin(a), 0), 12, 8)
part("RailBrackets", (0, 0, 0.12))

tris = 0
for ob in (o for o in scene.objects if o.type == "MESH"):
    ob.data.calc_loop_triangles()
    tris += len(ob.data.loop_triangles)
    print(f"{ob.name:14} {len(ob.data.loop_triangles):7} triangles")
print("total", tris)
bpy.ops.export_scene.gltf(filepath=OUT, export_yup=False, export_cameras=False, export_lights=False)
