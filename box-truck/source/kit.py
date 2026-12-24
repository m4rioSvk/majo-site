"""Modelling helpers. Units are metres, Z is up and the truck faces -Y (+Z in glTF)."""
import math
from math import sin, cos, pi, tau
import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

PARTS = {}      # group name -> list of objects
MATS = {}
GROUP = ['Body']


def add(ob):
    PARTS.setdefault(GROUP[0], []).append(ob)
    return ob


def mat(name, col, metal=0, rough=.5, alpha=1, color=None, normal=None, emit=0, nscale=1, tile=(1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    b.inputs['Alpha'].default_value = alpha
    if emit:
        b.inputs['Emission Color'].default_value = (*col, 1)
        b.inputs['Emission Strength'].default_value = emit
    if alpha < 1:
        m.surface_render_method = 'BLENDED'
    if color or normal:
        uv = nt.nodes.new('ShaderNodeUVMap')
        uv.uv_map = 'UVMap'
        for path, socket in ((color, 'Base Color'), (normal, 'Normal')):
            if not path:
                continue
            t = nt.nodes.new('ShaderNodeTexImage')
            t.image = bpy.data.images.load(path, check_existing=True)
            nt.links.new(uv.outputs[0], t.inputs[0])
            if socket == 'Normal':
                t.image.colorspace_settings.name = 'Non-Color'
                nm = nt.nodes.new('ShaderNodeNormalMap')
                nm.uv_map = 'UVMap'
                nm.inputs['Strength'].default_value = nscale
                nt.links.new(t.outputs[0], nm.inputs['Color'])
                nt.links.new(nm.outputs[0], b.inputs['Normal'])
            else:
                nt.links.new(t.outputs[0], b.inputs[socket])
    MATS[name] = m
    return m


def mesh(name, verts, faces, mats, fmat=None, normals=None, uvs=None):
    """faces index verts; normals and uvs are per face corner."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    names = list(dict.fromkeys(mats))
    for n in names:
        me.materials.append(MATS[n])
    if fmat is None:
        fmat = [mats[0]] * len(faces)
    for poly, m in zip(me.polygons, fmat):
        poly.material_index = names.index(m)
        poly.use_smooth = True
    layer = me.uv_layers.new(name='UVMap')
    if uvs:
        for i, uv in enumerate(uvs):
            layer.data[i].uv = uv
    if normals:
        me.normals_split_custom_set([tuple(n) for n in normals])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return add(ob)


def bevel(ob, width, segments=1, angle=35):
    md = ob.modifiers.new('bevel', 'BEVEL')
    md.width = width
    md.segments = segments
    md.limit_method = 'ANGLE'
    md.angle_limit = math.radians(angle)
    md.harden_normals = True
    return ob


def solid(name, bm, m, bev=.004, segments=1, angle=35):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(MATS[m])
    if not me.uv_layers:
        me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return add(bevel(ob, bev, segments, angle))


def box(m, x, y, z, bev=.006, rot=(0, 0, 0), both=False, segments=1, name='box'):
    """Box from (x0,x1),(y0,y1),(z0,z1); rot is about its centre; both adds a mirrored copy."""
    c = Vector((sum(x) / 2, sum(y) / 2, sum(z) / 2))
    obs = []
    for s in ((1, -1) if both else (1,)):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1)
        for v in bm.verts:
            v.co = Vector((v.co.x * abs(x[1] - x[0]), v.co.y * abs(y[1] - y[0]), v.co.z * abs(z[1] - z[0])))
        ob = solid(name, bm, m, bev, segments)
        ob.location = (c.x * s, c.y, c.z)
        ob.rotation_euler = (rot[0], rot[1] * s, rot[2] * s)
        obs.append(ob)
    return obs


def prism(m, pts, axis, a, b, bev=.004, both=False, name='prism', segments=1, angle=35):
    """Extrude a 2D outline. axis x: pts are (y,z); axis y: pts are (x,z); axis z: pts are (x,y)."""
    f = {'x': lambda p, t: (t, p[0], p[1]), 'y': lambda p, t: (p[0], t, p[1]), 'z': lambda p, t: (p[0], p[1], t)}[axis]
    for s in ((1, -1) if both else (1,)):
        bm = bmesh.new()
        rows = []
        for t in (a, b):
            q = [f(p, t) for p in pts]
            rows.append([bm.verts.new((c[0] * s, c[1], c[2])) for c in q])
        n = len(pts)
        for i in range(n):
            bm.faces.new((rows[0][i], rows[0][(i + 1) % n], rows[1][(i + 1) % n], rows[1][i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[1])
        solid(name, bm, m, bev, segments, angle)


def revolve(m, prof, centre, axis='x', seg=24, flip=1, uv=None, name='revolve', both=False, angle=30):
    """Lathe an open profile of (radius, offset along axis). Hard corners are split by angle."""
    for s in ((1, -1) if both else (1,)):
        V, F = [], []
        for r, o in prof:
            for i in range(seg):
                t = tau * i / seg
                u, w = r * cos(t), r * sin(t)
                p = {'x': (o, u, w), 'y': (u, o, w), 'z': (u, w, o)}[axis]
                V.append(((centre[0] + p[0]) * s, centre[1] + p[1], centre[2] + p[2]))
        uvs = []
        for j in range(len(prof) - 1):
            for i in range(seg):
                k = (i + 1) % seg
                f = [j * seg + i, j * seg + k, (j + 1) * seg + k, (j + 1) * seg + i]
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if (axis == 'y') != (flip * s < 0):
                    f.reverse()
                    q.reverse()
                F.append(f)
                if uv:
                    uvs += [(a / seg * uv[0], uv[1][b]) for a, b in q]
        # Drop collapsed quads at the axis.
        ob = mesh(name, V, F, [m], uvs=uvs or None)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        for e in bm.edges:
            e.smooth = len(e.link_faces) != 2 or e.calc_face_angle(0) < math.radians(angle)
        bm.to_mesh(ob.data)
        bm.free()


def cyl(m, r, a, b, seg=16, bev=.006, both=False, name='cyl'):
    """Capped cylinder from point a to point b."""
    for s in ((1, -1) if both else (1,)):
        A, B = Vector((a[0] * s, a[1], a[2])), Vector((b[0] * s, b[1], b[2]))
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=(B - A).length)
        q = (B - A).to_track_quat('Z', 'Y')
        for v in bm.verts:
            v.co = q @ v.co + (A + B) / 2
        solid(name, bm, m, min(bev, r * .4), 1, 50)


def tube(m, pts, r, seg=8, both=False, name='tube'):
    for s in ((1, -1) if both else (1,)):
        P = [Vector((p[0] * s, p[1], p[2])) for p in pts]
        bm = bmesh.new()
        N, rows = None, []
        for i, p in enumerate(P):
            t = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
            N = t.orthogonal().normalized() if N is None else (N - t * N.dot(t)).normalized()
            B = t.cross(N)
            rows.append([bm.verts.new(p + r * (N * cos(tau * k / seg) + B * sin(tau * k / seg))) for k in range(seg)])
        for a, b in zip(rows, rows[1:]):
            for k in range(seg):
                bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1])
        solid(name, bm, m, .0005, 1, 60)


def strip(m, path, prof, name='strip', both=False, closed=True, caps=True, angle=35):
    """Sweep: path gives (origin, u axis, v axis); prof is a list of (u, v)."""
    for s in ((1, -1) if both else (1,)):
        bm = bmesh.new()
        rows = []
        for o, u, v in path:
            row = []
            for a, b in prof:
                c = Vector(o) + Vector(u) * a + Vector(v) * b
                row.append(bm.verts.new((c.x * s, c.y, c.z)))
            rows.append(row)
        n = len(prof)
        for a, b in zip(rows, rows[1:]):
            for k in range(n if closed else n - 1):
                bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
        if caps and closed:
            bm.faces.new(rows[0])
            bm.faces.new(rows[-1])
        solid(name, bm, m, .003, 1, angle)


def rounded(pts, r, n=4):
    """Round the corners of a 2D polygon; r is a number or one radius per corner."""
    out = []
    k = len(pts)
    for i in range(k):
        rr = r[i] if isinstance(r, (list, tuple)) else r
        p, a, b = Vector(pts[i]), Vector(pts[i - 1]), Vector(pts[(i + 1) % k])
        if rr <= 0:
            out.append(tuple(p))
            continue
        da, db = (a - p), (b - p)
        half = da.angle(db) / 2
        d = min(rr / math.tan(half), da.length * .49, db.length * .49)
        A, B = p + da.normalized() * d, p + db.normalized() * d
        for j in range(n + 1):
            t = j / n
            out.append(tuple(A * (1 - t) ** 2 + p * 2 * t * (1 - t) + B * t * t))
    return out


def dense(pts, step=.07, closed=True):
    out = []
    n = len(pts)
    for i in range(n if closed else n - 1):
        a, b = Vector(pts[i]), Vector(pts[(i + 1) % n])
        k = max(1, math.ceil((b - a).length / step))
        out += [tuple(a.lerp(b, j / k)) for j in range(k)]
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def inside(p, poly):
    c, n = False, len(poly)
    for i in range(n):
        a, b = poly[i], poly[i - 1]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            c = not c
    return c


def skin(name, S, regions, us, vs, base, wall='rubber', both=True, liner=None):
    """Cut panels into a parametric surface S(u,v).

    regions: (material or None for a hole, outline in (u,v), offset along the normal[, wall depth]).
    Later regions win. Normals come from S itself, so panels shade as one smooth surface.
    """
    u0, u1, v0, v1 = us[0], us[-1], vs[0], vs[-1]
    clampu, clampv = (lambda u: min(max(u, u0), u1)), (lambda v: min(max(v, v0), v1))
    cut = [(m, dense([(clampu(a), clampv(b)) for a, b in o]), off) for m, o, off in regions]
    pts, edges = [], []
    for u in us:
        for v in vs:
            pts.append(Vector((u, v)))
    for loop in [[(u, v0) for u in us] + [(u1, v) for v in vs[1:]] + [(u, v1) for u in us[-2::-1]] + [(u0, v) for v in vs[-2:0:-1]]] + [c[1] for c in cut]:
        k = len(pts)
        pts += [Vector(p) for p in loop]
        edges += [(k + i, k + (i + 1) % len(loop)) for i in range(len(loop))]
    # Keep every row as a real edge so creases stay straight around the cut-outs.
    nv = len(vs)
    edges += [(i * nv + j, (i + 1) * nv + j) for i in range(len(us) - 1) for j in range(nv)]
    P, _, T = delaunay_2d_cdt(pts, edges, [], 0, 1e-5)[:3]
    h = 1e-3
    cache = {}

    def normal(i):
        if i not in cache:
            u, v = P[i]
            du = Vector(S(clampu(u + h), v)) - Vector(S(clampu(u - h), v))
            dv = Vector(S(u, clampv(v + h))) - Vector(S(u, clampv(v - h)))
            cache[i] = (Vector(S(u, v)), du.cross(dv).normalized())
        return cache[i]
    label = []
    for t in T:
        c = sum((P[i] for i in t), Vector((0, 0))) / 3
        lab = -1
        for i, (_, o, _) in enumerate(cut):
            if inside(c, o):
                lab = i
        label.append(lab)
    M = lambda l: base if l < 0 else cut[l][0]
    O = lambda l: 0 if l < 0 else cut[l][2]
    boxes = [(min(p[0] for p in o), max(p[0] for p in o), min(p[1] for p in o), max(p[1] for p in o)) for _, o, _ in cut]
    V, F, FM, N, UV, idx = [], [], [], [], [], {}

    def vert(i, off):
        k = (i, round(off, 5))
        if k not in idx:
            p, n = normal(i)
            idx[k] = len(V)
            V.append(p + n * off)
        return idx[k]
    owner = {}
    for t, l in zip(T, label):
        t = list(t)
        a, b, c = (P[i] for i in t)
        if (b - a).x * (c - a).y - (b - a).y * (c - a).x < 0:
            t.reverse()
        for i in range(3):
            owner[(t[i], t[(i + 1) % 3])] = l
        if M(l) is None:
            continue
        F.append([vert(i, O(l)) for i in t])
        FM.append(M(l))
        N += [normal(i)[1] for i in t]
        q = boxes[l] if l >= 0 else (u0, u1, v0, v1)
        UV += [((P[i].x - q[0]) / (q[1] - q[0]), (P[i].y - q[2]) / (q[3] - q[2])) for i in t]
        if liner:
            if M(l) not in ('glass',):
                F.append([vert(i, -.035) for i in reversed(t)])
                FM.append(liner)
                N += [-normal(i)[1] for i in reversed(t)]
                UV += [(0, 0)] * 3
    for (a, b), l in owner.items():
        k = owner.get((b, a))
        if k is None or M(l) is None:
            continue
        lo = O(l) - .035 if M(k) is None else O(k)
        if O(l) - lo < 1e-5:
            continue
        # Wall down from the higher panel to the lower one.
        F.append([vert(b, O(l)), vert(a, O(l)), vert(a, lo), vert(b, lo)])
        FM.append(M(l) if M(l) not in ('glass', 'headlight') else wall)
        p0, p1 = normal(a)[0], normal(b)[0]
        n = (p1 - p0).cross(normal(a)[1]).normalized()
        N += [n] * 4
        UV += [(0, 0)] * 4
    used = [base] + [c[0] for c in cut if c[0]] + [wall] + ([liner] if liner else [])
    used = [u for u in dict.fromkeys(used) if u in FM]
    mesh(name, V, F, used, FM, N, UV)
    if both:
        k = 0
        F2, N2, U2 = [], [], []
        for f in F:
            n = len(f)
            F2.append(f[::-1])
            N2 += [Vector((-c.x, c.y, c.z)) for c in N[k:k + n][::-1]]
            U2 += UV[k:k + n][::-1]
            k += n
        mesh(name, [(-c.x, c.y, c.z) for c in V], F2, used, FM, N2, U2)


def spline(pts):
    """Smooth 1D interpolation through (x, y) with no overshoot."""
    X, Y = zip(*pts)
    d = [(Y[i + 1] - Y[i]) / (X[i + 1] - X[i]) for i in range(len(X) - 1)]
    m = [d[0]] + [0 if a * b <= 0 else 2 * a * b / (a + b) for a, b in zip(d, d[1:])] + [d[-1]]

    def f(x):
        if x <= X[0]:
            return Y[0] + m[0] * (x - X[0])
        if x >= X[-1]:
            return Y[-1] + m[-1] * (x - X[-1])
        i = max(j for j in range(len(X) - 1) if X[j] <= x)
        w = X[i + 1] - X[i]
        t = (x - X[i]) / w
        return ((2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * w * m[i]
                + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * w * m[i + 1])
    return f


def smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0), 1)
    return t * t * (3 - 2 * t)


def lin(a, b, n):
    return [a + (b - a) * i / n for i in range(n + 1)]
