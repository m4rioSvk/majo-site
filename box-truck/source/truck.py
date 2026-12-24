"""Builds the box truck from scratch and exports truck_raw.glb.

    pip install bpy pillow numpy
    python truck.py --out build             # model, bake ambient occlusion, export
    python truck.py --out build --preview   # also render still pictures
"""
import argparse
import math
import os
import sys
from math import sin, cos, pi, tau

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textures
from kit import *
import kit

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='build')
ap.add_argument('--preview', action='store_true')
ap.add_argument('--no-bake', action='store_true')
ap.add_argument('--views', default='hero,side,rear,front')
args = ap.parse_args()
OUT = os.path.abspath(args.out)
TEX = os.path.join(OUT, 'textures')
textures.make(TEX)
T = lambda n: os.path.join(TEX, n)

bpy.ops.wm.read_factory_settings(use_empty=True)

mat('paint', (.80, .79, .76), 0, .34)
mat('box_panel', (.72, .71, .68), 0, .5)
mat('trim', (.045, .046, .05), 0, .42)
mat('plastic', (.032, .033, .036), 0, .58)
mat('rubber', (.018, .018, .019), 0, .75)
mat('chassis', (.028, .029, .032), .4, .55)
mat('alu', (.46, .47, .50), .9, .38)
mat('alu_dark', (.13, .135, .15), .85, .36)
mat('chrome', (.75, .76, .78), 1, .16)
mat('rim', (.50, .51, .53), .85, .36)
mat('glass', (.012, .016, .02), 0, .05, alpha=.5)
mat('interior', (.085, .088, .095), 0, .8)
mat('seat', (.15, .155, .17), 0, .9)
mat('headlight', (.9, .9, .9), .25, .16, color=T('headlight_color.png'), normal=T('headlight_normal.png'), nscale=.6)
mat('orange', (.72, .045, .008), 0, .22, normal=T('lens_normal.png'))
mat('red', (.42, .008, .008), 0, .22, normal=T('lens_normal.png'))
mat('amber', (.55, .09, .01), 0, .25)
mat('white_lens', (.75, .75, .72), 0, .2, normal=T('lens_normal.png'))
mat('plate', (1, 1, 1), 0, .45, color=T('plate_color.png'))
mat('tread', (1, 1, 1), 0, .86, color=T('tread_color.png'), normal=T('tread_normal.png'))
mat('sidewall', (.040, .040, .042), 0, .72, normal=T('sidewall_normal.png'))

# ---------------------------------------------------------------- cab surface
# S(s, v): s follows the plan outline from the nose centre round to the back,
# v is height and then the curve over into the roof.
YR, RR, R0 = -.95, .05, .15
WALL_TOP, ROOF_R = 2.02, .12
A, L1, D, L2, A2 = .82, R0 * pi / 2, 1.35, RR * pi / 2, .90
S1, S2, S3, S4, S5 = A, A + L1, A + L1 + D, A + L1 + D + L2, A + L1 + D + L2 + A2
V0, V2 = .50, WALL_TOP + ROOF_R * pi / 2
nose = spline([(.4, -2.55), (.9, -2.55), (1.15, -2.535), (1.35, -2.485), (1.6, -2.385), (2.0, -2.20), (2.2, -2.10)])
half = spline([(.4, .955), (1.1, .97), (1.35, .965), (1.7, .935), (2.05, .895), (2.2, .875)])
BOW = .075


def roof_drop(y):
    t = min(max((YR - y) / 1.25, 0), 1.3)
    return .07 - .13 * t ** 2.1


def cab(s, v):
    phi = max(0, (v - WALL_TOP) / ROOF_R)
    z = v if phi == 0 else WALL_TOP + ROOF_R * sin(phi)
    d = ROOF_R * (1 - cos(phi)) if phi else 0
    w, yf, yr, r = half(z) - d, nose(z) + d, YR - d, R0
    if s <= S1:
        x, y = s / A * (w - r), yf
    elif s <= S2:
        a = (s - S1) / R0
        x, y = w - r + r * sin(a), yf + r * (1 - cos(a))
    elif s <= S3:
        t = (s - S2) / D
        x, y = w, yf + r + t * (yr - RR - yf - r)
        # Shoulder line pressed into the door, fading out toward the nose.
        x += .016 * (1 - smooth(1.115, 1.15, v)) * smooth(0, .35, t)
    elif s <= S4:
        a = (s - S3) / RR
        x, y = w - RR * (1 - cos(a)) + .016 * (1 - smooth(1.115, 1.15, v)), yr - RR + RR * sin(a)
    else:
        x, y = (w - RR) * (1 - (s - S4) / A2), yr
    y += BOW * (x / w) ** 2 * (yr - y) / (yr - yf)
    z += roof_drop(y) * smooth(1.25, 2.0, z)
    return x, y, z


def side(y, z):
    """Real (y, z) on the flank -> surface coordinates."""
    yf = nose(z)
    y = (y - BOW * YR / (YR - yf)) / (1 - BOW / (YR - yf))
    return S2 + D * (y - yf - R0) / (YR - RR - yf - R0), z


def flank(pts, r=0, n=5):
    return [side(*p) for p in dense(rounded(pts, r, n) if r else pts, .06)]


def ring(outline, w):
    """Shrink an outline toward its inside by w."""
    n = len(outline)
    area = sum(outline[i - 1][0] * outline[i][1] - outline[i][0] * outline[i - 1][1] for i in range(n))
    out = []
    for i in range(n):
        a, p, b = Vector(outline[i - 1]), Vector(outline[i]), Vector(outline[(i + 1) % n])
        t1, t2 = (p - a).normalized(), (b - p).normalized()
        nrm = Vector((-(t1 + t2).y, (t1 + t2).x)).normalized() * (1 if area > 0 else -1)
        out.append(tuple(p + nrm * w / max(.4, nrm.dot(Vector((-t1.y, t1.x)) * (1 if area > 0 else -1)))))
    return out


ARCH_Y, ARCH_Z, ARCH_R = -1.72, .40, .475
arch = [side(ARCH_Y + ARCH_R * cos(t), max(ARCH_Z + ARCH_R * sin(t), V0)) for t in lin(.2131, pi - .2131, 22)]
arch = [side(ARCH_Y + ARCH_R * cos(.2131), V0 - .1)] + arch + [side(ARCH_Y - ARCH_R * cos(.2131), V0 - .1)]
door = rounded([(-2.225, .985), (-2.215, 1.36), (-1.915, 2.0), (-1.05, 2.0), (-1.02, 1.6), (-1.02, .985)], [.05, .12, .08, .07, .3, .05], 5)
window = rounded([(-2.165, 1.355), (-1.875, 1.955), (-1.11, 1.955), (-1.085, 1.50), (-1.50, 1.485), (-1.76, 1.355)], [.05, .08, .06, .05, .12, .12], 5)
screen = rounded([(-1, 1.21), (.985, 1.21), (.985, 2.085), (-1, 2.085)], [0, .05, .07, 0])
glass = rounded([(-1, 1.40), (.945, 1.40), (.925, 1.975), (-1, 1.975)], [0, .05, .05, 0])

LZ0, LZ1 = .765, .965
regions = [
    ('plastic', [(0, .4), (S2 + .2, .4), (S2 + .2, .70), (0, .70)], -.004),
    ('plastic', flank([(-1.42, .4), (-.8, .4), (-.8, .955), (-1.30, .955), (-1.42, .75)]), -.004),
    ('rubber', flank(door), -.010),
    ('paint', flank(ring(door, .008)), 0),
    ('rubber', flank(window), .004),
    ('glass', flank(ring(window, .022)), -.012),
    ('trim', rounded([side(-1.245, 1.185), side(-1.055, 1.185), side(-1.055, 1.285), side(-1.245, 1.285)], .012), -.012),
    ('rubber', [(0, 1.017), (S2 + .115, 1.017), (S2 + .115, 1.024), (0, 1.024)], -.007),
    ('trim', screen, .003),
    ('glass', glass, -.010),
    ('rubber', [(0, LZ0 - .012), (S2 + .115, LZ0 - .012), (S2 + .105, LZ1 + .012), (0, LZ1 + .012)], -.012),
    ('rubber', rounded([(-.5, LZ0), (.445, LZ0), (.415, LZ1), (-.5, LZ1)], [0, .01, .01, 0]), -.045),
    ('headlight', rounded([(.462, LZ0), (.80, LZ0), (.80, LZ1), (.432, LZ1)], .012), -.003),
    ('orange', rounded([(.815, LZ0), (S2 + .10, LZ0), (S2 + .09, LZ1), (.815, LZ1)], .015), .003),
    (None, arch, 0),
]
for i in range(4):
    z = 2.003 + i * .019
    regions.append(('rubber', [(0, z), (.90, z), (.90, z + .007), (0, z + .007)], -.007))
us = lin(0, S1, 7) + lin(S1, S2, 6)[1:] + lin(S2, S3, 9)[1:] + lin(S3, S4, 3)[1:] + [S5]
vs = lin(V0, 1.10, 5) + [1.115, 1.135, 1.15] + lin(1.25, WALL_TOP, 7) + lin(WALL_TOP, V2, 5)[1:]
skin('cab', cab, regions, us, vs, 'paint', liner='interior')

# Roof panel closes the ring at the top of the surface.
rim_loop = [cab(s, V2) for s in us]
xs = lambda t: [p[0] * t for p in rim_loop]
V, F, N = [], [], []
levels = [1, .66, .33, 0]
for t in levels:
    for x, y, _ in rim_loop:
        V.append((x * t, y - (1 - t) * 0, WALL_TOP + ROOF_R + roof_drop(y)))
n = len(rim_loop)
for j in range(3):
    for i in range(n - 1):
        F.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
F2 = []
for f in F:
    a, b, c = (Vector(V[k]) for k in f[:3])
    F2.append(f if (b - a).cross(Vector(V[f[3]]) - a).z >= 0 else f[::-1])


def roof_n(y):
    k = (roof_drop(y + .01) - roof_drop(y - .01)) / .02
    return Vector((0, -k, 1)).normalized()


V += [(-x, y, z) for x, y, z in V]
F2 += [[k + 4 * n for k in f[::-1]] for f in F2]
mesh('roof', V, F2, ['paint'], None, [roof_n(V[k][1]) for f in F2 for k in f])
box('paint', (-.24, .24), (-1.62, -1.22), (2.17, 2.232), .02, rot=(.03, 0, 0), segments=2)
box('trim', (-.19, .19), (-1.57, -1.27), (2.222, 2.238), .008, rot=(.03, 0, 0))


def on_cab(s, v, off=0, side_=1):
    h = 1e-3
    p = Vector(cab(s, v))
    nrm = (Vector(cab(s + h, v)) - Vector(cab(s - h, v))).cross(Vector(cab(s, v + h)) - Vector(cab(s, v - h))).normalized()
    p += nrm * off
    return Vector((p.x * side_, p.y, p.z))


# Grille: a diamond lattice clipped to the opening, plus a plain chrome bar.
def lattice(slope):
    H = LZ1 - LZ0
    for i in range(-22, 23):
        x0 = i * .043
        P = []
        for t in lin(0, 1, 24):
            x, z = x0 + slope * (t - .5) * H * 1.75, LZ0 + t * H
            if abs(x) < .438 - .03 * t:
                P.append((x, z))
        if len(P) < 2:
            continue
        a, b = P[0], P[-1]
        pa = on_cab(abs(a[0]), a[1], -.014, 1 if a[0] >= 0 else -1)
        pb = on_cab(abs(b[0]), b[1], -.014, 1 if b[0] >= 0 else -1)
        d = (pb - pa).normalized()
        up = Vector((0, -1, 0))
        sd = d.cross(up).normalized()
        V = [p + sd * k * .0042 + up * q for p in (pa, pb) for k, q in ((-1, -.008), (0, .002), (1, -.008))]
        faces = [[0, 1, 4, 3], [1, 2, 5, 4]]
        ns = [(up - sd).normalized()] * 4 + [(up + sd).normalized()] * 4
        for f in faces:
            q = [V[k] for k in f]
            if (q[1] - q[0]).cross(q[2] - q[0]).dot(up) < 0:
                f.reverse()
        mesh('grille', V, faces, ['trim'], None, ns)


lattice(1)
lattice(-1)
g = on_cab(0, .865, 0)
box('chrome', (-.062, .062), (g.y - .010, g.y + .012), (g.z - .012, g.z + .012), .008, segments=2)
# Small badge on the nose panel.
p = on_cab(.66, 1.075, .003)
box('trim', (p.x - .05, p.x + .05), (p.y - .004, p.y + .012), (p.z - .02, p.z + .02), .004, rot=(-.03, 0, .1))
box('alu_dark', (p.x - .036, p.x + .036), (p.y - .008, p.y + .008), (p.z - .008, p.z + .008), .002, rot=(-.03, 0, .1))

# Wheel arch lips and liners.
path = []
for t in lin(-.12, pi + .02, 22):
    y, z = ARCH_Y + ARCH_R * cos(t), ARCH_Z + ARCH_R * sin(t)
    zz = max(z, V0)
    q = cab(*side(min(y, -1.0), zz))
    path.append(((q[0], y, z), (1, 0, 0), (0, cos(t), sin(t))))
lip = [(-.05, -.002), (.030, -.002), (.040, .008), (.040, .028), (.024, .062), (-.004, .085), (-.05, .085)]
strip('plastic', path[:8], lip, both=True, angle=60)
strip('paint', path[7:], lip, both=True, angle=60)
path = [((0, ARCH_Y, ARCH_Z), (1, 0, 0), (0, cos(t), sin(t))) for t in lin(-.1, pi + .1, 14)]
strip('rubber', path, [(.50, .47), (.935, .47), (.935, .49), (.50, .49)], both=True)
box('rubber', (.47, .50), (ARCH_Y - .5, ARCH_Y + .5), (.42, .92), .004, both=True)

# ---------------------------------------------------------------- front bumper
prof = rounded([(-.02, .735), (.105, .735), (.165, .700), (.150, .575), (.135, .562), (.118, .385), (.085, .355), (-.06, .355)],
               [0, .02, .03, .012, .012, .02, .02, 0], 3)
prof = [p for i, p in enumerate(prof) if i == 0 or math.dist(p, prof[i - 1]) > 1e-4]
cum = [0]
for a, b in zip(prof, prof[1:]):
    cum.append(cum[-1] + math.dist(a, b))
Q = cum[-1]
END = side(-2.20, .72)[0]


def along(k):
    def f(q):
        i = max([j for j in range(len(cum) - 1) if cum[j] <= q] or [0])
        t = (q - cum[i]) / (cum[i + 1] - cum[i])
        return prof[i][k] * (1 - t) + prof[i + 1][k] * t
    return f


po, pz = along(0), along(1)


def bumper(s, q):
    q = Q - q                      # so that q grows upward like v does
    o, z = po(q), pz(q)
    p, nr = Vector(cab(s, .72)), None
    a, b = Vector(cab(max(s - 2e-3, 0), .72)), Vector(cab(s + 2e-3, .72))
    d = (b - a).normalized()
    nr = Vector((d.y, -d.x, 0))
    if s == 0:
        nr = Vector((0, -1, 0))
    k = 1 - .45 * smooth(S2, END, s)      # tucks in toward the wheel
    c = p + nr * o * k
    return c.x, c.y, z + .02 * smooth(S1, END, s) * smooth(.5, .36, z)


qz = lambda z: Q - min((abs(pz(t) - z), t) for t in lin(0, Q, 900))[1]
slots = [('rubber', rounded([(-.5, qz(.42)), (.60, qz(.42)), (.63, qz(.535)), (-.5, qz(.535))], [0, .015, .015, 0]), -.06),
         ('rubber', rounded([(.755, qz(.425)), (.875, qz(.425)), (.875, qz(.50)), (.755, qz(.50))], .01), -.03)]
skin('bumper', bumper, slots, lin(0, S1, 6) + lin(S1, S2, 6)[1:] + lin(S2, END, 3)[1:], [Q - c for c in cum[::-1]], 'plastic', wall='plastic')
for x in lin(-.55, .55, 11):
    y = bumper(abs(x), qz(.48))[1]
    box('plastic', (x - .006, x + .006), (y + .006, y + .05), (.41, .545), .002)
y = bumper(0, qz(.48))[1]
box('plastic', (-.60, .60), (y + .015, y + .04), (.472, .484), .002)
yb = bumper(.832, qz(.46))
box('white_lens', (yb[0] - .045, yb[0] + .045), (yb[1] + .012, yb[1] + .03), (.437, .488), .006, rot=(0, 0, .16), both=True)


def number_plate(x, y, z, face):
    """face -1 looks forward, +1 looks back."""
    box('plastic', (x - .165, x + .165), (y - .008, y + .008), (z - .088, z + .088), .006)
    w, h, yy = .15, .075, y + face * .0095
    V = [(x + face * -w * k, yy, z + h * j) for k, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    V = [(x - face * w * k, yy, z + h * j) for k, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh('plate', V, [[0, 1, 2, 3]], ['plate'], None, [(0, face, 0)] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)])


y = bumper(.27, qz(.50))[1]
number_plate(.27, y - .012, .505, -1)

# ---------------------------------------------------------------- wipers and mirrors
for x0, x1 in ((.12, -.42), (.78, .20)):
    hub = on_cab(x0, 1.30, .012)
    box('trim', (hub.x - .07, hub.x + .07), (hub.y - .012, hub.y + .035), (hub.z - .035, hub.z + .035), .02, rot=(-.35, 0, 0), segments=2)
    s_ = lambda x, v, o: on_cab(abs(x), v, o, 1 if x >= 0 else -1)
    mid = (x0 * .42 + x1 * .58)
    tube('trim', [s_(x0, 1.315, .035), s_(x0 * .8 + mid * .2, 1.36, .042), s_(mid, 1.462, .024)], .0075, 6)
    ends = [s_(x1 - .02 + (x0 - .10 - x1) * t, 1.455 + .012 * sin(t * pi), .004) for t in lin(0, 1, 6)]
    tube('rubber', ends, .006, 5)
    tube('trim', [p + Vector((0, -.008, .004)) for p in ends[1:-1]], .005, 5)

box('trim', (1.055, 1.235), (-2.345, -2.265), (1.44, 1.775), .035, rot=(0, 0, -.12), both=True, segments=3)
for s in (1, -1):
    c, d = Vector((1.1498 * s, -2.260, 1.6075)), .075
    a = -.12 * s
    V = [c + Vector((cos(a) * x - sin(a) * .002, sin(a) * x + .002, z)) for x, z in ((-d, -.145), (d, -.145), (d, .145), (-d, .145))]
    mesh('mirror', V, [[1, 0, 3, 2]], ['chrome'], None, [(-sin(a), cos(a), 0)] * 4)
arm = lambda o: [(.965, -2.175 + o, 1.245 - o * .3), (1.00, -2.22 + o, 1.25), (1.045, -2.29 + o, 1.35), (1.085, -2.345 + o * .4, 1.46 + o), (1.115, -2.36, 1.56 + o * 1.2), (1.14, -2.335, 1.61 + o * 1.2)]
tube('trim', arm(0), .011, 7, both=True)
tube('trim', arm(.055), .009, 7, both=True)
box('trim', (.945, .985), (-2.20, -2.10), (1.215, 1.275), .012, both=True, segments=2)

# ---------------------------------------------------------------- cab interior
box('interior', (-.90, .90), (-2.38, -1.0), (.86, .92), .005)
prism('interior', [(-2.42, .9), (-2.05, .9), (-2.03, 1.28), (-2.12, 1.36), (-2.38, 1.375)], 'x', -.88, .88, .015)
box('interior', (.28, .72), (-2.19, -2.02), (1.33, 1.43), .03, segments=2)
for x, w in ((.48, .25), (-.10, .22), (-.56, .22)):
    box('seat', (x - w, x + w), (-1.72, -1.22), (1.02, 1.17), .045, segments=2)
    box('seat', (x - w, x + w), (-1.26, -1.12), (1.10, 1.66), .045, rot=(-.14, 0, 0), segments=2)
    box('seat', (x - .12, x + .12), (-1.17, -1.08), (1.67, 1.84), .035, rot=(-.14, 0, 0), segments=2)
    box('interior', (x - w + .04, x + w - .04), (-1.70, -1.24), (.90, 1.03), .01)
c, ax = Vector((.48, -1.93, 1.36)), Vector((0, .55, .84)).normalized()
e1 = Vector((1, 0, 0))
e2 = ax.cross(e1)
strip('interior', [(c + (e1 * cos(t) + e2 * sin(t)) * .20, e1 * cos(t) + e2 * sin(t), ax) for t in lin(0, tau, 24)],
      [(.014 * cos(t), .014 * sin(t)) for t in lin(0, tau, 6)[:-1]], caps=False, angle=70)
for t in (.3, pi - .3, -pi / 2):
    tube('interior', [c, c + (e1 * cos(t) + e2 * sin(t)) * .2], .013, 6)
cyl('interior', .045, tuple(c - ax * .02), tuple(c + ax * .02), 12)
cyl('interior', .03, tuple(c), tuple(c - ax * .3), 8)

# ---------------------------------------------------------------- cargo box
BY0, BY1, BZ0, BZ1, BX = -.84, 3.36, 1.03, 3.02, 1.07
CR = .27
corner = [(BY0 + CR - CR * cos(t), BZ1 - CR + CR * sin(t)) for t in lin(0, pi / 2, 8)]
outline = lambda d: [(BY0 + d, BZ0)] + [(BY0 + CR - (CR - d) * cos(t), BZ1 - CR + (CR - d) * sin(t)) for t in lin(0, pi / 2, 8)] + [(BY1, BZ1 - d), (BY1, BZ0)]
prism('box_panel', outline(.012), 'x', -BX + .03, BX - .03, .002, angle=60)
prism('box_panel', outline(.05), 'x', BX - .035, BX - .018, .002, both=True)
# Curved metal cap over the front edge.
cap = [(BY0 + CR - (CR + .004) * cos(t), BZ1 - CR + (CR + .004) * sin(t)) for t in lin(-.0, pi / 2, 10)]
cap = [(BY0 - .004, BZ1 - CR - .05)] + cap + [(BY0 + CR + .06, BZ1 + .004)]
inner = [(y + .02, z - .02) for y, z in cap[::-1]]
prism('alu', cap + inner, 'x', -BX + .02, BX - .02, .002, angle=40)
# Edge extrusions: heavier dark posts at the front, a bright rail along the roof.
front = [((BX - .02, BY0, BZ0 - .05), (1, 0, 0), (0, -1, 0)), ((BX - .02, BY0, BZ1 - CR), (1, 0, 0), (0, -1, 0))]
bend = [((BX - .02, y, z), (1, 0, 0), (0, -cos(t), sin(t))) for (y, z), t in zip(corner, lin(0, pi / 2, 8))]
top = [((BX - .02, y, BZ1), (1, 0, 0), (0, 0, 1)) for y in (BY0 + CR, BY1 - .069)]
P_post = [(-.05, .014), (.012, .014), (.034, .006), (.044, -.014), (.044, -.105), (.022, -.112), (-.05, -.112)]
P_rail = [(-.05, .014), (.012, .014), (.034, .006), (.044, -.014), (.044, -.062), (.022, -.070), (-.05, -.070)]
strip('alu_dark', front, P_post, both=True, angle=50)
strip('alu_dark', bend, P_rail, both=True, angle=50)
strip('alu', top, P_rail, both=True, angle=50)
strip('alu_dark', [((BX - .02, BY1 + .0, z), (1, 0, 0), (0, 1, 0)) for z in (BZ0 - .05, BZ1 + .01)], P_rail, both=True, angle=50)
# Sill rails.
box('alu_dark', (BX - .05, BX + .026), (BY0 + .1, BY1 - .06), (BZ0 - .055, BZ0 + .012), .006, both=True)
box('alu', (BX - .05, BX + .016), (BY0 + .1, BY1 - .06), (BZ0 + .014, BZ0 + .052), .006, both=True)
box('alu_dark', (-BX + .03, BX - .03), (BY0 - .008, BY0 + .05), (BZ0 - .055, BZ0 + .06), .006)
# Bright clips on the front posts.
for z in (2.50, 1.62):
    box('chrome', (BX + .012, BX + .040), (BY0 - .002, BY0 + .062), (z - .13, z + .13), .012, both=True, segments=2)
    box('alu_dark', (BX + .03, BX + .046), (BY0 + .018, BY0 + .042), (z - .085, z + .085), .005, both=True)
# Rivets.
for y in (.42, 1.55, 2.62):
    for z in (2.68, 2.62, 2.15, 1.82, 1.60, 1.30, 1.24):
        cyl('alu', .011, (BX - .02, y, z), (BX - .011, y, z), 6, .004, both=True)
cyl('rubber', .052, (BX - .02, BY1 - .15, 1.18), (BX - .008, BY1 - .15, 1.18), 18, .004, both=True)
cyl('red', .042, (BX - .02, BY1 - .15, 1.18), (BX - .002, BY1 - .15, 1.18), 18, .005, both=True)
# Marker lamps on the front cap.
for x in (-.80, -.36, .36, .80):
    t = .72
    p = Vector((x, BY0 + CR - (CR + .008) * cos(t), BZ1 - CR + (CR + .008) * sin(t)))
    box('chrome', (x - .058, x + .058), (p.y - .009, p.y + .009), (p.z - .026, p.z + .026), .005, rot=(-t, 0, 0))
    box('amber', (x - .045, x + .045), (p.y - .018, p.y + .010), (p.z - .017, p.z + .017), .005, rot=(-t, 0, 0))

# Rear doors.
Y = BY1
box('alu_dark', (-BX + .02, BX - .02), (Y - .03, Y + .016), (BZ1 - .10, BZ1 + .012), .006)
box('alu_dark', (-BX + .02, BX - .02), (Y - .03, Y + .024), (BZ0 - .055, BZ0 + .035), .006)
box('box_panel', (.008, BX - .065), (Y - .02, Y + .012), (BZ0 + .045, BZ1 - .11), .005, both=True)
box('rubber', (-.02, .02), (Y - .01, Y + .008), (BZ0 + .045, BZ1 - .11), .002)
for x in (.10, .24):
    cyl('chrome', .013, (x, Y + .036, BZ0 - .01), (x, Y + .036, BZ1 - .05), 10, .003, both=True)
    for z in (BZ0 + .07, 1.45, 2.0, 2.5, BZ1 - .14):
        box('alu', (x - .035, x + .035), (Y + .008, Y + .052), (z - .017, z + .017), .005, both=True)
    for z in (BZ0 + .0, BZ1 - .06):
        box('alu_dark', (x - .03, x + .03), (Y + .012, Y + .055), (z - .02, z + .02), .005, both=True)
box('chrome', (.08, .47), (Y + .052, Y + .068), (1.352, 1.384), .006, both=True)
box('alu', (.40, .46), (Y + .01, Y + .07), (1.33, 1.41), .008, both=True)
for z in (1.22, 1.72, 2.22, 2.74):
    box('alu_dark', (BX - .20, BX - .01), (Y + .008, Y + .026), (z - .022, z + .022), .005, both=True)
    cyl('alu_dark', .014, (BX - .03, Y + .026, z - .045), (BX - .03, Y + .026, z + .045), 8, .003, both=True)
for x in (-.12, 0, .12):
    box('red', (x - .04, x + .04), (Y + .012, Y + .032), (BZ1 - .062, BZ1 - .026), .005)
for x in (.86,):
    box('red', (x - .04, x + .04), (Y + .012, Y + .032), (BZ1 - .062, BZ1 - .026), .005, both=True)
tube('chrome', [(BX - .10, Y + .012, 1.45), (BX - .10, Y + .06, 1.48), (BX - .10, Y + .06, 1.88), (BX - .10, Y + .012, 1.91)], .010, 7)

# ---------------------------------------------------------------- chassis
RAX = 1.86
FAX = ARCH_Y
box('chassis', (.34, .41), (-2.35, 3.17), (.66, .85), .008, both=True)
for y in (-2.2, -.7, .3, 1.1, 2.3, 3.2):
    box('chassis', (-.36, .36), (y - .04, y + .04), (.69, .82), .006)
box('chassis', (.33, .42), (BY0 + .02, 3.17), (.855, .93), .006, both=True)
for y in lin(BY0 + .12, BY1 - .1, 8):
    box('chassis', (-1.03, 1.03), (y - .03, y + .03), (.925, .985), .005)
# Side guards between the axles.
for z in (.60, .74, .88):
    box('chassis', (.985, 1.015), (-.80, 1.22), (z - .024, z + .024), .006, both=True)
for y in (-.70, .18, 1.10):
    box('chassis', (.955, .988), (y - .025, y + .025), (.57, .985), .005, both=True)
# Fuel tank, battery box, air tank, exhaust.
box('alu', (.46, .86), (-.52, .30), (.47, .82), .05, segments=3)
for y in (-.36, .14):
    box('chassis', (.445, .872), (y - .02, y + .02), (.458, .835), .05, segments=3)
cyl('chrome', .04, (.80, -.12, .80), (.80, -.12, .86), 12)
box('chassis', (-.86, -.48), (-.55, -.05), (.50, .84), .02)
box('plastic', (-.88, -.46), (-.57, -.03), (.78, .86), .015)
cyl('chassis', .115, (-.66, .10, .68), (-.66, .85, .68), 16, .03)
cyl('alu_dark', .10, (.60, .48, .60), (.60, 1.12, .60), 16, .03)
tube('alu_dark', [(.30, -1.3, .60), (.42, -.6, .55), (.44, .3, .56), (.60, .50, .60)], .032, 8)
tube('alu_dark', [(.60, 1.1, .60), (.56, 1.35, .72), (.50, 1.86, .90), (.52, 2.35, .72), (.62, 2.75, .62), (.80, 2.95, .58)], .030, 8)
# Engine and gearbox seen from below, driveshaft, axles, springs.
box('chassis', (-.28, .28), (-2.15, -1.25), (.52, .90), .05)
box('chassis', (-.15, .15), (-1.25, -.65), (.50, .78), .05)
cyl('chassis', .045, (0, -.65, .60), (0, RAX - .2, .46), 10)
cyl('chassis', .055, (-.72, FAX, .40), (.72, FAX, .40), 10)
cyl('chassis', .075, (-.60, RAX, .40), (.60, RAX, .40), 12)
revolve('chassis', [(0, -.20), (.09, -.18), (.17, -.08), (.18, .02), (.13, .13), (0, .17)], (0, RAX, .40), 'y', 14, angle=50)
for ay, hl in ((FAX, .56), (RAX, .66)):
    for k in range(4):
        q = hl * (1 - k * .2)
        path = [((.375, ay + q * t, .475 - k * .022 + .13 * (q * t / hl) ** 2), (1, 0, 0), (0, 0, 1)) for t in lin(-1, 1, 8)]
        strip('chassis', path, [(-.035, -.009), (.035, -.009), (.035, .009), (-.035, .009)], both=True)
    box('chassis', (.33, .42), (ay - .06, ay + .06), (.38, .50), .01, both=True)
    cyl('chassis', .03, (.44, ay + .08, .42), (.46, ay + .2, .84), 8, both=True)
# Rear fenders and mud flaps.
FR = .485
path = [((0, RAX + FR * cos(t), .40 + FR * sin(t)), (1, 0, 0), (0, cos(t), sin(t))) for t in lin(.12, pi - .12, 16)]
strip('alu_dark', path, [(.55, .0), (1.0, .0), (1.03, -.02), (1.045, -.02), (1.045, .015), (1.01, .035), (.55, .02)], both=True, angle=50)
box('rubber', (.56, 1.02), (RAX + FR + .005, RAX + FR + .02), (.20, .56), .004, both=True)
for y in (RAX - .40, RAX + .40):
    box('chassis', (.36, .60), (y - .02, y + .02), (.70, .74), .004, both=True)
# Rear light bar, plate and under-run bar.
box('chassis', (-1.0, 1.0), (3.16, 3.24), (.70, .86), .008)
for x0, x1, m in ((.60, .70, 'white_lens'), (.70, .82, 'red'), (.82, .95, 'orange')):
    box(m, (x0 + .003, x1 - .003), (3.235, 3.285), (.725, .835), .008, both=True)
box('rubber', (.585, .965), (3.23, 3.262), (.71, .85), .006, both=True)
number_plate(-.25, 3.252, .78, 1)
box('chassis', (-.98, .98), (3.20, 3.28), (.42, .52), .010)
for x in (.42,):
    box('chassis', (x - .035, x + .035), (3.17, 3.22), (.44, .72), .006, both=True)
for x in (.98,):
    box('rubber', (x - .035, x + .03), (3.24, 3.32), (.89, .985), .01, both=True)

# ---------------------------------------------------------------- wheels
TYRE = [(.225, .080), (.236, .092), (.262, .100), (.315, .106), (.355, .102), (.380, .092)]
TREAD = [(.380, .092), (.394, .078), (.401, .055), (.403, .0), (.401, -.055), (.394, -.078), (.380, -.092)]


def tyre(ox, seg=40):
    cum_ = [0]
    for a, b in zip(TYRE, TYRE[1:]):
        cum_.append(cum_[-1] + math.dist(a, b))
    v = [c / cum_[-1] for c in cum_]
    revolve('sidewall', [(r, o + ox) for r, o in TYRE], (0, 0, 0), 'x', seg, -1, (-2, v), angle=70)
    revolve('sidewall', [(r, ox - o) for r, o in TYRE], (0, 0, 0), 'x', seg, 1, (2, v), angle=70)
    revolve('tread', [(r, o + ox) for r, o in TREAD], (0, 0, 0), 'x', seg, -1, (16, [0, .13, .27, .5, .73, .87, 1]), angle=70)


def disc(prof_, slots, ro, rh):
    """Pressed-steel wheel centre with slots cut through a revolved profile."""
    f = spline(prof_)
    S = lambda u, r: (f(r), r * cos(-u), r * sin(-u))
    holes = []
    n, rm, dr, da = slots
    for i in range(n):
        c_ = (i + .5) * tau / n
        holes.append(('rubber', [(c_ + da * cos(t), rm + dr * sin(t)) for t in lin(0, tau, 14)[:-1]], -.018))
    skin('disc', S, holes, lin(0, tau, 32), lin(rh, ro, 6), 'rim', wall='rim', both=False)


def nuts(n, r, x, h, s=.013):
    for i in range(n):
        t = tau * i / n
        cyl('chrome', s, (x, r * cos(t), r * sin(t)), (x + h, r * cos(t), r * sin(t)), 6, .003)


GROUP[0] = 'WheelFront'
tyre(0)
revolve('rim', [(.222, .060), (.236, .092), (.232, .099), (.224, .098), (.212, .078), (.204, .048), (.198, .040)], (0, 0, 0), 'x', 40, 1, angle=70)
disc([(.05, .098), (.09, .096), (.115, .088), (.15, .066), (.20, .040)], (8, .163, .016, .20), .20, .06)
revolve('rim', [(.105, .088), (.100, .104), (.088, .108), (.062, .108), (.060, .100)], (0, 0, 0), 'x', 24, 1, angle=40)
revolve('alu_dark', [(.062, .100), (.058, .128), (.046, .138), (0, .141)], (0, 0, 0), 'x', 20, 1, angle=40)
nuts(6, .083, .104, .020)
revolve('chassis', [(0, -.07), (.19, -.07), (.21, -.05), (.23, -.05)], (0, 0, 0), 'x', 24, 1)

GROUP[0] = 'WheelRear'
tyre(.12)
tyre(-.12)
revolve('rim', [(.222, .180), (.236, .212), (.232, .219), (.224, .218), (.213, .198), (.206, .150), (.200, .070), (.190, .050)], (0, 0, 0), 'x', 40, 1, angle=60)
disc([(.05, .074), (.10, .074), (.125, .070), (.16, .056), (.195, .050)], (6, .155, .017, .24), .195, .06)
revolve('alu_dark', [(.080, .070), (.076, .135), (.066, .150), (.030, .155), (0, .155)], (0, 0, 0), 'x', 20, 1, angle=40)
nuts(6, .102, .072, .022, .014)
revolve('rubber', [(.226, .04), (.226, -.04)], (0, 0, 0), 'x', 24, -1)
revolve('chassis', [(0, -.18), (.19, -.18), (.21, -.17), (.23, -.17)], (0, 0, 0), 'x', 24, 1)

# ---------------------------------------------------------------- join by group
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
JOINED = {}
for name, obs in PARTS.items():
    news = []
    for ob in obs:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        me.transform(ob.matrix_world)
        nb = bpy.data.objects.new(ob.name, me)
        news.append(nb)
    for ob in obs:
        bpy.data.objects.remove(ob)
    for nb in news:
        bpy.context.scene.collection.objects.link(nb)
        nb.select_set(True)
    bpy.context.view_layer.objects.active = news[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    bpy.ops.object.select_all(action='DESELECT')
    JOINED[name] = ob
    ob.data.calc_loop_triangles()
    print('TRIS', name, len(ob.data.loop_triangles))
body = JOINED['Body']

# Glass is its own object so it can sort and be excluded from the bake.
bpy.context.view_layer.objects.active = body
body.select_set(True)
gi = body.data.materials.find('glass')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
body.active_material_index = gi
bpy.ops.object.material_slot_select()
bpy.ops.mesh.separate(type='SELECTED')
bpy.ops.object.mode_set(mode='OBJECT')
glass_ob = next(o for o in bpy.context.selected_objects if o is not body)
glass_ob.name = glass_ob.data.name = 'Glass'
for o in (glass_ob, body):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.material_slot_remove_unused()

# ---------------------------------------------------------------- ambient occlusion
baked = [body, JOINED['WheelFront'], JOINED['WheelRear']]
if not args.no_bake:
    sc = bpy.context.scene
    # Unwrap each object alone, then give it its own area of one shared atlas.
    AREAS = {'Body': (0, 0, 1, .82), 'WheelFront': (0, .825, .497, .175), 'WheelRear': (.503, .825, .497, .175)}
    for o in baked:
        bpy.ops.object.select_all(action='DESELECT')
        layer = o.data.uv_layers.new(name='AO')
        o.data.uv_layers.active = layer
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.0012, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode='OBJECT')
        x, y, w, h = AREAS[o.name]
        for d in o.data.uv_layers['AO'].data:
            d.uv = (x + d.uv[0] * w, y + d.uv[1] * h)
    for o in baked:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    img = bpy.data.images.new('ao', 2048, 2048)
    for m in {s.material for o in baked for s in o.material_slots}:
        nd = m.node_tree.nodes.new('ShaderNodeTexImage')
        nd.image = img
        nd.name = 'AO_TARGET'
        m.node_tree.nodes.active = nd
    # Put wheels in place for the bake so arches darken them, and hide the glass.
    glass_ob.hide_render = True
    JOINED['WheelFront'].location = (.835, FAX, .40)
    JOINED['WheelRear'].location = (.79, RAX, .40)
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 40
    sc.world = bpy.data.worlds.new('w')
    sc.world.light_settings.distance = .7
    sc.render.bake.margin = 3
    bpy.ops.object.bake(type='AO')
    img.filepath_raw = T('ao.png')
    img.file_format = 'PNG'
    img.save()
    glass_ob.hide_render = False
    for m in bpy.data.materials:
        nd = m.node_tree.nodes.get('AO_TARGET')
        if nd:
            m.node_tree.nodes.remove(nd)
    for o in baked:
        o.data.uv_layers.active_index = 0
        o.location = (0, 0, 0)

# ---------------------------------------------------------------- scene graph
truck = bpy.data.objects.new('Truck', None)
bpy.context.scene.collection.objects.link(truck)
body.parent = glass_ob.parent = truck
for name, src, x, y, mirrored in (
        ('Wheel_FL', 'WheelFront', .835, FAX, False), ('Wheel_FR', 'WheelFront', -.835, FAX, True),
        ('Wheel_RL', 'WheelRear', .79, RAX, False), ('Wheel_RR', 'WheelRear', -.79, RAX, True)):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = (x, y, .403)
    e.parent = truck
    w = bpy.data.objects.new(name + '_mesh', JOINED[src].data)
    bpy.context.scene.collection.objects.link(w)
    w.parent = e
    if mirrored:
        w.rotation_euler = (0, 0, pi)
for n in ('WheelFront', 'WheelRear'):
    bpy.data.objects.remove(JOINED[n])

bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'truck_raw.glb'), export_apply=True, export_yup=True,
                          export_cameras=False, export_lights=False, export_animations=False, export_tangents=False)

if args.preview:
    sc = bpy.context.scene
    W = bpy.data.worlds.new('studio')
    sc.world = W
    W.use_nodes = True
    next(n for n in W.node_tree.nodes if n.type == 'BACKGROUND').inputs[0].default_value = (.05, .055, .06, 1)

    def area(loc, target, size, power, sy):
        l = bpy.data.lights.new('a', 'AREA')
        l.shape, l.size, l.size_y, l.energy = 'RECTANGLE', size, sy, power
        o = bpy.data.objects.new('a', l)
        sc.collection.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        o.visible_camera = False
    area((-3, -9, 6), (0, -1, 1.2), 5, 700, 3)
    area((8, -1, 5), (0, 1, 1.5), 7, 600, 3)
    area((0, 9, 5), (0, 3, 1.5), 5, 600, 3)
    area((0, 1, 8), (0, 1, 0), 6, 350, 8)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=60)
    me = bpy.data.meshes.new('floor')
    bm.to_mesh(me)
    me.materials.append(mat('floor', (.02, .02, .021), 0, .6))
    sc.collection.objects.link(bpy.data.objects.new('floor', me))
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 40
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1400, 800
    sc.view_settings.view_transform = 'AgX'
    VIEWS = {'hero': ((3.6, -8.6, 2.1), (.25, -.5, 1.42), 44), 'side': ((13, .3, 1.6), (0, .3, 1.5), 60),
             'rear': ((4.6, 9.2, 2.2), (0, 1.2, 1.4), 45), 'front': ((0, -11, 1.5), (0, 0, 1.45), 70),
             'low': ((3.2, -6.0, .55), (.2, -1, 1.1), 40), 'wheel': ((3.0, -3.4, 1.0), (.9, -1.7, .75), 50),
             'face': ((1.6, -5.2, 1.35), (.25, -2.4, 1.1), 50)}
    for v in args.views.split(','):
        loc, tgt, lens = VIEWS[v]
        cam.location, cam.data.lens = loc, lens
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = os.path.join(OUT, v + '.png')
        bpy.ops.render.render(write_still=True)
