"""Builds the dragon. Usage: python build.py --out build [--tex 4096] [--draft]"""
import argparse
import io
import json
import os
import struct
import time
import numpy as np
from PIL import Image
import trimesh
import shape as S
import skin as K
from shape import norm, smoothstep

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='build')
ap.add_argument('--tex', type=int, default=4096)
ap.add_argument('--draft', action='store_true', help='vertex colours only, no texture')
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:6.1f}s', *a, flush=True)

BONES = {'Root': (0, 1.4, S.GROUND), 'Neck': (0, .62, -1.55), 'Head': (0, .38, -.72)}
PARENT = {'Root': None, 'Neck': 'Root', 'Head': 'Neck'}
MIRROR = np.array([-1, 1, 1])
for name, at, parent in (('Ear', (.90, .18, .14), 'Head'), ('Wing', S.ARM[0], 'Root'), ('Hand', S.ARM[2], 'Wing')):
    for side in 'LR':
        BONES[f'{name}_{side}'] = tuple(np.array(at) * (MIRROR if side == 'R' else 1))
        PARENT[f'{name}_{side}'] = parent + (f'_{side}' if parent == 'Wing' else '')
for i in range(S.TAIL_N):
    y = S.TAIL_Y + i * S.TAIL_STEP
    BONES[f'Tail_{i + 1}'] = (0, y, S.tail_z(y))
    PARENT[f'Tail_{i + 1}'] = f'Tail_{i}' if i else 'Root'
NAMES = list(BONES)
IX = {b: i for i, b in enumerate(NAMES)}
# The tail is modelled straight back and curls round the dragon's left side. Headings in degrees
CURL = [35, 70, 100, 125, 145, 162, 173, 181, 189, 197]


def merge(parts):
    k, F = 0, []
    for m in parts:
        F.append(m['F'] + k)
        k += len(m['V'])
    out = {n: np.concatenate([m[n] for m in parts]) for n in ('V', 'N', 'kind', 'a', 'anchor')}
    out['F'] = np.concatenate(F)
    return out


body = S.body(step=.020 if A.draft else .0115, keep=1 if A.draft else .16)
say('body', len(body['F']))
skin = K.Skin(body)
say('scales', skin.sc.n)
M = merge([body, S.horn(), *S.horn_collar(), S.ear(), *S.spikes(), *S.wing(), *S.tail_fin(), *S.claws()])
L = S.lid()
nskin = len(M['F'])
M = merge([M, L])
fkind = M['kind'][M['F'][:, 0]]
say('half model', len(M['F']), 'triangles')


def relief(p, a, kind, paint=False):
    H = np.zeros(len(p), np.float32)
    C, R = np.zeros((len(p), 3), np.float32), np.zeros(len(p), np.float32)
    for k in range(6):
        i = np.where(kind == k)[0]
        for j in range(0, len(i), 500000):
            q = i[j:j + 500000]
            r = skin(k, p[q].astype(float), a[q].astype(float), paint)
            if paint:
                H[q], C[q], R[q] = r
            else:
                H[q] = r
    return (H, C, R) if paint else H


# ---------------------------------------------------------------- occlusion
def occlusion(V, N, rays=48 if A.draft else 160):
    full = [M['V'][:], M['V'] * [-1, 1, 1]]
    F1 = M['F'][:nskin]
    ev, ef, _, _ = S.eyeball()
    c, s = np.cos(S.EYE_YAW), np.sin(S.EYE_YAW)
    ev = ev @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    n = len(M['V'])
    e1 = ev * .985 + S.EYE
    tm = trimesh.Trimesh(np.concatenate([*full, e1, e1 * [-1, 1, 1]]), np.concatenate([F1, F1[:, ::-1] + n, ef + 2 * n, ef[:, ::-1] + 2 * n + len(ev)]), process=False)
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    rt = RayMeshIntersector(tm)
    g = np.pi * (3 - 5 ** .5)
    i = np.arange(rays)
    z = np.sqrt(1 - (i + .5) / rays)          # cosine weighted
    loc = np.stack([np.sqrt(1 - z * z) * np.cos(g * i), np.sqrt(1 - z * z) * np.sin(g * i), z], 1)
    T = norm(np.cross(N, np.where(np.abs(N[:, 2:3]) < .9, [[0., 0, 1]], [[1., 0, 0]])))
    B = np.cross(N, T)
    ao = np.empty(len(V))
    for j in range(0, len(V), 20000):
        q = slice(j, j + 20000)
        d = loc[None, :, :1] * T[q, None] + loc[None, :, 1:2] * B[q, None] + loc[None, :, 2:] * N[q, None]
        o = np.repeat((V[q] + N[q] * .006)[:, None], rays, 1)
        h = rt.intersects_first(o.reshape(-1, 3), d.reshape(-1, 3)).reshape(-1, rays)
        ao[q] = 1 - (h >= 0).mean(1)
    return ao


ao = occlusion(M['V'], M['N'])
isl = M['kind'] == S.LID
ao[isl] = .85
say('occlusion')
h, vc, _ = relief(M['V'], M['a'], M['kind'], True)
# Geometry follows a softened relief; the normal map carries the crisp edges
from scipy.sparse import coo_matrix
_e = np.concatenate([M['F'][:, [0, 1]], M['F'][:, [1, 2]], M['F'][:, [2, 0]]])
_g = coo_matrix((np.ones(len(_e)), (_e[:, 0], _e[:, 1])), shape=(len(M['V']),) * 2).tocsr()
_g = _g + _g.T
_d = np.maximum(np.asarray(_g.sum(1)).ravel(), 1)
for _ in range(3):
    h = .4 * h + .6 * (_g @ h) / _d
W = M['V'] + M['N'] * (h - .004)[:, None] * (M['kind'] == S.BODY)[:, None]
W[M['V'][:, 0] == 0, 0] = 0
if A.draft:      # no normal map: let the vertices carry the full relief
    W = M['V'] + M['N'] * relief(M['V'], M['a'], M['kind'])[:, None]
    W[M['V'][:, 0] == 0, 0] = 0
    _n = np.array(trimesh.Trimesh(W, M['F'], process=False).vertex_normals)
    _b = M['kind'] == S.BODY
    _n[M['V'][:, 0] == 0, 0] = 0
    M['N'][_b] = norm(_n)[_b]
isb = M['kind'] == S.BODY


# ---------------------------------------------------------------- texture atlas
def bake(n):
    import xatlas
    F = M['F']
    at = xatlas.Atlas()
    c = M['V'][F].mean(1)
    face = (K.head_mask(c) > .5) & (c[:, 1] < 1.3) | (fkind == S.HORN) | (fkind == S.EAR)
    head = face | (fkind == S.SPIKE) & (c[:, 2] > -.9) & (c[:, 0] < 1.2) & (c[:, 1] < 1.2)
    lid = fkind == S.LID
    low = ~head & ((fkind == S.WING) | (c[:, 1] > 2.2))
    groups = [(np.where(head & ~lid)[0], 1.5), (np.where(~head & ~low & ~lid)[0], .95), (np.where(low & ~lid)[0], .72), (np.where(lid)[0], .7)]
    maps = []
    for idx, sc in groups:
        u, inv = np.unique(F[idx], return_inverse=True)
        at.add_mesh((M['V'][u] * sc).astype(np.float32), inv.reshape(-1, 3).astype(np.uint32), M['N'][u].astype(np.float32))
        maps.append(u)
    co = xatlas.ChartOptions()
    co.max_iterations = 1
    co.max_cost = 8.0
    co.normal_deviation_weight = .8
    po = xatlas.PackOptions()
    po.resolution = n
    po.padding = max(3, n // 800)
    po.bilinear = True
    at.generate(co, po)
    np.savez(os.path.join(A.out, 'atlas.npz'), V=M['V'], F=F, at=np.array([at.width, at.height]), **{f'm{g}': maps[g][at[g][0]] for g in range(4)}, **{f'f{g}': at[g][1] for g in range(4)}, **{f'u{g}': at[g][2] for g in range(4)})
    say('atlas', at.width, at.height, 'charts', at.chart_count, 'fill', at.utilization)
    vm, uv, fo, k = [], [], [], 0
    for g, u in enumerate(maps):
        m, f, t = at[g]
        vm.append(u[m])
        fo.append(f.astype(int) + k)
        uv.append(t)
        k += len(m)
    size = max(at.width, at.height)
    vm, uv, fo = np.concatenate(vm), np.concatenate(uv), np.concatenate(fo)
    uv = uv * [at.width / size, at.height / size]
    return vm, uv, fo, np.repeat([False, False, False, True], [len(g[0]) for g in groups])


from numba import njit


@njit(cache=True)
def raster(uv, F, n):
    """Triangle id and barycentrics for every texel, conservative by a hair."""
    tid = np.full((n, n), -1, np.int32)
    bc = np.zeros((n, n, 2), np.float32)
    for f in range(len(F)):
        x0, y0 = uv[F[f, 0]] * n - .5
        x1, y1 = uv[F[f, 1]] * n - .5
        x2, y2 = uv[F[f, 2]] * n - .5
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-12:
            continue
        for y in range(max(int(np.ceil(min(y0, y1, y2) - .02)), 0), min(int(max(y0, y1, y2) + .02), n - 1) + 1):
            for x in range(max(int(np.ceil(min(x0, x1, x2) - .02)), 0), min(int(max(x0, x1, x2) + .02), n - 1) + 1):
                b = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d
                c = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d
                if b >= -1e-3 and c >= -1e-3 and b + c <= 1.001:
                    tid[y, x] = f
                    bc[y, x, 0] = b
                    bc[y, x, 1] = c
    return tid, bc


def fill(img, mask):
    from scipy.ndimage import distance_transform_edt
    i = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[i[0], i[1]]


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def png(a, name):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
    im.save(os.path.join(A.out, name), compress_level=1)
    return name


if A.draft:
    vm, uv, fo = np.arange(len(M['V'])), np.zeros((len(M['V']), 2)), M['F']
    fl = np.arange(len(fo)) >= nskin
    vcol = np.clip(vc * (.25 + .75 * ao[:, None]), 0, 1)
else:
    n = A.tex
    vm, uv, fo, fl = bake(n)
    tid, bc = raster(uv, fo, n)
    mask = tid >= 0
    say('raster', mask.mean())
    t, b = tid[mask], bc[mask]
    w = np.stack([1 - b[:, 0] - b[:, 1], b[:, 0], b[:, 1]], 1).astype(np.float32)
    tri = vm[fo[t]]
    blend = lambda X: np.einsum('ij,ijk->ik', w, X[tri]).astype(np.float32)
    P, Nn, at = blend(M['V']), norm(blend(M['N'])), blend(M['a'])
    kd = M['kind'][tri[:, 0]]
    ib = kd == S.BODY
    # The flat triangles cut corners: put body texels back on the smooth form
    for j in range(0, len(P), 1000000):
        q = np.arange(j, min(j + 1000000, len(P)))[ib[j:j + 1000000]]
        P[q] -= Nn[q] * np.clip(S.sdf(P[q]), -.02, .02)[:, None]
    say('points', len(P))
    H, C, R = relief(P, at, kd, True)
    say('paint')
    # Tangent frame of the UV map. glTF's green channel points up the image, against V
    e1, e2 = M['V'][vm[fo[:, 1]]] - M['V'][vm[fo[:, 0]]], M['V'][vm[fo[:, 2]]] - M['V'][vm[fo[:, 0]]]
    d1, d2 = uv[fo[:, 1]] - uv[fo[:, 0]], uv[fo[:, 2]] - uv[fo[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]
    Tu = ((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det).astype(np.float32)[t]
    Tv = ((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det).astype(np.float32)[t]
    Tu, Tv = norm(Tu - Nn * np.sum(Tu * Nn, 1, keepdims=True)), norm(Tv - Nn * np.sum(Tv * Nn, 1, keepdims=True))
    eps = .0014
    # attributes also vary across the surface for swept parts
    a1, a2 = M['a'][vm[fo[:, 1]]] - M['a'][vm[fo[:, 0]]], M['a'][vm[fo[:, 2]]] - M['a'][vm[fo[:, 0]]]
    lu = np.linalg.norm((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det, axis=1, keepdims=True)
    lv = np.linalg.norm((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det, axis=1, keepdims=True)
    Au = ((a1 * d2[:, 1:2] - a2 * d1[:, 1:2]) / det / np.maximum(lu, 1e-9)).astype(np.float32)
    Av = ((a2 * d1[:, 0:1] - a1 * d2[:, 0:1]) / det / np.maximum(lv, 1e-9)).astype(np.float32)
    gu = (relief(P + Tu * eps, at + Au[t] * eps, kd) - H) / eps
    gv = (relief(P + Tv * eps, at + Av[t] * eps, kd) - H) / eps
    say('slopes')
    g = np.hypot(gu, gv)
    k = 1 / np.sqrt(1 + (g / 1.6) ** 2)       # tame the steepest walls
    nm = norm(np.stack([-gu * k, gv * k, np.ones(len(gu), np.float32)], 1))
    img = np.zeros((n, n, 3), np.float32)
    img[mask] = nm * .5 + .5
    png(fill(img, mask), 'normal.png')
    # Shade the paint a little with the occlusion, as the brushwork does
    aot = blend(ao[:, None])[:, 0]
    warm = np.array([.62, .40, .34])
    C = C * (warm + (1 - warm) * smoothstep(.05, .75, aot)[:, None])
    img[mask] = to_srgb(C)
    png(fill(img, mask), 'color.png')
    img[mask] = np.stack([np.clip(aot * 1.12, 0, 1), np.clip(R, .2, 1), np.zeros(len(R))], 1)
    small = fill(img, mask).reshape(n // 2, 2, n // 2, 2, 3).mean((1, 3))
    png(small, 'orm.png')
    say('textures')
png(to_srgb(K.iris(1024)), 'iris.png')

# ---------------------------------------------------------------- weights and mirroring


def weights(p, kind, a):
    w = np.zeros((len(p), len(NAMES)))
    s = (p[:, 2] + 1.15) - .35 * (p[:, 1] - .55)
    head = smoothstep(-.32, .30, s)
    neck = smoothstep(-1.95, -1.15, p[:, 2]) * (1 - head)
    # Tail: each point is shared by the two nearest bones
    c = np.clip((p[:, 1] - S.TAIL_Y) / S.TAIL_STEP + .5, 0, S.TAIL_N - 1e-6)
    i = c.astype(int)
    f = smoothstep(0, 1, c - i)
    # Wing: the upper arm follows Wing, everything past the wrist follows Hand
    d, t = S.arm_param(p)
    on = smoothstep(.34, .22, d) * smoothstep(.12, .60, t)
    hand = smoothstep(1.80, 2.0, t)
    m = kind == S.WING
    on = np.where(m & (p[:, 1] < 3), 1., on)
    hand = np.where(m & (p[:, 1] < 3), 1 - smoothstep(2, 3, a[:, 2] % 10), hand)
    w[:, IX['Head']], w[:, IX['Neck']] = head * (1 - on), neck * (1 - on)
    w[:, IX['Wing_L']], w[:, IX['Hand_L']] = on * (1 - hand), on * hand
    first = np.array([IX['Root']] + [IX[f'Tail_{k + 1}'] for k in range(S.TAIL_N)])
    rest = 1 - w.sum(1)
    r = np.arange(len(p))
    w[r, first[i]] += rest * (1 - f)
    w[r, first[i + 1]] += rest * f
    return w


def ship(vsel, faces, uvs, mirror, lid=False):
    """Vertices of one half, or both halves joined on the centre line."""
    P, N = W[vsel], M['N'][vsel]
    wt = weights(M['anchor'][vsel], M['kind'][vsel], M['a'][vsel])
    e = M['kind'][vsel] == S.EAR
    wt[e] = 0
    k = np.clip(M['a'][vsel[e]][:, 0] * 2.2, 0, 1)
    wt[e, IX['Head']], wt[e, IX['Ear_L']] = 1 - k, k
    wr = wt[:, [IX[b[:-1] + 'R'] if b.endswith('_L') else IX[b[:-1] + 'L'] if b.endswith('_R') else i for i, b in enumerate(NAMES)]]
    n = len(vsel)
    mid = P[:, 0] == 0
    ids = np.where(mid, np.arange(n), 0)
    off = np.where(~mid)[0]
    ids[off] = n + np.arange(len(off))
    X = np.array([-1, 1, 1])
    Vv, Nn_ = np.concatenate([P, P[off] * X]), np.concatenate([N, N[off] * X])
    return Vv, Nn_, np.concatenate([uvs, uvs[off]]), np.concatenate([wt, wr[off]]), np.concatenate([faces, ids[faces][:, ::-1]]), np.r_[np.arange(n), off]


def sub(sel):
    f = fo[sel]
    u, inv = np.unique(f, return_inverse=True)
    return u, inv.reshape(-1, 3)


# glTF: Y up, facing +Z
Y = lambda v: np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)
buf = bytearray()
J = dict(asset=dict(version='2.0', generator='little dragon build.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[],
         accessors=[], bufferViews=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], skins=[])


def view(b):
    while len(buf) % 4:
        buf.append(0)
    J['bufferViews'].append(dict(buffer=0, byteOffset=len(buf), byteLength=len(b)))
    buf.extend(b)
    return len(J['bufferViews']) - 1


def acc(a, typ, comp, mm=False, **kw):
    d = dict(bufferView=view(a.tobytes()), componentType=comp, count=len(a) if typ != 'SCALAR' else a.size, type=typ, **kw)
    if mm:
        d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
    J['accessors'].append(d)
    return len(J['accessors']) - 1


f32 = lambda a: np.ascontiguousarray(a, dtype='<f4')


def add_mesh(name, V, N, uv, F, mat, wt=None, col=None):
    at = dict(POSITION=acc(f32(Y(V)), 'VEC3', 5126, True), NORMAL=acc(f32(Y(norm(N))), 'VEC3', 5126), TEXCOORD_0=acc(f32(uv), 'VEC2', 5126))
    if wt is not None:
        o = np.argsort(-wt, 1)[:, :4]
        w = np.take_along_axis(wt, o, 1)
        w = w / w.sum(1, keepdims=True)
        o[w == 0] = 0
        at['JOINTS_0'] = acc(o.astype(np.uint8), 'VEC4', 5121)
        at['WEIGHTS_0'] = acc(f32(w), 'VEC4', 5126)
    if col is not None:
        at['COLOR_0'] = acc(f32(col), 'VEC3', 5126)
    J['meshes'].append(dict(name=name, primitives=[dict(attributes=at, indices=acc(F.astype('<u4').ravel(), 'SCALAR', 5125), material=mat)]))
    return len(J['meshes']) - 1


def tex(name):
    b = open(os.path.join(A.out, name), 'rb').read()
    J['images'].append(dict(name=name[:-4], mimeType='image/png', bufferView=view(b)))
    J['textures'].append(dict(source=len(J['images']) - 1, sampler=0))
    return len(J['textures']) - 1


def node(name, parent=None, **kw):
    J['nodes'].append(dict(name=name, **kw))
    i = len(J['nodes']) - 1
    if parent is None:
        J['scenes'][0]['nodes'].append(i)
    else:
        J['nodes'][parent].setdefault('children', []).append(i)
    return i


pbr = dict(metallicFactor=0, roughnessFactor=1 if not A.draft else .6)
m = dict(name='dragon', pbrMetallicRoughness=pbr)
if not A.draft:
    pbr['baseColorTexture'] = dict(index=tex('color.png'))
    o = tex('orm.png')
    pbr['metallicRoughnessTexture'] = dict(index=o)
    pbr['metallicFactor'] = 0
    m['occlusionTexture'] = dict(index=o)
    m['normalTexture'] = dict(index=tex('normal.png'))
J['materials'] += [m, dict(name='eye', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.32, baseColorTexture=dict(index=tex('iris.png'))),
                           extensions=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1, clearcoatRoughnessFactor=.03))),
                   dict(name='glint', pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=1), emissiveFactor=[1, 1, 1],
                        extensions=dict(KHR_materials_unlit={}))]
J['extensionsUsed'] = ['KHR_materials_clearcoat', 'KHR_materials_unlit']

root = node('Dragon')
bone = {}
yy = lambda p: Y(np.array(p, float))
for b in NAMES:
    pa = PARENT[b]
    o = yy(BONES[b]) - (yy(BONES[pa]) if pa else 0)
    turn = {}
    if b.startswith('Tail_'):
        i = int(b[5:]) - 1
        h = -np.radians(CURL[i] - (CURL[i - 1] if i else 0)) / 2
        turn = dict(rotation=[0, float(np.sin(h)), 0, float(np.cos(h))])
    bone[b] = node(b, bone[pa] if pa else root, translation=o.tolist(), **turn)
u, f = sub(~fl)
Vv, Nn_, UV, wt, FF, src = ship(vm[u], f, uv[u], True)
me = add_mesh('Dragon_Skin', Vv, Nn_, UV, FF, 0, wt, vcol[vm[u]][src] if A.draft else None)
ib = np.tile(np.eye(4, dtype='<f4'), (len(NAMES), 1, 1))
for i, b in enumerate(NAMES):
    ib[i, 3, :3] = -yy(BONES[b])
J['skins'].append(dict(joints=[bone[b] for b in NAMES], skeleton=bone['Root'], inverseBindMatrices=acc(ib.reshape(-1, 16), 'MAT4', 5126)))
node('Dragon_Skin', root, mesh=me, skin=0)

ev, ef, en, euv = S.eyeball()
eye = add_mesh('Eye', ev, en, euv, ef, 1)


def disc(c, r, squash=1., n=24):
    """Painted catchlight just above the cornea."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = norm(np.array(c, float))
    r1 = norm(np.cross([0, 0, 1.], c))
    r2 = np.cross(c, r1)
    p = np.concatenate([[c], c + (np.cos(t)[:, None] * r1 + np.sin(t)[:, None] * r2 * squash) * r])
    p = norm(p) * (S.EYE_R * 1.035 + .003)
    F = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
    if np.cross(p[1] - p[0], p[2] - p[0]) @ c < 0:
        F = F[:, ::-1]
    return p, F, np.tile(c, (len(p), 1))


gl = [disc((.19, -1, .23), .070, .85), disc((-.17, -1, .27), .030)]
gv, gf, k = [], [], 0
for p, F, _ in gl:
    gv.append(p)
    gf.append(F + k)
    k += len(p)
gv = np.concatenate(gv)
glint = add_mesh('Glint', gv, norm(gv), np.zeros((len(gv), 2)), np.concatenate(gf), 2)
u, f = sub(fl)
q = vm[u]
for side, sg in (('L', 1), ('R', -1)):
    X = np.array([sg, 1, 1])
    e = yy(S.EYE * X) - yy(BONES['Head'])
    a = S.EYE_YAW * sg / 2
    sock = node('Socket_' + side, bone['Head'], translation=e.tolist(), rotation=[0, float(np.sin(a)), 0, float(np.cos(a))])
    v = -sg * .015         # eyes converge a little
    # Meshes hang under plain pivots: quantizing the geometry moves mesh nodes, not pivots
    ep = node('Eye_' + side, sock, rotation=[0, float(np.sin(v)), 0, float(np.cos(v))])
    node('Eyeball_' + side, ep, mesh=eye)
    node('Glint_' + side, sock, mesh=glint)
    # Lid geometry in socket space, so a turn about X closes it
    c, s = np.cos(S.EYE_YAW), np.sin(S.EYE_YAW)
    Rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    lv, ln = (M['V'][q] - S.EYE) @ Rz.T, M['N'][q] @ Rz.T
    lm = add_mesh('Lid_' + side, lv * X, ln * X, uv[u], f if sg > 0 else f[:, ::-1], 0, None, vcol[q] if A.draft else None)
    an = -np.radians(114) / 2
    lp = node('Lid_' + side, sock, rotation=[float(np.sin(an)), 0, 0, float(np.cos(an))])
    node('Eyelid_' + side, lp, mesh=lm)

while len(buf) % 4:
    buf.append(0)
J['buffers'] = [dict(byteLength=len(buf))]
js = json.dumps(J).encode()
js += b' ' * (-len(js) % 4)
with open(os.path.join(A.out, 'dragon_raw.glb'), 'wb') as fh:
    fh.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(buf)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(buf), b'BIN\0') + buf)
say('done', len(FF), 'triangles in the skin')
