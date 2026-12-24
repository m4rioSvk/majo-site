"""The dragon's form. Everything is modelled on the +X half and mirrored later.

Units: the head is about two units wide. X is the dragon's left, Y points backwards, Z is up,
so the dragon looks towards -Y. The body is a signed distance field turned into a mesh;
horns, spikes and ears are swept shapes set into it.
"""
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import CubicSpline
from skimage import measure
import fast_simplification

GROUND = -2.95
EYE_R = .385
EYE = np.array([.462, -.312, .0])
EYE_YAW = np.radians(15)
EYE_D = np.array([np.sin(EYE_YAW), -np.cos(EYE_YAW), 0.])   # where the eye looks
EYE_X = np.array([np.cos(EYE_YAW), np.sin(EYE_YAW), 0.])    # outwards, across the eye
EYE_Z = np.array([0., 0., 1.])
BODY, HORN, SPIKE, EAR, LID = range(5)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def ell(p, c, r, pitch=0):
    q = p - np.array(c)
    if pitch:
        s, k = np.sin(pitch), np.cos(pitch)
        q = np.stack([q[:, 0], q[:, 1] * k + q[:, 2] * s, -q[:, 1] * s + q[:, 2] * k], 1)
    r = np.array(r)
    a = np.linalg.norm(q / r, axis=1)
    b = np.linalg.norm(q / r ** 2, axis=1)
    return a * (a - 1) / np.maximum(b, 1e-6)


def cap(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


MOUTH = CubicSpline([-1.5, -1.24, -1.02, -.82, -.62, -.44, -.28, -.10], [-.800, -.805, -.825, -.810, -.755, -.655, -.510, -.36])
MOUTH_END = -.36


def mouth_z(p):
    return MOUTH(np.clip(p[:, 1], -1.5, -.10)) + .22 * np.minimum(p[:, 0] ** 2, .7)


def mouth_fade(p):
    return smoothstep(MOUTH_END + .03, MOUTH_END - .17, p[:, 1])


def eye_local(p):
    q = (p - EYE) / EYE_R
    return q @ EYE_X, q[:, 2], q @ EYE_D


def eye_opening(p, flare=0):
    """Signed distance (world units, roughly) to the slanted almond between the lids; negative is open.
    With flare 1 the pointed corners give way to a plain oval, for the hollow in front of the lids."""
    a, b, _ = eye_local(p)
    tilt = np.radians(19)
    a, b = a * np.cos(tilt) + b * np.sin(tilt), -a * np.sin(tilt) + b * np.cos(tilt)
    w = np.where(a > 0, .80, .78)
    h = np.where(b > 0, .56, .55)
    lim = h * np.maximum(1 - np.abs(a / w) ** 2.3, 0) ** .86      # both corners run to a point
    r = np.hypot(a / w, b / h)
    return np.maximum((r - 1) * .60, (np.abs(b) - lim) * .62 * (1 - flare) - .3 * flare) * EYE_R


def eye_front(p):
    return eye_local(p)[2]


NOSTRIL = np.array([.215, -1.100, -.490])
NOSE_D = np.array([.50, -.85, .17]) / np.linalg.norm([.50, -.85, .17])       # out of the nostril
NOSE_U = np.array([.84, .0, .54]) - NOSE_D * (np.array([.84, .0, .54]) @ NOSE_D)   # along the slit, up and out
NOSE_U = NOSE_U / np.linalg.norm(NOSE_U)
NOSE_W = np.cross(NOSE_D, NOSE_U)


def nostril(p):
    """A curved teardrop: distance to its outline, position along it (1 at the round upper end), depth."""
    q = p - NOSTRIL
    u, w, n = q @ NOSE_U, q @ NOSE_W, q @ NOSE_D
    w = w * NOSE_SIDE + 5.0 * (u - .02) ** 2 - .008
    c = np.clip(u, -.085, .040)
    t = (c + .085) / .125
    return np.hypot(u - c, w) - (.007 + .031 * t ** 1.1), t, n


NOSE_SIDE = 1.


def sdf(P):
    p = np.array(P, float)
    p[:, 0] = np.abs(p[:, 0])
    # Skull, broad flat face, cheeks and a short tapering muzzle
    d = ell(p, (0, .05, .17), (.95, .775, .90))
    d = smin(d, ell(p, (0, -.12, -.01), (.955, .615, .62)), .16)
    d = smin(d, ell(p, (.44, -.16, -.33), (.45, .52, .38)), .20)
    d = smin(d, ell(p, (0, -.76, -.555), (.42, .53, .315), -.08), .25)
    jaw = ell(p, (0, -.52, -.84), (.37, .55, .195), .10)
    jaw = smin(jaw, ell(p, (.32, -.16, -.60), (.34, .46, .21), .28), .20)
    d = smin(d, jaw, .13)
    # Brow, lids and eye socket
    d = smin(d, cap(p, (.34, -.60, .47), (.56, -.585, .43), .005, .03), .20)
    d = smin(d, cap(p, (.56, -.585, .43), (.86, -.30, .31), .03, .035), .18)
    hollow = np.linalg.norm((p - EYE - EYE_D * EYE_R) / [1, 1, .92], axis=1)
    d = d + .008 * np.exp(-((hollow - .36) / .10) ** 2)
    # Pull the face back from the eyeball so the lids hug it
    d = smax(d, EYE_R + .020 - np.linalg.norm(p - EYE - EYE_D * .06, axis=1), .12)
    # The bridge runs straight down between the eyes to the nose
    d = smin(d, cap(p, (0, -.47, .34), (0, -.92, -.37), .225, .200), .17)
    d = smin(d, np.linalg.norm(p - EYE, axis=1) - (EYE_R + .030), .13)
    off = np.linalg.norm(p - EYE, axis=1) - EYE_R
    front = eye_front(p)
    op = np.where(front > 0, eye_opening(p, smoothstep(.015, .10, off)), 1.)
    # The lid margin slopes down to the eyeball, so no gap shows at the edge
    op = op - .95 * np.minimum(off, .035) - .55 * np.clip(off - .035, 0, .16)
    d = smax(d, -op, .016 + .06 * smoothstep(.03, .10, off))
    d = np.maximum(d, -(np.linalg.norm(p - EYE, axis=1) - (EYE_R - .030)))
    # Nose: a broad blunt pad, a wing curling over each nostril, and a teardrop slit
    q = np.abs(p - [0, -.90, -.585]) - [.120, .060, .040]
    pad = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - .190
    d = smin(d, pad, .16)
    d = smin(d, ell(p, NOSTRIL + [-.012, .090, .018], (.112, .170, .108), .45), .065)
    o, t, dep = nostril(p)
    wing = smoothstep(.05, .6, t) * smoothstep(.16, .06, np.abs(dep))
    d = d - wing * (.034 * np.exp(-((o - .034) / .030) ** 2) - .013 * np.exp(-((o - .105) / .022) ** 2))
    d = smax(d, -np.maximum(o, -dep - .10), .022)
    # Mouth line with soft lips
    zm, f = p[:, 2] - mouth_z(p), mouth_fade(p)
    near = smoothstep(.25, .0, np.abs(d))
    d = d - near * f * (.017 * np.exp(-((zm - .075) / .06) ** 2) + .020 * np.exp(-((zm + .065) / .05) ** 2))
    d = d + near * f * .017 * np.exp(-(zm / .020) ** 2)
    corner = np.linalg.norm(p - np.array([.74, -.33, -.50]), axis=1)
    d = d - .030 * np.exp(-((corner - .06) / .055) ** 2) * smoothstep(-.45, -.32, p[:, 1])
    # Horn roots
    d = smin(d, cap(p, (.62, -.05, .58), (.72, .04, .78), .28, .23), .18)
    d = smin(d, cap(p, (.78, .06, .10), (.95, .16, .17), .19, .10), .12)
    # Neck and body
    w = p * [1.12, 1, 1]
    n = cap(w, (0, .48, -.45), (0, .70, -1.15), .56, .53)
    n = smin(n, cap(w, (0, .70, -1.15), (0, .70, -1.75), .53, .65), .2)
    n = smin(n, ell(p, (0, .62, -2.35), (.86, .80, .95)), .3)
    n = smin(n, ell(p, (0, 1.65, -2.75), (1.02, 1.45, .98), -.16), .35)
    n = smin(n, ell(p, (.80, .50, -2.44), (.37, .45, .60)), .13)
    n = smin(n, cap(p, (.88, .46, -2.4), (.92, .34, -3.1), .36, .30), .12)
    d = smin(d, n, .11)
    return smax(d, GROUND - p[:, 2], .05)


def grad(f, p, e=.004):
    out = np.empty_like(p, dtype=float)
    for i in range(3):
        o = np.zeros(3)
        o[i] = e
        out[:, i] = f(p + o) - f(p - o)
    return norm(out)


def chunks(f, p, n=400000):
    return np.concatenate([f(p[i:i + n]) for i in range(0, len(p), n)])


def project(p, steps=4):
    p = p.copy()
    mid = p[:, 0] < 1e-4
    for _ in range(steps):
        g = grad(sdf, p)
        p -= g * np.clip(sdf(p), -.03, .03)[:, None]
        p[mid, 0] = 0
    return p


def _slab(a):
    x, y, z = a
    Y, Z = np.meshgrid(y, z, indexing='ij')
    return sdf(np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1)).reshape(Y.shape).astype(np.float32)


def body(step=.0125, keep=.42):
    lo, hi = np.array([0, -1.7, GROUND - .06]), np.array([1.5, 3.4, 1.4])
    n = np.ceil((hi - lo) / step).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * step for i in range(3)]
    with Pool() as pool:
        vol = np.stack(pool.map(_slab, [(x, ax[1], ax[2]) for x in ax[0]], chunksize=4))
    V, F, _, _ = measure.marching_cubes(vol, 0, spacing=(step,) * 3)
    V = V + lo
    # Only the outer skin: drop anything that is not connected to it
    import trimesh
    m = max(trimesh.Trimesh(V, F, process=False).split(only_watertight=False), key=lambda m: len(m.faces))
    V, F = np.array(m.vertices), np.array(m.faces)
    if keep < 1:
        V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), 1 - keep, agg=4)
        V = V.astype(float)
    V[V[:, 0] < step * .3, 0] = 0
    V = project(V)
    N = grad(sdf, V)
    N[V[:, 0] == 0, 0] = 0
    N = norm(N)
    a, b, c = (V[F[:, i]] for i in range(3))
    fn = np.cross(b - a, c - a)
    if (np.einsum('ij,ij->i', fn, N[F[:, 0]]) < 0).mean() > .5:
        F = F[:, ::-1]
    return dict(V=V, F=F, N=N, kind=np.full(len(V), BODY), a=np.zeros((len(V), 3)), anchor=V)


# ---------------------------------------------------------------- swept parts

def frames(C, up):
    T = norm(np.gradient(C, axis=0))
    A = norm(up - T * np.sum(up * T, 1, keepdims=True))
    return T, A, np.cross(T, A)


def sweep(C, ra, rb, up, kind, seg=20, half=False, seed=0, anchor=None, texlen=None):
    """Tube along C with an elliptic section; attributes are (t along, angle, seed)."""
    C = np.array(C, float)
    n = len(C)
    T, A, B = frames(C, np.array(up, float))
    if half and B[0, 0] < 0:
        B = -B
    th = np.linspace(0, np.pi if half else 2 * np.pi, seg + 1)
    t = np.linspace(0, 1, n)
    V = C[:, None] + (ra[:, None] * np.cos(th))[..., None] * A[:, None] + (rb[:, None] * np.sin(th))[..., None] * B[:, None]
    if half:
        V[:, [0, -1], 0] = 0
    du = np.gradient(V, axis=0)
    dv = np.gradient(V, axis=1)
    if not half:
        dv[:, 0] = dv[:, -1] = (V[:, 1] - V[:, -2]) / 2
    N = np.cross(dv, du)
    out = V - C[:, None]
    flip = np.sum(N * out) < 0
    N = norm(-N if flip else N)
    N[-1] = T[-1]
    if half:
        N[:, [0, -1], 0] = 0
        N = norm(N)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(seg), indexing='ij')
    a = (i * (seg + 1) + j).ravel()
    q = np.stack([a, a + 1, a + seg + 2, a + seg + 1], 1)
    if flip:
        q = q[:, ::-1]
    F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    att = np.stack([np.repeat(t, seg + 1), np.tile(th, n), np.full(n * (seg + 1), seed)], 1)
    V = V.reshape(-1, 3)
    # orientation check
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.sum(fn * N.reshape(-1, 3)[F[:, 0]]) < 0:
        F = F[:, ::-1]
    ar = np.linalg.norm(fn, axis=1)
    F = F[ar > 1e-10]
    anc = np.tile(C[0] if anchor is None else anchor, (len(V), 1))
    return dict(V=V, F=F, N=N.reshape(-1, 3), kind=np.full(len(V), kind), a=att, anchor=anc)


def spike(p, d, L, ra, rb, bend=(0, 0, 0), along=(0, 1, 0), half=False, seed=0, seg=16, n=14, power=.85):
    t = np.linspace(0, 1, n) ** .9
    C = np.array(p) + np.array(d) * L * t[:, None] + np.array(bend) * L * (t ** 2)[:, None]
    r = np.maximum(1 - t, 0) ** power
    r = np.maximum(r, .0)
    r[-1] = 0.004
    return sweep(C, ra * r, rb * r, along, SPIKE, seg, half, seed)


def horn_path():
    P = np.array([[.66, -.06, .66], [.79, .12, .94], [.89, .40, 1.13], [.96, .68, 1.30], [1.00, .84, 1.53], [1.00, .88, 1.72]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s /= s[-1]
    t = np.linspace(0, 1, 110)
    C = CubicSpline(s, P)(t)
    r = .285 * (1 - t ** 1.75 * .97) * (1 - .10 * t)
    r[-1] = .004
    return t, C, r


def horn():
    t, C, r = horn_path()
    ring = HORN_RINGS(t)
    f = ring - np.floor(ring)
    r = r * (1 + .055 * (f - .5) * smoothstep(1, .8, t) * smoothstep(0, .02, f))
    return sweep(C, r, r * .94, (0, -.6, .8), HORN, 32)


def HORN_RINGS(t):
    return 10.5 * np.maximum(t, 0) ** .86


def ear():
    """A webbed fin on three rays. Attributes: (distance along, nearest-ray closeness, across)."""
    base = np.array([[.87, .08, .33], [.90, .11, .20], [.91, .16, .06], [.87, .24, -.10]])
    tip = np.array([[1.65, .42, .90], [1.78, .40, .31], [1.50, .46, -.20], [1.08, .46, -.36]])
    arc = np.array([[.02, .0, .10], [.02, .0, .05], [.02, 0, .01], [.02, 0, -.02]])
    nu, nv = 48, 34
    u = np.linspace(0, 3, nu + 1)
    v = np.linspace(0, 1, nv + 1)
    B = CubicSpline(range(4), base)(u)
    lin = lambda A: np.stack([np.interp(u, range(4), A[:, i]) for i in range(3)], 1)
    Tp, Ar = lin(tip), lin(arc)
    fr = u - np.floor(np.minimum(u, 2.9999))
    fr[u == 3] = 0
    web = 4 * fr * (1 - fr)
    ln = 1 - np.array([.40, .34, .30])[np.minimum(u.astype(int), 2)] * web ** .8
    s = v[None] * ln[:, None]
    P = B[:, None] * (1 - s[..., None]) + Tp[:, None] * s[..., None] + (Ar[:, None] * (4 * s * (1 - s))[..., None])
    sag = web[:, None] * np.sin(np.pi * np.clip(s * .9 + .05, 0, 1)) * .055
    P[..., 1] += sag
    ray = np.abs(u - np.round(u))
    close = np.exp(-(ray / .085) ** 2)
    th = .008 + close[:, None] * np.array([.098, .036, .032, .028])[np.round(u).astype(int)][:, None] * (1 - .86 * v[None] ** .8)
    th = th * (1 - .75 * smoothstep(.9, 1, v))[None]
    th[[0, -1]] *= .9
    N = norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
    if N[..., 1].mean() > 0:
        N = -N              # N points to the front
    parts = []
    m = nv + 1
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij')
    a = (i * m + j).ravel()
    q = np.stack([a, a + 1, a + m + 1, a + m], 1)
    F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    att = np.stack([np.repeat(ln[:, None], m, 1) * v[None], np.repeat(close[:, None], m, 1), np.repeat(u[:, None], m, 1)], -1).reshape(-1, 3)
    k = len(att)
    Vf, Vb = (P + N * th[..., None]), (P - N * th[..., None])
    # rounded outer rim along the top ray
    V = np.concatenate([Vf.reshape(-1, 3), Vb.reshape(-1, 3)])
    att = np.concatenate([att, att + [0, 0, 10]])
    F = np.concatenate([F, F[:, ::-1] + k])
    rim = [i * m + nv for i in range(nu + 1)]
    top = [j for j in range(m)]
    bot = [nu * m + j for j in range(m)]
    E = []
    for L in (top, rim, bot):
        for x, y in zip(L, L[1:]):
            E += [[x, y, y + k], [x, y + k, x + k]]
    F = np.concatenate([F, E])
    import trimesh
    tm = trimesh.Trimesh(V, F, process=False)
    tm.fix_normals()
    F = np.array(tm.faces)
    N = np.array(tm.vertex_normals)
    if np.sum(N[:k] * -np.array([0, 1, 0])) < 0:
        F, N = F[:, ::-1], -N
    return dict(V=V, F=F, N=N, kind=np.full(len(V), EAR), a=att, anchor=np.tile(base[1], (len(V), 1)))


def lid():
    """Eyelid cap, closed position. It spins about EYE_X to open."""
    n, seg = 16, 40
    ph = np.radians(np.linspace(0, 74, n + 1))
    th = np.linspace(0, 2 * np.pi, seg + 1)
    R = EYE_R + .021
    d = np.cos(ph)[:, None, None] * EYE_D + np.sin(ph)[:, None, None] * (np.cos(th)[None, :, None] * EYE_X + np.sin(th)[None, :, None] * EYE_Z)
    V = (EYE + d * R).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(seg), indexing='ij')
    a = (i * (seg + 1) + j).ravel()
    q = np.stack([a, a + 1, a + seg + 2, a + seg + 1], 1)
    F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    N = d.reshape(-1, 3)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    F = F[np.linalg.norm(fn, axis=1) > 1e-10]
    if np.sum(fn * N[q[:, 0].repeat(1).tolist() * 2]) < 0:
        F = F[:, ::-1]
    att = np.stack([np.repeat(ph, seg + 1), np.tile(th, n + 1), np.zeros(len(V))], 1)
    return dict(V=V, F=F, N=N, kind=np.full(len(V), LID), a=att, anchor=V)


def hit(o, d, far=3.):
    """Outermost skin point on the ray from o (inside) along d."""
    o, d = np.array(o, float), norm(np.array(d, float))
    s = np.linspace(0, far, 1500)
    f = sdf(o + d * s[:, None])
    k = np.where(f < 0)[0][-1]
    p = project((o + d * s[k])[None])[0]
    return p, grad(sdf, p[None])[0]


def spikes():
    out = []
    seed = [0]

    def put(o, d, L, ra, rb, lean, sink=.05, half=False, along=None, bend=(0, 0, 0), power=.85):
        p, n = hit(o, d)
        if half:
            p[0] = 0
            n[0] = 0
        dr = norm(n + np.array(lean, float))
        al = np.array(along if along is not None else (0, 1, 0), float)
        seed[0] += 1
        out.append(spike(p - dr * sink, dr, L + sink, ra, rb, bend, al, half, seed[0], power=power))
    c = (0, .08, .17)
    # Crest from the nose bridge over the skull
    for ang, L, ra, rb in [(9, .17, .085, .070), (29, .29, .145, .095), (56, .37, .19, .10), (82, .37, .22, .09),
                           (108, .31, .18, .075), (132, .27, .16, .065)]:
        a = np.radians(ang)
        put(c, (0, -np.cos(a), np.sin(a)), L, ra, rb, (0, .55, .35 if ang < 60 else .15), half=True, bend=(0, .40, .06), along=(0, 1, -.2), power=.75)
    # Fins down the back of the neck and the back
    for o, d, L, ra in [((0, .3, -.22), (0, 1, .0), .58, .22), ((0, .5, -.58), (0, 1, .0), .72, .24), ((0, .6, -.98), (0, 1, .0), .70, .24),
                        ((0, .6, -1.36), (0, 1, .05), .62, .23), ((0, .6, -1.72), (0, 1, .25), .40, .185), ((0, .9, -2.1), (0, .8, .7), .36, .17),
                        ((0, 1.25, -2.4), (0, .45, .9), .32, .16), ((0, 1.6, -2.6), (0, .35, 1), .29, .15), ((0, 1.95, -2.7), (0, .45, 1), .25, .135),
                        ((0, 2.2, -2.7), (0, .8, 1), .20, .11)]:
        put(o, d, L, ra, .05, (0, .35, -.05) if o[2] < -1.8 else (0, .1, .05), half=True, along=(0, .3, 1), bend=(0, .12, -.42), power=.75)
    # Brow: short thorns lying back along an arch, clear of the lid.
    # (across the eye, height, length, half width, outward lean, upward lean)
    for a, b, L, r, o, u in [(-.330, .400, .175, .050, .0, 2.2), (-.165, .425, .205, .064, .25, 1.8), (.020, .440, .220, .066, .55, 1.4),
                             (.185, .415, .175, .062, .85, 1.0), (.300, .355, .135, .054, 1.0, .60), (.365, .285, .105, .043, 1.0, .50),
                             (.405, .215, .065, .034, 1.0, .40)]:
        put(EYE + EYE_X * a + EYE_Z * b - EYE_D * .35, EYE_D, L, r, r * .62, tuple(EYE_X * o * .55 + EYE_Z * u * .75 + np.array([0, 1.3 + .45 * smoothstep(-.1, .2, a), 0])),
            sink=.03, along=EYE_X * .7 - EYE_Z * .3, bend=(.02, .22, -.04), power=.8)
    # Cheek frill
    for o, d, L, r in [((.4, .02, -.06), (1, .16, -.02), .26, .100), ((.4, .02, -.27), (1, .14, -.04), .33, .120),
                       ((.4, .0, -.47), (1, .12, -.06), .28, .105), ((.35, -.06, -.63), (1, .06, -.08), .20, .08)]:
        put(o, d, L, r, r * .72, (.35, .55, .02), along=(0, .2, 1), bend=(0, .12, .10))
    # Two small ones behind the ear
    put((.3, .4, .45), (1, .75, .1), .20, .08, .055, (0, .7, .3), along=(0, 1, 0))
    return out


def horn_collar():
    """Rows of skin scales that climb out of the skull and overlap the root of the horn."""
    t, C, r = horn_path()
    T, A, B = frames(C, np.array([0, -.6, .8]))
    out, seed = [], -1
    for row, (dt, n, w, L) in enumerate([(.085, 12, .088, .17), (.045, 13, .090, .18), (.005, 14, .092, .18), (-.035, 15, .092, .18)]):
        for j in range(n):
            th = 2 * np.pi * (j + .5 * (row % 2)) / n
            out_ = np.cos(th) * A + np.sin(th) * B * .94
            P = C + out_ * r[:, None]
            free = np.where(sdf(P) > .0)[0]
            t0 = t[free[0]] + dt + .008 * np.sin(j * 2.4 + row)
            i = int(np.clip(np.searchsorted(t, t0), 1, len(t) - 2))
            d = norm(T[i] + out_[i] * (.07 + .06 * row + .06 * (row == 3)))
            side = norm(np.cross(T[i], out_[i]))
            out.append(spike(P[i] + out_[i] * (.016, .022, .018, -.012)[row] - d * L * (.35, .35, .38, .48)[row], d, L, w, .020 + .004 * row, along=side, seed=seed, seg=14, n=12, power=.42))
            seed -= 1
    return out


def eyeball(n=28, seg=48):
    """Sphere about the origin, looking along -Y; planar polar UVs centred on the pupil."""
    ph = np.pi * np.linspace(0, 1, n + 1) ** 1.25
    th = np.linspace(0, 2 * np.pi, seg + 1)
    d = np.stack([np.sin(ph)[:, None] * np.cos(th), -np.cos(ph)[:, None] * np.ones(seg + 1), np.sin(ph)[:, None] * np.sin(th)], -1)
    r = EYE_R * (1 + .035 * smoothstep(.62, .25, ph))[:, None, None]
    V = d * r
    k = np.minimum(ph / 1.25, 1)[:, None] * .5
    uv = np.stack([.5 + k * np.cos(th), .5 - k * np.sin(th)], -1)
    i, j = np.meshgrid(np.arange(n), np.arange(seg), indexing='ij')
    a = (i * (seg + 1) + j).ravel()
    q = np.stack([a, a + 1, a + seg + 2, a + seg + 1], 1)
    F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    V, N = V.reshape(-1, 3), d.reshape(-1, 3)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ok = np.linalg.norm(fn, axis=1) > 1e-10
    if np.sum(fn * N[F[:, 0]]) < 0:
        F = F[:, ::-1]
    return V, F[ok], N, uv.reshape(-1, 2)
