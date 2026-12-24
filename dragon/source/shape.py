"""The dragon's form. Everything is modelled on the +X half and mirrored later.

Units: the head is about two units wide. X is the dragon's left, Y points backwards, Z is up,
so the dragon looks towards -Y. The body is a signed distance field turned into a mesh;
horns, spikes, claws, ears and wings are swept shapes set into it. The tail is modelled straight
and curls through its bones.
"""
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import CubicSpline
from skimage import measure
import fast_simplification

GROUND = -3.95
EYE_R = .385
EYE = np.array([.462, -.312, .0])
EYE_YAW = np.radians(15)
EYE_D = np.array([np.sin(EYE_YAW), -np.cos(EYE_YAW), 0.])   # where the eye looks
EYE_X = np.array([np.cos(EYE_YAW), np.sin(EYE_YAW), 0.])    # outwards, across the eye
EYE_Z = np.array([0., 0., 1.])
BODY, HORN, SPIKE, EAR, LID, WING = range(6)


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


TAIL_Y, TAIL_STEP, TAIL_N = 2.55, .65, 10
ARM = np.array([[.40, .98, -1.62], [1.32, 1.00, -1.42], [1.82, .62, -.56]])      # wing: shoulder, elbow, wrist


def tail_r(y):
    return np.interp(y, [2.0, 2.6, 3.2, 4.2, 5.6, 7.2, 8.4, 9.1], [.56, .50, .41, .325, .245, .165, .10, .055])


def tail_z(y):
    return GROUND + tail_r(y) * .93


def stretch(p):
    """The body below the shoulders is drawn a little shorter than it stands."""
    q = p.copy()
    q[:, 2] = np.where(q[:, 2] < -1.6, -1.6 + (q[:, 2] + 1.6) * .902, q[:, 2])
    return q


def torso(p):
    p = stretch(p)
    w = p * [1.12, 1, 1]
    n = cap(w, (0, .48, -.45), (0, .68, -1.15), .56, .53)
    n = smin(n, cap(w, (0, .68, -1.15), (0, .74, -1.75), .53, .62), .2)
    n = smin(n, ell(p, (0, .76, -2.12), (.70, .74, .88)), .22)
    n = smin(n, ell(p, (0, 1.22, -2.66), (.70, .98, .90), -.35), .25)
    n = smin(n, ell(p, (0, 1.86, -2.98), (.72, .80, .74)), .25)
    n = smin(n, cap(p, (0, .95, -1.55), (0, 2.1, -2.62), .30, .34), .30)
    return n


def tail(p):
    y = np.clip(p[:, 1], 2.2, 9.1)
    q = np.hypot(p[:, 0], p[:, 2] - tail_z(y))
    return np.hypot(np.maximum(q, 0), (p[:, 1] - y)) - tail_r(y)


def foot(p, c, turn, size):
    """A paw with four knuckled toes. c is the ankle end of the paw on the ground."""
    k, q = np.cos(turn), np.sin(turn)
    v = (p - [c[0], c[1], GROUND]) / size
    v = np.stack([v[:, 0] * k + v[:, 1] * q, -v[:, 0] * q + v[:, 1] * k, v[:, 2]], 1)
    d = ell(v, (0, .02, .155), (.285, .33, .185), .18)
    for i, (x, a, L) in enumerate(TOES):
        s, k = np.sin(a), np.cos(a)
        at = lambda t, z: (x + s * t, -.12 - k * t, z)
        toe = smin(cap(v, at(0, .17), at(L * .55, .150), .085, .092), cap(v, at(L * .55, .150), at(L, .078), .088, .078), .03)
        d = smin(d, toe, .035)
    return d * size


# Across the paw, heading, length
TOES = [(-.205, -.38, .235), (-.075, -.12, .315), (.068, .12, .315), (.200, .38, .235)]
FEET = [((.68, -.03), .10, 1.20), ((.95, 1.32), .24, 1.10)]


def legs(p):
    # Front: a round shoulder, a straight arm, a big paw
    ground, p = p, stretch(p)
    d = ell(p, (.62, .60, -2.02), (.36, .46, .58), .10)
    d = smin(d, cap(p, (.67, .64, -2.15), (.70, .66, -2.72), .345, .305), .16)
    d = smin(d, cap(p, (.70, .64, -2.74), (.68, .18, -3.40), .310, .250), .12)
    d = smin(d, foot(ground, *FEET[0]), .10)
    # Back: a folded thigh over a long foot
    h = ell(p, (.74, 1.80, -2.90), (.42, .62, .68), .25)
    h = smin(h, ell(p, (.86, 1.46, -2.80), (.31, .36, .42)), .20)
    h = smin(h, cap(p, (.90, 1.42, -3.0), (.92, 1.66, -3.46), .27, .19), .14)
    h = smin(h, foot(ground, *FEET[1]), .10)
    return np.minimum(d, h)


def arm_param(p):
    """Distance to the wing's arm and position along it: 0 shoulder, 1 elbow, 2 wrist."""
    best, T = np.full(len(p), 9.), np.zeros(len(p))
    for i in range(2):
        ab = ARM[i + 1] - ARM[i]
        t = np.clip((p - ARM[i]) @ ab / (ab @ ab), 0, 1)
        d = np.linalg.norm(p - ARM[i] - t[:, None] * ab, axis=1)
        T = np.where(d < best, i + t, T)
        best = np.minimum(d, best)
    return best, T


def arm(p):
    d = cap(p, ARM[0], ARM[1], .205, .135)
    d = smin(d, cap(p, ARM[1], ARM[2], .135, .098), .07)
    return smin(d, np.linalg.norm(p - ARM[2], axis=1) - .125, .05)


def sdf(P):
    p = np.array(P, float)
    p[:, 0] = np.abs(p[:, 0])
    d = np.full(len(p), 1.)
    i = (p[:, 2] > -1.9) & (p[:, 1] < 1.7)
    if i.any():
        d[i] = skull(p[i])
    n = smin(torso(p), tail(p), .22)
    n = smin(n, legs(p), .13)
    n = smin(n, arm(p), .18)
    d = smin(d, n, .11)
    return smax(d, GROUND - p[:, 2], .05)


def skull(p):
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
    return d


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


def _block(a):
    lo, n, step = a
    g = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * step for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    return sdf(g).reshape(n).astype(np.float32)


def body(step=.0125, keep=.42):
    lo, hi = np.array([0, -1.7, GROUND - .06]), np.array([1.95, 9.3, 1.4])
    # Look at coarse blocks first and sample only those the surface can pass through
    b = 10
    nb = np.ceil((hi - lo) / (step * b)).astype(int)
    c = np.stack(np.meshgrid(*[np.arange(n) for n in nb], indexing='ij'), -1).reshape(-1, 3)
    d = chunks(sdf, lo + (c + .5) * b * step)
    vol = np.repeat(np.repeat(np.repeat(np.where(d < 0, -.1, .1).astype(np.float32).reshape(nb), b, 0), b, 1), b, 2)
    near = c[np.abs(d) < b * step * 1.7]
    with Pool() as pool:
        for k, v in zip(near, pool.imap(_block, [(lo + k * b * step, (b, b, b), step) for k in near], chunksize=64)):
            x, y, z = k * b
            vol[x:x + b, y:y + b, z:z + b] = v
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
    return sheet(P, N, th, ln[:, None] * v[None], close, u, EAR, base[1])


def sheet(P, N, th, along, close, u, kind, anchor, front=(0, -1, 0), seam=False):
    """Closes a grid of points into a thin two-sided sheet; with seam the first ray lies on the centre line."""
    nu, m = P.shape[0] - 1, P.shape[1]
    i, j = np.meshgrid(np.arange(nu), np.arange(m - 1), indexing='ij')
    a = (i * m + j).ravel()
    q = np.stack([a, a + 1, a + m + 1, a + m], 1)
    F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    att = np.stack([along, np.repeat(close[:, None], m, 1), np.repeat(u[:, None], m, 1)], -1).reshape(-1, 3)
    k = len(att)
    V = np.concatenate([(P + N * th[..., None]).reshape(-1, 3), (P - N * th[..., None]).reshape(-1, 3)])
    att = np.concatenate([att, att + [0, 0, 10]])
    F = np.concatenate([F, F[:, ::-1] + k])
    rim = [i * m + m - 1 for i in range(nu + 1)]
    E = []
    for L in ([] if seam else [list(range(m))]) + [rim, [nu * m + j for j in range(m)]]:
        for x, y in zip(L, L[1:]):
            E += [[x, y, y + k], [x, y + k, x + k]]
    F = np.concatenate([F, E])
    import trimesh
    ar = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    F = F[ar > 1e-10]
    tm = trimesh.Trimesh(V, F, process=False)
    tm.fix_normals()
    F = np.array(tm.faces)
    N = np.array(tm.vertex_normals)
    if np.sum(N[:k] @ np.array(front, float)) < 0:
        F, N = F[:, ::-1], -N
    if seam:
        s = np.r_[0:m, k:k + m]
        V[s, 0] = N[s, 0] = 0
        N = norm(N)
    return dict(V=V, F=F, N=N, kind=np.full(len(V), kind), a=att, anchor=np.tile(np.array(anchor, float), (len(V), 1)))


def arc(a, mid, b, n):
    """Smooth curve from a through mid to b."""
    a, mid, b = (np.array(q, float) for q in (a, mid, b))
    s = np.linalg.norm(mid - a) / (np.linalg.norm(mid - a) + np.linalg.norm(b - mid))
    return CubicSpline([0, s, 1], np.stack([a, mid, b]))(np.linspace(0, 1, n))


def web(rays, cuts, sag, th, kind, anchor, per=16, **kw):
    """Skin stretched over rays that share an origin, scalloped between their tips."""
    R = np.stack(rays)
    k, m = R.shape[:2]
    u = np.linspace(0, k - 1, (k - 1) * per + 1)
    i = np.minimum(u.astype(int), k - 2)
    f = u - i
    ln = 1 - np.array(cuts)[i] * (4 * f * (1 - f)) ** .8
    v = np.linspace(0, 1, m)
    s = ln[:, None] * v * (m - 1)
    j = np.minimum(s.astype(int), m - 2)
    g = (s - j)[..., None]
    at = lambda q: R[q[:, None], j] * (1 - g) + R[q[:, None], j + 1] * g
    P = at(i) * (1 - f[:, None, None]) + at(i + 1) * f[:, None, None]
    P = P + np.array(sag)[i][:, None] * (4 * f * (1 - f))[:, None, None] * np.sin(np.pi * np.clip(s / (m - 1), 0, 1) ** .8 * .8)[..., None]
    N = norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)) + 1e-9)
    N[:, 0] = N[:, 1]
    close = np.exp(-(np.abs(u - np.round(u)) / .07) ** 2)
    return sheet(P, N, np.full(P.shape[:2], th), ln[:, None] * v[None], close, u, kind, anchor, **kw)


def wing():
    """Three long fingers from the wrist with skin between them and along the arm."""
    w = ARM[2]
    n = 41
    rays = [arc(w, (2.64, .72, -.82), (3.25, 1.04, -1.98), n),
            arc(w, (2.27, .82, -1.18), (2.58, 1.14, -2.22), n),
            arc(w, (1.89, .88, -1.32), (1.95, 1.18, -2.28), n)]
    # The last ray runs back down the arm, just under it, to the flank
    s = CubicSpline([0, .52, 1], np.array([w + [0, .03, 0], ARM[1] + [.0, .07, -.05], [.66, 1.22, -1.86]]))(np.linspace(0, 1, n))
    out = [web(rays + [s], [.17, .19, .24], [[0, .13, 0], [0, .12, 0], [0, .10, 0]], .008, WING, w)]
    for i, c in enumerate(rays):
        t = np.linspace(0, 1, n)
        q = (.050 - .036 * t) * (1 + .22 * np.exp(-((t - .5) / .05) ** 2)) * (1.12 if i == 0 else .92)
        q[-3:] *= [.8, .55, .1]
        e = c.copy()
        out.append(sweep(e, q, q, (0, -1, .2), SPIKE, 10, seed=2000 + i, anchor=w))
        d = norm(c[-1] - c[-4])
        out.append(spike(c[-1] - d * .05, d, .19, .030, .030, (0, .0, -.10), seed=1000 + i, seg=10))
    # Hooked thumb
    out.append(spike(w + [-.01, -.03, .06], norm(np.array([.10, -.40, 1.])), .40, .092, .080, (.10, .34, -.02), along=(0, 1, .4), seed=1010, power=.7))
    return out


def tail_fin():
    """A flat leaf at the end of the tail."""
    z = tail_z(8.6)
    o = np.array([0, 8.55, z])
    n = 25
    rays = [arc(o, (0, 9.4, z + .03), (0, 10.25, z - .02), n), arc(o, (.16, 9.3, z + .03), (.27, 9.95, z - .01), n),
            arc(o, (.24, 9.12, z + .02), (.47, 9.58, z), n), arc(o, (.20, 8.86, z), (.46, 9.12, z), n)]
    out = [web(rays, [.10, .13, .16], [[0, 0, .02]] * 3, .012, WING, (0, 9.3, z), front=(0, 0, 1), seam=True)]
    for i, c in enumerate(rays):
        t = np.linspace(0, 1, n)
        q = .040 * (1 - t) ** .8 + .004
        out.append(sweep(c, q, q, (0, 0, 1), SPIKE, 12, half=i == 0, seed=2010 + i, anchor=(0, 9.3, z)))
    return out


def claws():
    out = []
    for f, (c, turn, size) in enumerate(FEET):
        k, q = np.cos(turn), np.sin(turn)
        rot = np.array([[k, -q, 0], [q, k, 0], [0, 0, 1]])
        for i, (x, a, L) in enumerate(TOES):
            d = np.array([np.sin(a), -np.cos(a), 0])
            p = np.array([x, -.12, .105]) + d * (L + .025)
            out.append(spike(rot @ p * size + [c[0], c[1], GROUND], rot @ norm(d + [0, 0, .02]), .235 * size, .062, .054, (0, 0, -.42), along=(0, 0, 1), seed=1020 + f * 4 + i, power=.7))
    return out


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

    def put(o, d, L, ra, rb, lean, sink=.05, half=False, along=None, bend=(0, 0, 0), power=.85, far=3.):
        p, n = hit(o, d, far)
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
    # Fins down the neck, thorns along the back
    for o, d, L, ra in [((0, .3, -.22), (0, 1, .0), .58, .22), ((0, .5, -.58), (0, 1, .0), .68, .23), ((0, .6, -.98), (0, 1, .0), .60, .22),
                        ((0, .7, -1.34), (0, 1, .10), .46, .19), ((0, .9, -1.66), (0, 1, .45), .34, .165), ((0, 1.1, -1.95), (0, .8, .75), .28, .15),
                        ((0, 1.35, -2.2), (0, .7, .8), .27, .145), ((0, 1.6, -2.45), (0, .7, .8), .27, .145), ((0, 1.8, -2.7), (0, .8, .7), .27, .145),
                        ((0, 2.0, -2.95), (0, .9, .6), .27, .145), ((0, 2.3, -3.1), (0, .8, .9), .27, .145)]:
        put(o, d, L, ra, .05, (0, .35, -.05) if o[2] < -1.5 else (0, .1, .05), half=True, along=(0, .3, 1), bend=(0, .12, -.42), power=.75)
    for i, y in enumerate(np.arange(2.95, 8.75, .335)):
        k = 1 - .62 * i / 17
        put((0, y, tail_z(y)), (0, .1, 1), .26 * k, .150 * k, .045 * k + .008, (0, .75, 0), sink=.04 * k, half=True, along=(0, 1, 0), bend=(0, .25, -.10), power=.75)
    # Small thorns behind the elbow
    for z, L in [(-2.44, .12), (-2.60, .15), (-2.77, .15), (-2.94, .11)]:
        put((.70, .62, z), (.55, 1, 0), L, .055, .040, (.1, .3, .55), sink=.03, along=(0, 0, 1), far=.5)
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
