"""Scales, plates and paint. Colour and relief are functions of the 3D position, so nothing stretches."""
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
import shape as S
from shape import smoothstep, norm

rng = np.random.default_rng(7)


@njit(parallel=True, fastmath=True, cache=True)
def vnoise(p, seed):
    out = np.empty(len(p), np.float32)
    for i in prange(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        a, b, c = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        u, v, w = x - a, y - b, z - c
        u, v, w = u * u * (3 - 2 * u), v * v * (3 - 2 * v), w * w * (3 - 2 * w)
        s = 0.
        for k in range(8):
            q, r, t = k & 1, (k >> 1) & 1, k >> 2
            h = (np.int64(a + q) * 374761393 + np.int64(b + r) * 668265263 + np.int64(c + t) * 2147483647 + seed * 974711) & 0xffffffff
            h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
            h = (h ^ (h >> 16)) & 0xffff
            s += h / 65535. * (u if q else 1 - u) * (v if r else 1 - v) * (w if t else 1 - w)
        out[i] = s
    return out


def fbm(p, f, seed=0, o=4):
    s, a, n = 0, 1, 0
    for k in range(o):
        s = s + a * vnoise(np.ascontiguousarray(p * f * 2 ** k, dtype=np.float64), seed + k * 17)
        n += a
        a *= .55
    return s / n


@njit(cache=True)
def dart(P, R, order):
    keep = []
    for i in order:
        ok = True
        for j in keep:
            d = (P[i, 0] - P[j, 0]) ** 2 + (P[i, 1] - P[j, 1]) ** 2 + (P[i, 2] - P[j, 2]) ** 2
            r = .5 * (R[i] + R[j])
            if d < r * r:
                ok = False
                break
        if ok:
            keep.append(i)
    return np.array(keep)


# ---------------------------------------------------------------- regions

def head_mask(p):
    """1 on the head (cobbled scales), 0 on neck and body (overlapping scales)."""
    s = (p[:, 2] + .62) + .55 * (.35 - p[:, 1])
    wing = smoothstep(.98, 1.10, np.abs(p[:, 0])) * smoothstep(.45, .65, p[:, 1])
    return smoothstep(-.16, .14, s) * (1 - wing)


def plate_w(z):
    return np.interp(z, [-3.7, -3.0, -2.3, -1.8, -1.2, -.9], [.40, .50, .56, .54, .41, .36])


def plates(p, n):
    """Belly plates: returns inside mask distance, row index and position within the row (0 at the lower lip)."""
    x = np.abs(p[:, 0])
    w = plate_w(p[:, 2])
    side = (w - x) + .02 * np.sin(p[:, 2] * 9)
    # Belly only: in front of the neck axis
    axis = np.interp(p[:, 2], [-3.7, -3.2, -2.6, -1.9, -1.15, -.5], [2.0, 1.7, .95, .66, .66, .5])
    front = smoothstep(-.02, .10, axis - p[:, 1])
    side = np.where(front > .5, side, -1)
    side = np.minimum(side, S.legs(np.stack([x, p[:, 1], p[:, 2]], 1)) - S.torso(p) - .02)
    # Along the belly the rows count backwards instead of down
    z = p[:, 2] - .58 * np.sqrt(x * x + .0025) - .85 * np.maximum(p[:, 1] - .45, 0) * smoothstep(-2.5, -3.1, p[:, 2])
    s = np.interp(z, [-5.6, -3.2, -2.4, -1.7, -1.2, -.7], [0, 6.9, 9.4, 11.5, 13.2, 15.4])
    return side, np.floor(s), s - np.floor(s)


def crown_mask(p):
    """1 on the forehead, the crown and down the bridge of the nose, where scales are overlapping shields."""
    x = np.abs(p[:, 0])
    eye = np.linalg.norm(p - S.EYE, axis=1) - S.EYE_R
    brow = smoothstep(.40, .56, p[:, 2] - .10 * smoothstep(.75, .95, x))
    bridge = smoothstep(.27, .15, x) * smoothstep(-.60, -.47, p[:, 2]) * (p[:, 1] < 0)
    return np.maximum(brow, bridge) * smoothstep(.06, .15, eye)


def scale_size(p):
    """Spacing between scales."""
    x = np.abs(p[:, 0])
    eye = np.linalg.norm(p - S.EYE, axis=1) - S.EYE_R
    up = smoothstep(.1, .75, p[:, 2])
    s = .105 + .07 * up
    s = np.where(p[:, 1] < .2, np.maximum(s, .15 * smoothstep(.30, .12, x) * smoothstep(-.35, -.05, p[:, 2])), s)
    s = np.minimum(s, .08 + .10 * smoothstep(-.55, -.15, p[:, 2]) + .10 * smoothstep(-.7, -.4, p[:, 1]))
    s = np.minimum(s, .050 + .34 * np.maximum(eye, 0) ** 1.1)
    h = head_mask(p)
    d = np.hypot(p[:, 0] - .95, p[:, 2] + 2.1)
    b = np.interp(p[:, 2], [-3.75, -3.3, -2.6, -2.0, -1.3, -.7], [.082, .130, .165, .178, .150, .125]) + .03 * smoothstep(.6, .1, d)
    b = np.where(p[:, 1] > 1.9, np.minimum(np.maximum(b, .17 * smoothstep(1.9, 2.4, p[:, 1])), .055 + .36 * S.tail_r(p[:, 1])), b)
    ad, at = S.arm_param(np.stack([x, p[:, 1], p[:, 2]], 1))
    b = np.where(ad < .26, np.minimum(b, .115 - .012 * at + .25 * np.maximum(ad - .2, 0)), b)
    return s * h + b * (1 - h)


class Scales:
    def __init__(self, V, F, iters=14):
        a, b, c = (V[F[:, i]] for i in range(3))
        ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = 620000
        f = rng.choice(len(F), n, p=ar / ar.sum())
        u, v = rng.random(n), rng.random(n)
        k = u + v > 1
        u[k], v[k] = 1 - u[k], 1 - v[k]
        P = a[f] + (b - a)[f] * u[:, None] + (c - a)[f] * v[:, None]
        P = P[P[:, 2] > S.GROUND + .02]
        op = S.eye_opening(P)
        P = P[~((S.eye_front(P) > 0) & (op < .012))]
        R = scale_size(P)
        keep = dart(P, R * .86, rng.permutation(len(P)))
        s = P[keep]
        r = scale_size(s)
        for _ in range(iters):
            s[s[:, 0] < .33 * r, 0] = 0
            full = np.concatenate([s, s * [-1, 1, 1]])
            own = cKDTree(full).query(P, workers=4)[1]
            m = own < len(s)
            cnt = np.bincount(own[m], minlength=len(s))
            c = np.stack([np.bincount(own[m], P[m, i], len(s)) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
            c[cnt == 0] = s[cnt == 0]
            c[s[:, 0] == 0, 0] = 0
            s = P[cKDTree(P).query(c, workers=4)[1]]
            r = scale_size(s)
        s[s[:, 0] < .33 * r, 0] = 0
        # near-duplicates on the centre line
        k = dart(s, r * .6, np.argsort(s[:, 0]))
        s = s[k]
        nrm = S.grad(S.sdf, s)
        flow = np.where((s[:, 2] < -1.9)[:, None], np.array([.25, .30, -1.]), np.array([.12, .25, -1.]))
        flow = np.where((S.GROUND < s[:, 2])[:, None] & (s[:, 1] > 1.1)[:, None], np.array([.45, .9, -.7]), flow)
        flow = np.where((s[:, 1] > 2.2)[:, None], np.array([0, 1., -.15]), flow)
        ad, at = S.arm_param(s)
        flow = np.where((ad < .23)[:, None], np.where((at < 1)[:, None], S.ARM[1] - S.ARM[0], S.ARM[2] - S.ARM[1]), flow)
        crown = (s[:, 2] > -.55) & (s[:, 1] < .9) & (head_mask(s) > .9)
        flow = np.where(crown[:, None], np.array([.0, .6, 1.]), flow)
        flow = norm(flow - nrm * np.sum(flow * nrm, 1, keepdims=True))
        self.n = len(s)
        id_ = np.arange(len(s))
        off = s[:, 0] > 1e-6
        mir = np.array([-1, 1, 1])
        self.s = np.concatenate([s, s[off] * mir])
        self.f = np.concatenate([flow, flow[off] * mir])
        self.nr = np.concatenate([nrm, nrm[off] * mir])
        self.id = np.concatenate([id_, id_[off]])
        self.r = np.concatenate([scale_size(s), scale_size(s)[off]])
        self.tree = cKDTree(self.s)

    def query(self, p):
        _, i = self.tree.query(p, k=12, workers=4)
        return evaluate(p, i.astype(np.int64), self.s, self.f, self.nr, self.r, self.id.astype(np.int64))


@njit(parallel=True, fastmath=True, cache=True)
def evaluate(p, idx, s, f, nr, r, ids):
    n, k = idx.shape
    # cobbles: owner, border distance; tiles: owner, border distance, lift
    out = np.empty((n, 6), np.float32)
    for i in prange(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        a = idx[i, 0]
        e = 1e9
        da = (x - s[a, 0]) ** 2 + (y - s[a, 1]) ** 2 + (z - s[a, 2]) ** 2
        for q in range(1, k):
            b = idx[i, q]
            db = (x - s[b, 0]) ** 2 + (y - s[b, 1]) ** 2 + (z - s[b, 2]) ** 2
            l = np.sqrt((s[a, 0] - s[b, 0]) ** 2 + (s[a, 1] - s[b, 1]) ** 2 + (s[a, 2] - s[b, 2]) ** 2)
            v = (db - da) / (2 * l + 1e-9)
            # soft minimum rounds the corners of each cobble
            h = max(.022 - abs(e - v), 0.) / .022
            e = min(e, v) - h * h * .022 * .25
        out[i, 0] = ids[a]
        out[i, 1] = e
        out[i, 5] = np.sqrt(da)
        best, bi, be = -1e9, ids[a], 0.
        for q in range(k):
            b = idx[i, q]
            dx, dy, dz = x - s[b, 0], y - s[b, 1], z - s[b, 2]
            R = r[b] * .74
            u = (dx * f[b, 0] + dy * f[b, 1] + dz * f[b, 2]) / R
            wx = nr[b, 1] * f[b, 2] - nr[b, 2] * f[b, 1]
            wy = nr[b, 2] * f[b, 0] - nr[b, 0] * f[b, 2]
            wz = nr[b, 0] * f[b, 1] - nr[b, 1] * f[b, 0]
            w = abs(dx * wx + dy * wy + dz * wz) / R
            # Shield outline: straight sides that round into a blunt point
            if u > 0:
                ed = 1. - (abs(u / 1.18) ** 1.45 + abs(w / 1.0) ** 1.9) ** (1 / 1.8)
            else:
                ed = min(1. - w, (u + 1.9) * .6)
            if ed > 0 and u > best:
                best, bi, be = u, ids[b], ed * R
        out[i, 2] = bi
        out[i, 3] = be
        out[i, 4] = best if best > -1e8 else 0.
    return out


def srgb(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


CREAM, PINK, BLUE, LILAC, MINT = (srgb(h) for h in ('#efdcc4', '#e6c4b3', '#c6d6dd', '#d3c6d3', '#d3ddd0'))
SKIN, LINE, MAUVE, DARK = (srgb(h) for h in ('#e4d3c4', '#8a6250', '#b08f8a', '#2e1712'))
PLATE, HORN_A, HORN_B, TIP = (srgb(h) for h in ('#ecd2ae', '#c09f88', '#dfc9b1', '#f8ecda'))
CLAW, CLAW_D = srgb('#c9ad92'), srgb('#8f745f')
PEACH, PEACH_D = srgb('#e7a88a'), srgb('#c47a66')


class Skin:
    """Evaluates relief (height above the smooth form) and paint for any point."""

    def __init__(self, body):
        self.sc = Scales(body['V'], body['F'])
        t = rng.random((self.sc.n, 6))
        self.rand = t
        w = np.stack([t[:, 0] ** 1.2 * 1.3, t[:, 1] * .8, t[:, 2] ** 4 * 1.7, t[:, 3] ** 3 * 1.1, t[:, 4] ** 5 * 1.1], 1)
        w /= w.sum(1, keepdims=True)
        self.tint = (w @ np.stack([CREAM, PINK, BLUE, LILAC, MINT])) * (.87 + .22 * t[:, 5:6])

    def masks(self, p):
        op = np.where(S.eye_front(p) > 0, S.eye_opening(p), 1.)
        zm = p[:, 2] - S.mouth_z(p)
        mf = S.mouth_fade(p)
        nose = np.linalg.norm(p - S.NOSTRIL, axis=1)
        x = p[:, 0]
        eye = np.linalg.norm(p - S.EYE, axis=1) - S.EYE_R
        crown = crown_mask(p)
        # A band of raised pebbles sweeps from under the eye to the cheek spikes
        below = smoothstep(.02, -.10, p[:, 2]) * smoothstep(.45, .62, x)
        band = np.exp(-((eye - .19) / .10) ** 2) * below
        back = smoothstep(-.42, -.10, p[:, 1])
        brow = np.exp(-((eye - .10) / .06) ** 2) * smoothstep(.15, .30, p[:, 2])
        muzzle = .5 * smoothstep(-.78, -.55, p[:, 2]) * smoothstep(-.6, -.8, p[:, 1])
        a = np.maximum.reduce([crown, .95 * band, .85 * back, .7 * brow, muzzle, np.full(len(p), .30)])
        a = a * smoothstep(.045, .10, op) * smoothstep(.03, .10, eye + 9 * (S.eye_front(p) < 0))
        a = a * (1 - mf * smoothstep(.12, .03, np.abs(zm)))
        a = a * (1 - .9 * smoothstep(-1.09, -1.17, p[:, 1])) * smoothstep(.10, .15, nose)
        a = a * (1 - .75 * smoothstep(-.68, -.85, p[:, 2]) * smoothstep(.0, -.3, p[:, 1]))
        return op, zm, mf, nose, a

    def body(self, p, paint=False):
        q = p.copy()
        q[:, 0] = np.abs(q[:, 0])
        e = self.sc.query(q)
        op, zm, mf, nose, amt = self.masks(q)
        h = head_mask(q)
        size = scale_size(q)
        # Cobbled scales of the head
        gw = np.clip(size * .20, .010, .032)
        cob = smoothstep(0, 1, e[:, 1] / gw)
        dome = smoothstep(0, size * .5, e[:, 1])
        hc = (cob * .40 + dome * .60) * np.clip(size * .078, .003, .014) * amt
        # Shields on the forehead and nose bridge
        cr = crown_mask(q)
        srim = smoothstep(0, .016, e[:, 3])
        lift = np.clip((e[:, 4] + 1.2) / 2.3, 0, 1)
        hs = (srim * .35 + srim * lift * .9) * size * .085 * amt
        hc = hc * (1 - cr) + hs * cr
        # Overlapping scales of the neck and body
        rim = smoothstep(0, .013, e[:, 3])
        ht = (rim * .5 + rim * np.clip((e[:, 4] + 1.2) / 2.3, 0, 1) * .85) * size * .135
        side, row, f = plates(q, None)
        inp = smoothstep(-.006, .010, side)
        lip = smoothstep(0, .10, f)
        hp = lip * (1 - f * .85) * .075 + .012 + .02 * smoothstep(.06, .0, side) * lip
        neck = ht * (1 - inp) + hp * inp
        H = hc * h + neck * (1 - h) ** 2
        fine = vnoise(np.ascontiguousarray(q * 70.), 5) * .0005 + vnoise(np.ascontiguousarray(q * 26.), 9) * .0008
        H = H + fine
        if not paint:
            return H
        warp = np.stack([fbm(q, 5, 30 + i, 3) for i in range(3)], 1) - .5
        n1, n2 = fbm(q + warp * .3, 2.2, 1), fbm(q * [1, 1, 1] + warp * .15, 9., 4)
        stroke = fbm(q * [30, 30, 7] + warp * 3, 1., 11, 3)
        # Head paint
        tc = self.tint[e[:, 0].astype(int)]
        base = mix(SKIN, PINK, n1 * .7)
        ch = mix(base, tc, .80 * amt + .1)
        ch = ch * (1 + .13 * (dome - .55) * amt)[:, None]
        line = 1 - smoothstep(.0022, .0115 * np.clip(size / .11, .55, 1.25), e[:, 1])
        ch = mix(ch, LINE, line * amt * (.34 + .26 * n2))
        ts = self.tint[e[:, 2].astype(int)] * (.90 + .17 * lift)[:, None]
        cs = mix(base, ts, .95 * amt)
        cs = mix(cs, CREAM * 1.06, smoothstep(.040, .016, e[:, 3]) * .5 * amt)
        cs = mix(cs, LINE, (1 - smoothstep(.003, .013, e[:, 3])) * .85 * amt)
        ch = mix(ch, cs, cr)
        # Neck and body paint
        tt = self.tint[e[:, 2].astype(int)]
        cn = tt * (.80 + .24 * np.clip((e[:, 4] + .9) / 1.9, 0, 1))[:, None]
        cn = mix(cn, CREAM * 1.04, smoothstep(.034, .014, e[:, 3]) * .45)
        cn = mix(cn, LINE, (1 - smoothstep(.003, .0135, e[:, 3])) * .85)
        jit = np.sin(row * 12.9898) * 43758.5453
        jit = jit - np.floor(jit)
        cp = PLATE * (.93 + .10 * jit)[:, None] * (.78 + .26 * smoothstep(.0, .45, 1 - f))[:, None]
        cp = mix(cp, PINK * .92, smoothstep(.45, 1, f) * .4)
        cp = mix(cp, MAUVE * .85, smoothstep(.72, 1, f) * .55)
        cp = cp * (.86 + .28 * stroke)[:, None]
        cp = mix(cp, CREAM * 1.05, smoothstep(.22, .10, f) * smoothstep(.04, .10, f) * .7)
        cp = mix(cp, LINE, np.maximum(1 - smoothstep(.02, .065, f), smoothstep(.97, 1, f)) * .85)
        cp = mix(cp, LINE, (1 - smoothstep(.0, .013, np.abs(side))) * .8)
        cn = mix(cn, cp, inp)
        c = mix(cn, ch, h)
        # Painterly drift: warm and cool patches, dry-brush strokes
        c = c * (.86 + .28 * n1)[:, None] * (.93 + .14 * n2)[:, None] * (.965 + .07 * stroke)[:, None]
        c = mix(c, c * [.80, 1.0, 1.13], smoothstep(.52, .75, fbm(q, 1.7, 77, 3)) * .42)
        # Warm shade around the eyes, under the jaw and at the back of the cheeks
        eye = np.linalg.norm(q - S.EYE, axis=1) - S.EYE_R
        c = mix(c, c * MAUVE * 1.35, smoothstep(.26, .04, eye) * smoothstep(.06, .20, q[:, 0]) * (.40 + .25 * smoothstep(.55, .30, q[:, 0])))
        c = mix(c, c * [1.0, .88, .84], smoothstep(-.95, -1.2, q[:, 1]) * .45)
        c = mix(c, c * [.92, .74, .68], smoothstep(-.42, -.95, q[:, 2]) * smoothstep(-1.35, -.95, q[:, 2]) * smoothstep(-.7, .1, q[:, 1]) * .5)
        # Lids, mouth and nostrils
        top = smoothstep(-.05, .45, (q[:, 2] - S.EYE[2]) / S.EYE_R)
        # Pale lid rim, a crease above it, then the dark lash line
        ea, eb, ef = S.eye_local(q)
        rimz = smoothstep(.020, .032, op) * smoothstep(.080, .060, op)
        c = mix(c, CREAM * .93, rimz * .65)
        c = mix(c, srgb('#7d5348'), np.exp(-((np.hypot(ea / .95, eb / .82) - 1) / .035) ** 2) * .6 * top * smoothstep(.80, .45, ea) * smoothstep(-.85, -.5, ea) * (ef > 0))
        c = mix(c, DARK, smoothstep(.016 + .026 * top, .006 + .018 * top, op) * (.72 + .26 * top) * smoothstep(.10, .05, eye))
        c = mix(c, srgb('#8d5e50'), mf * smoothstep(.026, .008, np.abs(zm)))
        c = mix(c, DARK, mf * smoothstep(.012, .004, np.abs(zm)) * .75)
        no, nt, nd = S.nostril(q)
        nf = smoothstep(-.80, -.90, q[:, 1]) * smoothstep(.14, .08, np.abs(nd))
        c = mix(c, srgb('#a06c5c'), smoothstep(.030, .002, no) * nf * .65)
        c = mix(c, srgb('#a87868'), np.exp(-((no - .105) / .020) ** 2) * smoothstep(.05, .6, nt) * nf * .55)
        c = mix(c, mix(srgb('#7a4438'), srgb('#34181a'), smoothstep(.25, .8, nt)), smoothstep(.004, -.006, no) * nf)
        c = c * [.95, .94, .935]
        rough = .46 + .16 * n2 - .10 * dome * amt * h + .25 * line * h
        return H, c, rough

    def horn(self, a, p, paint=False):
        t, th = np.clip(a[:, 0], 0, 1), a[:, 1]
        wob = .16 * np.sin(th * 2 + 1.3) + .10 * np.sin(th * 3 + t * 20)
        ring = S.HORN_RINGS(t) + wob
        f = ring - np.floor(ring)
        circ = np.stack([np.cos(th) * 9, np.sin(th) * 9, t * 5], 1)
        st = fbm(circ, 1., 3, 4)
        fade = smoothstep(1, .82, t)
        H = (smoothstep(0, .13, f) * (.45 + .55 * f) * .016 + (st - .5) * .010) * fade
        if not paint:
            return H
        c = mix(HORN_A, HORN_B, smoothstep(0, .5, t) * .7 + .3 * st)
        c = mix(c, TIP, smoothstep(.55, 1, t))
        c = c * (.72 + .56 * st)[:, None] * (.86 + .22 * f)[:, None]
        c = mix(c, LINE * .75, (1 - smoothstep(.03, .15, f)) * fade * .85)
        return H, c, .42 + .2 * st

    def spike(self, a, p, paint=False):
        t, th, s = a.T
        st = fbm(np.stack([np.cos(th) * 3 + s * 7, np.sin(th) * 3, t * 3], 1), 1., 21, 4)
        H = (st - .5) * .006 * smoothstep(1, .7, t)
        if not paint:
            return H
        c = mix(HORN_B * .96, TIP, smoothstep(.1, .7, t))
        c = mix(c, PINK, smoothstep(.6, .2, t) * .35)
        c = c * (.90 + .20 * st)[:, None]
        c = mix(c, LINE, smoothstep(.34, .14, t) * .55)
        c = c * .92
        # Negative seeds are skin scales (the collar around each horn)
        k = np.abs(s).astype(int) * 7 % len(self.tint)
        sc = mix(self.tint[k], CREAM * 1.04, smoothstep(.55, .9, t) * .4) * (.80 + .20 * smoothstep(.2, .7, t))[:, None] * (.93 + .14 * st)[:, None]
        sc = mix(sc, LINE, smoothstep(.88, .985, t) * .7)
        c = np.where((s < 0)[:, None], sc, c)
        # Claws, then the bones of the wing
        cl = mix(CLAW_D, CLAW, smoothstep(.05, .75, t)) * (.80 + .36 * st)[:, None]
        cl = mix(cl, CREAM, smoothstep(.6, 1, t) * .35)
        c = np.where((s >= 1000)[:, None], cl, c)
        fi = mix(mix(SKIN, PINK, st) * .95, CREAM, .35 * smoothstep(.2, .9, t)) * (.86 + .22 * st)[:, None]
        band = np.abs(((t * 26 + .4 * st) % 1) - .5) * 2
        fi = mix(fi, LINE, smoothstep(.80, .98, band) * .30)
        c = np.where((s >= 2000)[:, None], fi, c)
        return H, c, .40 + .2 * st

    def ear(self, a, p, paint=False):
        v, close, u = a.T
        back = u > 7
        u = np.where(back, u - 10, u)
        vein = fbm(np.stack([u * 7 + v * 1.5, v * 3.2, u * 0], 1), 1., 8, 4)
        ridg = 1 - np.abs(vein * 2 - 1)
        H = ridg ** 4 * .003 * (1 - close)
        pat = self.arm(p)
        arm = smoothstep(.45, .8, close)
        H = H + arm * pat[0] * .010 * smoothstep(1, .5, v)
        if not paint:
            return H
        n = fbm(p, 6, 12)
        m = mix(PEACH, CREAM, smoothstep(.35, 1.0, v) * .55 + .2 * n)
        m = mix(m, PEACH_D, smoothstep(.55, .0, v) * .75)
        m = mix(m, PEACH_D * .9, ridg ** 5 * .35)
        m = mix(m, mix(SKIN, PINK, n), np.where(back, .55, 0.))
        skin = mix(SKIN, CREAM, pat[0]) * (.86 + .25 * n)[:, None]
        skin = mix(skin, LINE, pat[1] * .55 * smoothstep(.9, .5, v))
        c = mix(m, skin, arm)
        c = mix(c, LINE, np.exp(-((close - .42) / .10) ** 2) * .28)
        c = mix(c, LINE, smoothstep(.985, 1.0, v / np.maximum(self.edge(u), .01)) * .35)
        return H, c, .5 + .15 * n

    def wing(self, a, p, paint=False):
        v, close, u = a.T
        back = u > 7
        u = np.where(back, u - 10, u)
        # Fine veins that fan out with the fingers
        w = fbm(np.stack([u * 2.0, v * 1.6, v * 0], 1), 1., 15, 3) - .5
        vein = fbm(np.stack([u * 5 + w * 2.5, v * 2.2 + w, u * 0], 1), 1., 18, 4)
        ridg = 1 - np.abs(vein * 2 - 1)
        H = ridg ** 6 * .0035 * (1 - close)
        if not paint:
            return H
        n = fbm(p, 3.5, 12)
        c = mix(PEACH, CREAM, smoothstep(.25, .95, v + (n - .5) * .5) * .75 + .12)
        c = mix(c, PEACH_D, smoothstep(.45, .0, v) * .45)
        c = mix(c, PEACH_D * .95, ridg ** 7 * .38)
        c = mix(c, LINE, close * .30)
        c = c * (.88 + .22 * n)[:, None]
        c = mix(c, c * [.93, .88, .88], np.where(back, .5, 0.))
        return H, c, .5 + .15 * n

    @staticmethod
    def edge(u):
        i = np.clip(u.astype(int), 0, 2)
        f = u - i
        return 1 - np.array([.40, .34, .30])[i] * np.clip(4 * f * (1 - f), 0, 1) ** .8

    def arm(self, p):
        """Small free-standing cobbles for the ear's arm."""
        q = np.ascontiguousarray(p / .052)
        c = np.floor(q)
        d1, d2 = np.full(len(q), 9.), np.full(len(q), 9.)
        for i in range(27):
            o = c + np.array([i % 3 - 1, i // 3 % 3 - 1, i // 9 - 1])
            j = np.sin(o @ np.array([[12.98, 39.3, 7.1], [78.2, 11.1, 51.7], [37.7, 83.1, 21.9]])) * 43758.5
            d = np.linalg.norm(o + .2 + .6 * (j - np.floor(j)) - q, axis=1)
            d2 = np.where(d < d1, d1, np.minimum(d2, d))
            d1 = np.minimum(d1, d)
        e = d2 - d1
        return smoothstep(0, .35, e), 1 - smoothstep(.03, .16, e)

    def lid(self, a, p, paint=False):
        """Rows of tiny scales that follow the lid."""
        pat = self.arm(p * 1.1)
        H = pat[0] * .004
        if not paint:
            return H
        n = fbm(p, 6, 12)
        c = mix(SKIN * .86, PINK * .9, n)
        c = mix(c, LINE, pat[1] * .4)
        low = smoothstep(-.35, -.62, (p[:, 2] - S.EYE[2]) / S.EYE_R)
        c = mix(c, DARK, low * .85)
        return H, c, .5 + .1 * n

    def __call__(self, kind, p, a, paint=False):
        if kind == S.BODY:
            return self.body(p, paint)
        return {S.HORN: self.horn, S.SPIKE: self.spike, S.EAR: self.ear, S.LID: self.lid, S.WING: self.wing}[kind](a, p, paint)


def iris(n=1024):
    """Eye texture, polar about the pupil; the angle from the axis reaches 1.25 rad at the rim."""
    y, x = np.mgrid[0:n, 0:n]
    x, y = (x + .5) / n * 2 - 1, (y + .5) / n * 2 - 1
    r = np.hypot(x, y) * 1.25          # angle from the centre of the gaze
    th = np.arctan2(y, x)
    R = .655
    k = r / R
    ring = np.stack([np.cos(th) * 14, np.sin(th) * 14, k * 1.4], -1).reshape(-1, 3)
    fib = fbm(ring, 1., 40, 4).reshape(n, n)
    fine = fbm(ring * [3, 3, 1], 1., 60, 3).reshape(n, n)
    gold, amber, brown, pale = (srgb(h) for h in ('#eba528', '#a85a10', '#2e1205', '#ffdc7a'))
    c = mix(amber, gold, smoothstep(.35, .72, k + (fib - .5) * .35))
    c = mix(c, pale, smoothstep(.56, .72, fine) * smoothstep(.5, .8, k) * .75)
    c = c * (.62 + .76 * fib)[..., None]
    c = mix(c, gold * 1.15, smoothstep(-.05, .42, y) * smoothstep(.97, .75, k) * .65)     # light pools at the bottom
    c = mix(c, brown, smoothstep(.72, .93, k + (fib - .5) * .10) * .97)
    # Upright pupil with softly pointed ends
    pu = (np.abs(x * 1.25 / R / .41) ** 1.85 + np.abs(y * 1.25 / R / .63) ** 1.85) ** (1 / 1.85)
    c = mix(c, brown, smoothstep(1.30, .98, pu + (fib - .5) * .25) * .8)
    c = mix(c, srgb('#0b0a10') * np.ones(3), smoothstep(1.03, .97, pu))
    blue = smoothstep(1., .2, pu) * smoothstep(.15, -.35, y / R)
    c = mix(c, srgb('#4a6a96'), blue * .7)
    white = mix(srgb('#d9c8b8'), srgb('#8f6552'), smoothstep(.66, .92, r))
    c = mix(c, white, smoothstep(.985, 1.03, k))
    c = c * (1 - .80 * smoothstep(.10, -.42, y) * smoothstep(1.35, .9, k))[..., None]    # lash shadow
    return c
