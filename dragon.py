import math
import os
import sys
import time

print("art by tonynoh", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 960, 760
FONT_SIZE = 10
FPS_RECORD = 30
DURATION = 12.0
MESSAGE = "dragon "
TYPED = "soar()"
RAMP = ".,:;-=+*oO#%@"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
BG = (0, 0, 0)
SCALE = 165
CY = H * 0.52
CAM = 5.0
LIGHT = np.array([-0.4, 0.7, 0.8])
T_BODY, T_WING0, T_WING1, T_FLAP, T_ASC = 1.3, 2.8, 6.0, 5.4, 9.0

RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("dragon.py - tonynoh")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

RAMP_ARR = np.array(list(RAMP))
LETTERS = np.array([c for c in MESSAGE if c != " "])
MSG_GRID = np.array([[MESSAGE[(r * COLS + c) % len(MESSAGE)] for c in range(COLS)] for r in range(ROWS)])
rng = np.random.default_rng(11)
SETTLE = 0.12 + rng.random((ROWS, COLS)) * 0.5


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def normals(p, a=0, b=1):
    n = np.cross(np.gradient(p, axis=a), np.gradient(p, axis=b))
    return (n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)).reshape(-1, 3)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ---------------------------------------------------------------- bat wings
FAN = np.radians([35, 5, -25, -55, -85])
FLEN = np.array([1.0, 1.25, 1.2, 1.05, 0.8])
MV, MU = 240, 40
v_ = np.linspace(0, 1, MV)[:, None]
u_ = np.linspace(0, 1, MU)[None, :]
TB, RB = 40, 6
NMEM, NBON = MV * MU, 7 * TB * RB
NW = 2 * (NMEM + NBON)
W_PID = rng.integers(0, 10_000, NW)
W_JIT = rng.normal(size=(NW, 3))
SV5 = v_ * 5
J = np.minimum(np.floor(SV5).astype(int), 4)
F = SV5 - J
ru = (u_ * np.ones((MV, 1)))[..., None]
MCOL = 0.6 * (np.array([1.0, 0.96, 0.85]) * (1 - ru ** 2.5) + np.array([1.0, 0.78, 0.18]) * ru ** 2.5)
vein = np.abs(np.sin(v_ * 5 * math.pi * 3)) < 0.10
MAO = np.broadcast_to(np.where(vein & (u_ > 0.12), 0.30, 1.0), (MV, MU)).copy()
BCOL = np.tile([1.0, 0.88, 0.45], (NBON, 1))
WCOL = np.concatenate([MCOL.reshape(-1, 3), BCOL] * 2)
WAO = np.concatenate([MAO.reshape(-1), np.ones(NBON)] * 2)
TT = np.linspace(0, 1, TB)[:, None]
TH = np.linspace(0, 2 * math.pi, RB, endpoint=False)[None, :]


def wings(t):
    grow = float(ss(T_WING0, T_WING1, t))
    g = float(ss(0, 1, grow))
    ga = 0.3 + 0.7 * g
    sh = np.array([0.0, 0.0])
    el = np.array([0.45, 0.6]) * ga
    wr = np.array([1.0, 0.9]) * ga
    a0 = math.radians(-100)
    ang = a0 + (FAN - a0) * g
    ln = FLEN * 0.88 * (0.35 + 0.65 * g)
    tips = wr + ln[:, None] * np.stack([np.cos(ang), np.sin(ang)], -1)
    hip = np.array([0.10, -0.60]) * (0.3 + 0.7 * g)
    E = np.vstack([tips, hip])
    bodypt = np.array([0.10, 0.15])
    E0, E1 = E[J[:, 0]], E[J[:, 0] + 1]
    edge = E0 + (E1 - E0) * F
    anchor = np.where(J == 4, wr * (1 - F) + bodypt * F, wr * np.ones((MV, 1)))
    edge = edge + (anchor - edge) * 0.20 * np.sin(math.pi * F)
    M2 = anchor[:, None, :] + (edge - anchor)[:, None, :] * u_[..., None]
    zz = 0.05 * np.sin(math.pi * u_) * (1 + 0.3 * np.cos(v_ * 40)) * np.ones((MV, 1))
    Mp = np.concatenate([M2, zz[..., None]], -1)
    Mn = normals(Mp, 0, 1)

    bl = [(sh, el, 0.05, 0.04, 0.0), (el, wr, 0.04, 0.03, 0.0)] + \
         [(wr, tips[k], 0.03, 0.007, 0.05 * (1 if k % 2 else -1)) for k in range(5)]
    bp, bn = [], []
    for a, b, r0, r1, bow in bl:
        d = b - a
        d = d / (np.linalg.norm(d) + 1e-9)
        pp = np.array([-d[1], d[0]])
        C = a + (b - a) * TT + bow * pp * np.sin(math.pi * TT)
        r = r0 + (r1 - r0) * TT
        cx, sz = r * np.cos(TH), r * np.sin(TH)
        bp.append(np.stack([C[:, 0:1] + cx * pp[0], C[:, 1:2] + cx * pp[1], 0.07 + sz], -1))
        o = np.ones((TB, 1))
        bn.append(np.stack([np.cos(TH) * pp[0] * o, np.cos(TH) * pp[1] * o, np.sin(TH) * o], -1))
    LP = np.concatenate([Mp.reshape(-1, 3)] + [b.reshape(-1, 3) for b in bp])
    LN = np.concatenate([Mn] + [b.reshape(-1, 3) for b in bn])

    fe = float(ss(T_FLAP, T_FLAP + 1.0, t))
    ph = 2 * math.pi * (t - T_FLAP) / 2.6
    droop = math.radians(-25) * (1 - grow)
    breath = math.radians(3) * math.sin(2 * math.pi * t / 3.0) * (1 - fe)
    psi0 = math.radians(86 - 74 * float(ss(T_WING0 + 0.3, T_WING1 + 0.5, t)))

    def xf(Q):
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        r = np.hypot(x, y) / 1.9
        al = droop + breath + math.radians(7) * fe + math.radians(22) * fe * np.sin(ph - 0.9 * r)
        c, s = np.cos(al), np.sin(al)
        x2, y2 = x * c - y * s, x * s + y * c
        ps = psi0 + math.radians(9) * fe * np.sin(ph - 0.9 * r + 0.6)
        cp, sp = np.cos(ps), np.sin(ps)
        return np.stack([0.07 + x2 * cp + z * sp, 0.14 + y2, -0.30 - x2 * sp + z * cp], -1)

    P = xf(LP)
    N = xf(LP + LN * 0.01) - P
    N = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)
    p = np.concatenate([P, P * np.array([-1, 1, 1])])
    n = np.concatenate([N, N * np.array([-1, 1, 1])])
    mg = 0.30 * ss(0.7, 1, u_) * (0.6 + 0.4 * np.sin(t * 3 + v_ * 25)) * float(ss(5.0, 6.0, t))
    gl = np.concatenate([mg.reshape(-1), np.full(NBON, 0.5)] * 2)
    return p, n, WCOL, WAO, gl


# ---------------------------------------------------------------- dragon body (profile, along +z)
SN, SR = 520, 16
ks = [0.0, 0.10, 0.22, 0.34, 0.46, 0.58, 0.68, 0.78, 0.86, 0.93, 1.0]
kx = [0.60, 0.66, 0.45, 0.05, -0.30, -0.22, 0.0, 0.0, 0.05, 0.14, 0.30]
ky = [-0.70, -0.95, -1.15, -1.00, -0.65, -0.25, 0.05, 0.35, 0.50, 0.56, 0.48]
kz = [0.0, 0.0, 0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.20, 0.34, 0.50]
kr = [0.005, 0.03, 0.06, 0.10, 0.14, 0.17, 0.15, 0.085, 0.07, 0.10, 0.035]
sg = np.linspace(0, 1, SN)


def sm(a, k):
    return np.convolve(np.pad(a, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


SPINE = np.stack([sm(np.interp(sg, ks, k_), 25) for k_ in (kx, ky, kz)], -1)
SRAD = sm(np.interp(sg, ks, kr), 15)


def tube(C, r, R=8, up=np.array([0.6, 0.2, 0.77])):
    d = np.gradient(C, axis=0)
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    n1 = np.cross(d, up)
    n1 = n1 / (np.linalg.norm(n1, axis=-1, keepdims=True) + 1e-9)
    n2 = np.cross(d, n1)
    th = np.linspace(0, 2 * math.pi, R, endpoint=False)
    nn = np.cos(th)[None, :, None] * n1[:, None, :] + np.sin(th)[None, :, None] * n2[:, None, :]
    return (C[:, None, :] + r[:, None, None] * nn).reshape(-1, 3), nn.reshape(-1, 3)


WHITE, GOLD = np.array([0.97, 0.96, 0.92]), np.array([1.0, 0.8, 0.2])
BODY, BODY_N = tube(SPINE, SRAD, SR)
band = np.repeat(((np.sin(sg * 90) > 0.7) & (sg > 0.1) & (sg < 0.78)) | (sg < 0.1), SR)
BODY_COL = np.where(band[:, None], GOLD, WHITE)
BODY_G = np.where(band, 0.45, 0.30)
BODY_AO = np.full(len(BODY), 0.9)
NBODY = len(BODY)

xp, xn, xc, xg = [], [], [], []


def add(p_, n_, col_, g_):
    xp.append(p_); xn.append(n_)
    xc.append(np.broadcast_to(col_, (len(p_), 3)) if np.ndim(col_) == 1 else col_)
    xg.append(np.full(len(p_), g_) if np.ndim(g_) == 0 else g_)


tt = np.linspace(0, 1, 50)
HD = SPINE[int(0.93 * SN)]
SNOUT = SPINE[-1]
for sd in (-1, 1):
    C = HD + np.stack([sd * (0.04 + 0.14 * tt), 0.08 + 0.28 * tt, -0.10 - 0.30 * tt], -1)
    p_, n_ = tube(C, 0.03 * (1 - tt) ** 0.8 + 0.004)
    add(p_, n_, GOLD, 0.15)
    e = SPINE[int(0.945 * SN)] + np.array([sd * 0.07, 0.06, 0.01]) + rng.normal(size=(14, 3)) * 0.007
    add(e, np.tile([0, 0, 1.0], (14, 1)), np.array([1.0, 0.9, 0.3]), 1.6)
    t3 = np.linspace(0, 1, 90)
    C = SNOUT + np.stack([sd * (0.04 + 0.55 * t3), -0.03 - 0.30 * t3 + 0.07 * np.sin(9 * t3), 0.03 + 0.1 * t3], -1)
    p_, n_ = tube(C, 0.012 * (1 - t3) + 0.003, 6)
    add(p_, n_, GOLD, 0.25)
    A = np.stack([sd * (0.14 + 0.08 * tt), 0.05 - 0.33 * tt + 0.04 * np.sin(math.pi * tt), 0.12 + 0.16 * tt], -1)
    p_, n_ = tube(A, 0.045 * (1 - tt) + 0.015)
    add(p_, n_, np.where(np.repeat(tt > 0.85, 8)[:, None], GOLD, WHITE), 0.3)
# jaw
J0 = HD + np.array([0, -0.07, -0.02])
J1 = SNOUT + np.array([0, -0.12, -0.04])
p_, n_ = tube(J0 + (J1 - J0) * tt[:, None], 0.045 * (1 - tt) + 0.012)
add(p_, n_, WHITE, 0.3)
# fin along the left edge of the S
NSP = 44
ssp = np.linspace(0.08, 0.90, NSP)
ix = (ssp * (SN - 1)).astype(int)
dd = np.gradient(SPINE, axis=0)[ix]
dd = dd / (np.linalg.norm(dd, axis=-1, keepdims=True) + 1e-9)
perp = np.stack([-dd[:, 1], dd[:, 0], np.zeros(NSP)], -1)
base = SPINE[ix] + perp * SRAD[ix][:, None] * 0.9
hh = (0.06 + 0.10 * np.sin(math.pi * np.clip((ssp - 0.05) / 0.85, 0, 1)))[:, None, None]
kk = np.linspace(0, 1, 8)[None, :, None]
thh = np.linspace(0, 2 * math.pi, 6, endpoint=False)[None, None, :]
rad = 0.03 * (1 - kk) + 0.004
zh = np.array([0, 0, 1.0])
off = np.cos(thh)[..., None] * zh + np.sin(thh)[..., None] * dd[:, None, None, :]
sp_p = (base[:, None, None, :] + perp[:, None, None, :] * (hh * kk)[..., None] + rad[..., None] * off).reshape(-1, 3)
sp_n = np.broadcast_to(off, (NSP, 8, 6, 3)).reshape(-1, 3)
add(sp_p, sp_n, GOLD, 0.1)
HALO = np.concatenate(xp)
HALO_N = np.concatenate(xn)
EXTRA_COL = np.concatenate(xc)
EXTRA_G = np.concatenate(xg)
NH = len(HALO)

B_PID = rng.integers(0, 10_000, NBODY + NH)
B_JIT = rng.normal(size=(NBODY + NH, 3))

NSEED = 320
SEED_P = rng.normal(size=(NSEED, 3))
SEED_PID = rng.integers(0, 10_000, NSEED)
ND = 420
D_X = rng.uniform(-1.7, 1.7, ND)
D_Y = rng.uniform(0, 3.2, ND)
D_Z = rng.uniform(-0.9, 0.9, ND)
D_V = rng.uniform(0.08, 0.30, ND)
D_PH = rng.uniform(0, 6.28, ND)
D_PID = rng.integers(0, 10_000, ND)
Z3 = np.tile([0.0, 0.0, 1.0], (1, 1))


def scene(t):
    parts = []
    lift = float(1.7 * ss(T_ASC, T_ASC + 2.4, t) ** 1.8)
    hover = 0.045 * math.sin(2 * math.pi * t / 2.6) * float(ss(4.0, 5.5, t))
    R = rot_y(0.22 * math.sin(2 * math.pi * t / 6.0) * float(ss(3.0, 4.5, t)))
    move = np.array([0.0, hover + lift, 0.0])
    tau = max(0.0, t - (T_ASC + 0.2))
    gfade = 1 - float(ss(10.4, 11.3, t))

    # seed of light
    if 1.0 < t < 3.0:
        k = float(ss(1.0, 1.5, t)) * (1 - float(ss(1.8, 2.8, t)))
        sp = SEED_P * (0.16 * (1 - 0.7 * float(ss(1.2, 2.6, t))))
        sp = sp + np.array([0, 0.18, 0])
        fade = np.full(NSEED, k)
        parts.append((sp, np.tile([0, 0, 1.0], (NSEED, 1)), np.tile([1.0, 0.95, 0.7], (NSEED, 1)),
                      np.full(NSEED, 1.0), fade, np.ones(NSEED, bool), SEED_PID, np.full(NSEED, 1.0)))

    if t > T_BODY:
        # body + halo
        fb = float(ss(T_BODY, T_BODY + 0.7, t))
        keep = (B_PID % 100) < 100 * float(ss(T_BODY, T_BODY + 1.8, t))
        P = np.concatenate([BODY.reshape(-1, 3), HALO.reshape(-1, 3)])
        N = np.concatenate([BODY_N, HALO_N])
        C = np.concatenate([BODY_COL.reshape(-1, 3), EXTRA_COL])
        A = np.concatenate([BODY_AO.reshape(-1), np.full(NH, 1.0)])
        G = np.concatenate([BODY_G.reshape(-1), EXTRA_G])
        fade = fb * keep * gfade
        P2 = P @ R.T + move
        if tau > 0:
            P2 = P2 + B_JIT * np.array([0.22, 0.3, 0.22]) * tau ** 1.2
        fade = fade * ((B_PID % 100) < 100 - 80 * float(ss(10.2, 11.2, t)))
        fl = (B_PID % 1000) / 1000 < float(ss(T_ASC + 0.4, T_ASC + 1.6, t))
        parts.append((P2, N @ R.T, C, A, fade, fl, B_PID, G))

    if t > T_WING0:
        p, n, c, a, gl = wings(t)
        fw_ = float(ss(T_WING0, T_WING0 + 0.8, t))
        keep = (W_PID % 100) < 100 * float(ss(T_WING0, T_WING0 + 1.6, t))
        p2 = p @ R.T + move
        if tau > 0:
            p2 = p2 + W_JIT * np.array([0.25, 0.35, 0.25]) * tau ** 1.3 * 0.8
        fade = fw_ * keep * gfade * ((W_PID % 100) < 100 - 80 * float(ss(10.2, 11.2, t)))
        fl = (W_PID % 1000) / 1000 < float(ss(T_ASC + 0.3, T_ASC + 1.5, t))
        parts.append((p2, n @ R.T, c, a, fade, fl, W_PID, gl))

    if t > 2.6:
        sp_boost = 1 + 4 * float(ss(T_ASC, T_ASC + 2, t))
        y = (D_Y + D_V * (t - 2.6) * sp_boost) % 3.2 - 1.6
        x = D_X + 0.05 * np.sin(t * 0.9 + D_PH)
        pos = np.stack([x, y, D_Z], -1)
        k = float(ss(2.6, 4.0, t)) * (0.4 + 0.6 * np.sin(t * 1.5 + D_PH) ** 2)
        fade = k * (1 - float(ss(10.6, 11.4, t)))
        parts.append((pos, np.tile([0, 0, 1.0], (ND, 1)), np.tile([1.0, 0.9, 0.4], (ND, 1)),
                      np.full(ND, 1.0), fade * 0.8, np.ones(ND, bool), D_PID, np.full(ND, 0.3)))
    return parts


LIGHT_N = LIGHT / np.linalg.norm(LIGHT)
HALF = (LIGHT_N + np.array([0, 0, 1.0])) / np.linalg.norm(LIGHT_N + np.array([0, 0, 1.0]))


def rasterize(t):
    parts = scene(t)
    if not parts:
        return None
    pos, nrm, col, ao, fade, flying, pid, glow = [np.concatenate([np.asarray(a) for a in x]) for x in zip(*parts)]
    depth = pos[:, 2]
    nd = nrm[:, 2]
    nrm = np.where((nd < 0)[:, None], -nrm, nrm)
    nd = np.abs(nd)
    diff = np.maximum(nrm @ LIGHT_N, 0)
    spec = np.maximum(nrm @ HALF, 0) ** 22
    lum = (0.25 + 0.80 * diff + 0.3 * (1 - nd) ** 2) * (0.25 + 0.75 * ao) + 0.6 * glow
    dof = 0.70 + 0.30 * np.clip((depth + 0.8) / 1.6, 0, 1)
    sheen = (0.35 * spec * np.clip(ao, 0, 1))[:, None]
    rgb = (col * lum[:, None] * 1.1 + sheen) * (dof * fade)[:, None]
    lumt = np.clip((lum * (0.35 + 0.65 * col.max(1)) + 0.35 * spec * ao) * dof * fade, 0, 1)

    near = depth < CAM - 0.12
    k = CAM / np.maximum(CAM - depth, 0.1)
    c = np.floor((W / 2 + pos[:, 0] * k * SCALE) / cw).astype(int)
    r = np.floor((CY - pos[:, 1] * k * SCALE) / ch).astype(int)
    ok = near & (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS) & (fade > 0)
    idx = np.nonzero(ok)[0]
    ids = r[idx] * COLS + c[idx]
    order = np.argsort(-depth[idx], kind="stable")
    uid, first = np.unique(ids[order], return_index=True)
    win = idx[order[first]]

    n = ROWS * COLS
    Lg, Cg, Dg = np.zeros(n), np.zeros((n, 3)), np.full(n, -3.0)
    Fg, Pg = np.zeros(n, bool), np.zeros(n, int)
    Lg[uid], Cg[uid], Dg[uid], Fg[uid], Pg[uid] = lumt[win], rgb[win], depth[win], flying[win], pid[win]
    sh = (ROWS, COLS)
    return Lg.reshape(sh), Cg.reshape(sh + (3,)), Dg.reshape(sh), Fg.reshape(sh), Pg.reshape(sh)


def edge_chars(filled, D):
    F = np.where(filled, D, -3.0)
    Fp = np.pad(F, 1, constant_values=-3.0)
    nbs = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(F - nb) for nb in nbs], axis=0)
    edge = filled & (jump > 0.28) & ((jump > 1.8) | (F >= np.max(nbs, axis=0)))
    gx = (Fp[1:-1, 2:] - Fp[1:-1, :-2]) / cw
    gy = (Fp[2:, 1:-1] - Fp[:-2, 1:-1]) / ch
    a = np.degrees(np.arctan2(-gx, -gy)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, ech


def text_layer(t, gen):
    row = int(CY / ch)
    out = []
    blink = (t * 2.2) % 1 < 0.55
    c0 = COLS // 2 - len(TYPED) // 2
    if t < 0.3:
        if blink:
            out.append(("_", COLS // 2, row, (255, 235, 170)))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, (255, 235, 170)))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > 11.3 and blink:
        out.append(("_", COLS // 2, row, (255, 235, 170)))
    return out


glyph_cache = {}


def glyph(c, rgb):
    key = (c, rgb)
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = font.render(c, True, rgb)
    return s


def draw(t, gen, first_on):
    screen.fill(BG)
    blits = []
    res = rasterize(t)
    if res is not None:
        Lg, Cg, Dg, Fg, Pg = res
        filled = Lg > 0.03
        edge, ech = edge_chars(filled, Dg)
        edge &= ~Fg
        chars = RAMP_ARR[np.clip((Lg * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
        chars = np.where(Lg > 0.85, MSG_GRID, chars)
        chars = np.where(edge, ech, chars)
        chars = np.where(Fg, LETTERS[Pg % len(LETTERS)], chars)
        colr = np.where(edge[..., None], Cg * 1.2 + np.array([0.12, 0.10, 0.0]), Cg)
        if t < T_WING1:
            first_on[filled & np.isinf(first_on)] = t
            first_on[~filled] = np.inf
            glitching = filled & ~Fg & ((t - first_on) < SETTLE)
            colr = np.where(glitching[..., None], colr * 0.5 + 0.45, colr)
        else:
            glitching = np.zeros_like(filled)
        colr = (np.clip(colr, 0, 1) * 255 // 10 * 10).astype(int)
        for rr, cc in zip(*(a.tolist() for a in np.nonzero(filled))):
            c = GLITCH[gen.integers(len(GLITCH))] if glitching[rr, cc] else str(chars[rr, cc])
            rgb = tuple(colr[rr, cc].tolist())
            if c == " " or rgb == (0, 0, 0):
                continue
            blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    for c, cc, rr, rgb in text_layer(t, gen):
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    screen.blits(blits, doreturn=False)

    for div in (5, 18):
        small = pygame.transform.smoothscale(screen, (W // div, H // div))
        screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)


def main():
    gen = np.random.default_rng(5)
    first_on = np.full((ROWS, COLS), np.inf)
    start = time.perf_counter()
    frame, last_t = 0, 0.0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = frame / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        if t < last_t:
            first_on[:] = np.inf
        last_t = t

        draw(t, gen, first_on)
        pygame.display.flip()

        if RECORD:
            pygame.image.save(screen, f"{OUT_DIR}/f_{frame:04d}.png")
            if frame + 1 >= int(DURATION * FPS_RECORD):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1


if __name__ == "__main__":
    main()
