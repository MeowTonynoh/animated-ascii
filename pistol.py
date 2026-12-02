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
DURATION = 13.0
MESSAGE = "bang "
TYPED = "fire()"
RAMP = ".,:;-=+*oO#%@"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
BG = (0, 0, 0)
SCALE = 250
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
pygame.display.set_caption("gun.py - tonynoh")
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


# ---------------------------------------------------------------- pistol
SHOTS = [(4.0, 1.0), (5.2, 1.0), (5.5, 1.0), (6.6, 1.0), (6.85, 1.0), (7.1, 1.0)]
T_RELOAD = 8.0
WHITE = np.array([0.97, 0.97, 0.97])
GREY = np.array([0.80, 0.82, 0.86])
YEL = np.array([1.0, 0.80, 0.15])
DARK = np.array([0.12, 0.12, 0.14])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rodrigues(w):
    ang = np.linalg.norm(w)
    if ang < 1e-9:
        return np.eye(3)
    k = w / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def sm(a, k):
    return np.convolve(np.pad(a, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def box(size, step=0.013):
    P, N = [], []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        n1, n2 = max(2, int(size[o[0]] / step)), max(2, int(size[o[1]] / step))
        U, V = np.meshgrid(np.linspace(-.5, .5, n1) * size[o[0]], np.linspace(-.5, .5, n2) * size[o[1]], indexing="ij")
        for sg in (-1, 1):
            p = np.zeros(U.shape + (3,))
            p[..., o[0]], p[..., o[1]], p[..., ax] = U, V, sg * size[ax] / 2
            n = np.zeros_like(p)
            n[..., ax] = sg
            P.append(p.reshape(-1, 3))
            N.append(n.reshape(-1, 3))
    return np.concatenate(P), np.concatenate(N)


def tube(C, r, R=8, up=np.array([0.6, 0.2, 0.77])):
    d = np.gradient(C, axis=0)
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    n1 = np.cross(d, up)
    n1 = n1 / (np.linalg.norm(n1, axis=-1, keepdims=True) + 1e-9)
    n2 = np.cross(d, n1)
    th = np.linspace(0, 2 * math.pi, R, endpoint=False)
    nn = np.cos(th)[None, :, None] * n1[:, None, :] + np.sin(th)[None, :, None] * n2[:, None, :]
    return (C[:, None, :] + r[:, None, None] * nn).reshape(-1, 3), nn.reshape(-1, 3)


G_P, G_N, G_C, G_A, G_G, G_ID = [], [], [], [], [], []


def put(P, N, C, A, G, gid):
    n = len(P)
    G_P.append(P)
    G_N.append(N)
    G_C.append(np.tile(C, (n, 1)) if np.ndim(C) == 1 else C)
    G_A.append(np.full(n, A) if np.ndim(A) == 0 else A)
    G_G.append(np.full(n, G) if np.ndim(G) == 0 else G)
    G_ID.append(np.full(n, gid))


Rg = rotz(math.radians(-14))
Tg = np.array([-0.50, -0.36, 0.0])

# slide
P, N = box((1.30, 0.26, 0.20))
P = P + np.array([0.10, 0.20, 0.0])
x, y = P[:, 0], P[:, 1]
side = np.abs(N[:, 2]) > 0.5
C, A, Gl = np.tile(WHITE, (len(P), 1)), np.ones(len(P)), np.zeros(len(P))
A[side & (x < -0.28) & (np.sin(x * 70) > 0.3)] = 0.6
st = side & (np.abs(y - 0.20) < 0.018) & (x > -0.2)
C[st], Gl[st] = YEL, 0.12
port = side & (N[:, 2] > 0) & (x > -0.10) & (x < 0.22) & (y > 0.20) & (y < 0.31)
C[port], A[port] = DARK, 0.5
put(P, N, C, A, Gl, 1)
Ct = np.stack([np.linspace(0.45, 0.91, 30), np.full(30, 0.20), np.zeros(30)], -1)
P, N = tube(Ct, np.full(30, 0.048), 10)
put(P, N, GREY, 0.9, 0.0, 0)
for sz, c, col_, g_ in [((0.06, 0.07, 0.04), (0.68, 0.365, 0), WHITE, 0.0),
                        ((0.02, 0.02, 0.045), (0.70, 0.375, 0), YEL, 0.4),
                        ((0.07, 0.06, 0.10), (-0.47, 0.36, 0), WHITE, 0.0)]:
    P, N = box(sz, 0.008)
    put(P + np.array(c), N, col_, 1.0, g_, 1)
# frame
P, N = box((1.05, 0.16, 0.17))
put(P + np.array([0.02, 0.02, 0.0]), N, WHITE * 0.93, 1.0, 0.0, 0)
# grip
P, N = box((0.30, 0.74, 0.20))
side = np.abs(N[:, 2]) > 0.5
A = np.ones(len(P))
A[side & ((np.floor(P[:, 0] * 40) + np.floor(P[:, 1] * 40)) % 2 == 0)] = 0.65
put(P @ Rg.T + Tg, N @ Rg.T, np.array([0.88, 0.90, 0.94]), A, 0.0, 0)
# trigger guard + trigger
kp = np.array([(0.28, -0.05), (0.30, -0.22), (0.05, -0.28), (-0.22, -0.22), (-0.30, -0.10)])
t2 = np.linspace(0, 1, 60)
tp = np.linspace(0, 1, 5)
Cg = np.stack([sm(np.interp(t2, tp, kp[:, 0]), 7), sm(np.interp(t2, tp, kp[:, 1]), 7), np.zeros(60)], -1)
P, N = tube(Cg, np.full(60, 0.022), 8)
put(P, N, WHITE, 1.0, 0.0, 0)
Ctr = np.stack([np.linspace(0.0, -0.03, 14), np.linspace(-0.02, -0.17, 14), np.zeros(14)], -1)
P, N = tube(Ctr, np.full(14, 0.022), 8)
put(P, N, YEL, 1.0, 0.12, 0)

# magazine (grip-local frame)
MB_P, MB_N = box((0.26, 0.64, 0.16))
MB_P = MB_P + np.array([0, -0.02, 0])
MP_P, MP_N = box((0.32, 0.07, 0.21))
MP_P = MP_P + np.array([0, -0.38, 0])
MAG_P = np.concatenate([MB_P, MP_P])
MAG_N = np.concatenate([MB_N, MP_N])
MAG_C = np.concatenate([np.tile(GREY, (len(MB_P), 1)), np.tile(YEL, (len(MP_P), 1))])
MAG_G = np.concatenate([np.zeros(len(MB_P)), np.full(len(MP_P), 0.1)])
RP, RN, RC = [], [], []
for (rx, ry, rz_) in [(-0.05, 0.38, 0.03), (0.05, 0.35, -0.03), (0.0, 0.32, 0.0)]:
    Cr = np.stack([np.full(10, rx), np.linspace(ry, ry + 0.13, 10), np.full(10, rz_)], -1)
    p_, n_ = tube(Cr, np.full(10, 0.034), 8)
    RP.append(p_)
    RN.append(n_)
    c_ = np.tile(YEL, (len(p_), 1))
    c_[-16:] = [1.0, 0.95, 0.65]
    RC.append(c_)
DMAG_P = np.concatenate([MAG_P] + RP)
DMAG_N = np.concatenate([MAG_N] + RN)
DMAG_C = np.concatenate([MAG_C] + RC)
DMAG_G = np.concatenate([MAG_G] + [np.full(len(p_), 0.15) for p_ in RP])

GP = np.concatenate(G_P)
GN = np.concatenate(G_N)
GC = np.concatenate(G_C)
GA = np.concatenate(G_A)
GG = np.concatenate(G_G)
GID = np.concatenate(G_ID)
NG, NMAG = len(GP), len(MAG_P)
GP_ALL_C = np.concatenate([GC, MAG_C])
GP_ALL_G = np.concatenate([GG, MAG_G])
GP_ALL_A = np.concatenate([GA, np.ones(NMAG)])
G_PID = rng.integers(0, 10_000, NG + NMAG)
G_JIT = rng.normal(size=(NG + NMAG, 3))
ALLX = np.concatenate([GP[:, 0], (MAG_P @ Rg.T + Tg)[:, 0]])
DS = np.clip(0.75 * (ALLX + 0.65) / 1.56 + 0.25 * (G_PID % 101) / 101, 0, 1)
ALLP = np.concatenate([GP, MAG_P @ Rg.T + Tg])
DR0 = np.hypot(ALLP[:, 0] - 0.1, ALLP[:, 1] + 0.1)
DTH0 = np.arctan2(ALLP[:, 1] + 0.1, ALLP[:, 0] - 0.1)
DRN = DR0 / DR0.max()
DZ0 = ALLP[:, 2]
CC = np.array([0.1, -0.1, 0.0])
NCR, NBU = 260, 700
CORE_G = rng.normal(size=(NCR, 3))
BD = rng.normal(size=(NBU, 3))
BD = BD / np.linalg.norm(BD, axis=1, keepdims=True) * np.array([1.0, 1.0, 0.6])
BSP = 1.0 + 2.2 * rng.random(NBU)
PID_CR, PID_BU = rng.integers(0, 10_000, NCR), rng.integers(0, 10_000, NBU)
RG2_A = np.linspace(0, 2 * math.pi, 420, endpoint=False)
PID_RG2 = rng.integers(0, 10_000, 420)
DR1, DR2, DR3 = rng.random(NG + NMAG), rng.random(NG + NMAG), rng.random(NG + NMAG)

# debris
CASE_C = np.stack([np.linspace(-0.05, 0.05, 10), np.zeros(10), np.zeros(10)], -1)
CASE_P, CASE_N = tube(CASE_C, np.full(10, 0.032), 8)
CASE_COL = np.tile(YEL, (len(CASE_P), 1))
DEB = []
for i, (ts, s) in enumerate(SHOTS):
    rr = np.random.default_rng(100 + i)
    DEB.append(dict(P=CASE_P, N=CASE_N, C=CASE_COL, G=0.25, R0=np.eye(3), p0=np.array([0.0, 0.28, 0.10]),
                    v=np.array([-0.5 + 0.25 * rr.random(), 1.5 + 0.4 * rr.random(), 0.9 + 0.4 * rr.random()]),
                    w=rr.normal(size=3) * 10, t0=ts, life=2.0))
DEB.append(dict(P=DMAG_P, N=DMAG_N, C=DMAG_C, G=DMAG_G, R0=Rg, p0=Tg.copy(), v=np.array([-0.35, -0.5, 0.25]),
                w=np.array([0.5, 0.0, -2.5]), t0=T_RELOAD, life=2.4))

# fx randoms
MUZ = np.array([0.92, 0.20, 0.0])
NFL = 900
FL_U, FL_A = rng.random(NFL), rng.random(NFL) * 2 * math.pi
FL_R, FL_K = rng.random(NFL) ** 0.5, rng.random(NFL) < 0.4
FL_SP = rng.integers(0, 8, NFL)
FL_N = rng.normal(size=(NFL, 3)) * 0.015
NT = 80
T_U = rng.random(NT)
T_N = rng.normal(size=(NT, 2)) * 0.012
NRG = 90
RG_A = np.linspace(0, 2 * math.pi, NRG, endpoint=False)
NSM = 140
SM_V = np.stack([0.5 + 1.0 * rng.random((len(SHOTS), NSM)), 0.25 + 0.7 * rng.random((len(SHOTS), NSM)),
                 rng.normal(size=(len(SHOTS), NSM)) * 0.45], -1)
ND = 70
D_X = rng.uniform(-1.9, 1.9, ND)
D_Y = rng.uniform(0, 3.2, ND)
D_Z = rng.uniform(-0.9, 0.9, ND)
D_V = rng.uniform(0.08, 0.30, ND)
D_PH = rng.uniform(0, 6.28, ND)
D_PID = rng.integers(0, 10_000, ND)
PID_FL = rng.integers(0, 10_000, NFL)
PID_T = rng.integers(0, 10_000, NT)
PID_RG = rng.integers(0, 10_000, NRG)
PID_SM = rng.integers(0, 10_000, NSM)
PIV = np.array([-0.5, -0.3, 0.0])
C0 = np.array([0.1, 0.0, 0.0])
OFF = np.array([-0.62, -0.05, 0.0])


def flash_pts(s):
    L = 0.50 * s
    cone = ~FL_K
    th = FL_SP * math.pi / 4
    x = np.where(cone, FL_U * L, FL_U * L * 1.1 * np.cos(th))
    y = np.where(cone, FL_R * (0.03 + 0.13 * (1 - FL_U) ** 0.6) * s * np.cos(FL_A), FL_U * L * 0.8 * np.sin(th))
    z = np.where(cone, FL_R * (0.03 + 0.13 * (1 - FL_U) ** 0.6) * s * np.sin(FL_A), 0.0)
    p = MUZ + np.stack([x, y, z], -1) + FL_N
    c = np.where((FL_U < 0.3)[:, None], np.array([1.0, 1.0, 0.9]), np.array([1.0, 0.85, 0.2]))
    return p, c


def scene(t):
    parts = []
    kick, rs, fl = 0.0, 0.0, 0.0
    for ts, s in SHOTS:
        dt = t - ts
        if dt >= 0:
            kick += float(ss(0, 0.04, dt) * (1 - ss(0.04, 0.30, dt))) * s ** 0.5
            rs += float(ss(0, 0.03, dt) * (1 - ss(0.05, 0.20, dt)))
            fl += math.exp(-dt / 0.06) * s
    rs += float(ss(9.3, 9.5, t) * (1 - ss(9.55, 9.75, t)))
    kick, rs = min(kick, 1.4), min(rs, 1.0)
    R = rot_x(0.10) @ rot_y(-0.40 + 0.05 * math.sin(t * 0.8))
    shake = np.zeros(3)
    for i, (ts, s) in enumerate(SHOTS):
        dt = t - ts
        if 0 <= dt < 0.4:
            shake += 0.045 * s * math.exp(-dt * 14) * math.sin(dt * 80) * np.array([1.0, 0.6 * (-1) ** i, 0])
    Rk = rotz(0.15 * kick)

    def kt(P):
        return (P - PIV) @ Rk.T + PIV + np.array([-0.07 * kick, 0, 0])

    def GW(P):
        return (P - C0) @ R.T + C0 + OFF + shake

    fin = float(ss(1.4, 3.2, t))
    gout = 0.0
    if fin > 0.01:
        P = GP.copy()
        P[GID == 1, 0] -= 0.30 * rs
        vis = 1.0
        off = 0.0
        if T_RELOAD <= t < 8.7:
            vis = 0.0
        elif t >= 8.7:
            off = -0.9 * (1 - float(ss(8.7, 9.2, t)))
        Pm = (MAG_P + np.array([0, off, 0])) @ Rg.T + Tg
        Pg = kt(np.concatenate([P, Pm]))
        Ng = np.concatenate([GN, MAG_N @ Rg.T]) @ Rk.T
        Pg = Pg + G_JIT * (1 - fin) ** 2 * 1.2 + np.array([0, 0.35 * gout, 0])
        keep = ((G_PID % 100) < 100 * min(1.0, fin * 1.3)) & ((G_PID % 100) < 100 - 100 * gout)
        fade = keep.astype(float)
        fade[NG:] *= vis
        gl = GP_ALL_G + 0.35 * min(fl, 1.5)
        colg, flyg = GP_ALL_C, np.zeros(NG + NMAG, bool)
        if t > 9.8:
            age = t - (9.95 + 0.6 * DS)
            on = age > 0
            a_ = np.maximum(age, 0)
            samp = DR3 < 0.18
            e = ss(0, 1.15, a_) ** 1.4
            th = DTH0 + (2.5 + 4.0 * (1 - DRN)) * a_
            r = DR0 * (1 - e) * (1 + 0.25 * np.sin(np.minimum(a_, 0.5) * math.pi / 0.5))
            Pp = np.stack([CC[0] + r * np.cos(th), CC[1] + 0.85 * r * np.sin(th),
                           DZ0 * (1 - e) + 0.1 * np.sin(th * 2) * (1 - e)], -1)
            mv = on & samp
            Pg = np.where(mv[:, None], Pp, Pg)
            fade = fade * np.where(on, np.where(samp, 1 - ss(1.0, 1.2, a_), 1 - ss(0.0, 0.15, a_)), 1.0)
            edge = (age > -0.12) & (age < 0.18)
            cm = np.clip(r / DR0.max(), 0, 1)[:, None]
            colp = np.array([1.0, 1.0, 0.85]) * (1 - cm) + np.array([1.0, 0.82, 0.15]) * cm
            colg = np.where(edge[:, None], np.array([1.0, 0.95, 0.6]), np.where(mv[:, None], colp, GP_ALL_C))
            gl = gl + np.where(edge, 1.0, 0.0) + np.where(mv, 0.4 + 0.8 * (1 - cm[:, 0]), 0.0)
            flyg = mv & (a_ > 0.1)
        parts.append((GW(Pg), Ng @ R.T, colg, GP_ALL_A, fade, flyg, G_PID, gl))

    for i, (ts, s) in enumerate(SHOTS):
        dt = t - ts
        if dt < 0:
            continue
        if dt < 0.12:
            p, c = flash_pts(s)
            parts.append((GW(kt(p)), np.tile([0, 0, 1.0], (NFL, 1)), c, np.ones(NFL), np.full(NFL, 1 - dt / 0.12),
                          np.zeros(NFL, bool), PID_FL, np.full(NFL, 0.45)))
        if dt < 0.45:
            xb = MUZ[0] + 9.0 * dt - 0.9 * T_U
            p = np.stack([xb, MUZ[1] + T_N[:, 0], T_N[:, 1]], -1)
            f = (xb > MUZ[0] + 0.03) * (1 - ss(0.3, 0.45, dt))
            c = np.where((T_U < 0.25)[:, None], np.array([1.0, 1.0, 0.8]), np.array([1.0, 0.85, 0.25]))
            parts.append((GW(kt(p)), np.tile([0, 0, 1.0], (NT, 1)), c, np.ones(NT), f,
                          np.zeros(NT, bool), PID_T, np.full(NT, 1.0)))
        if dt < 0.24:
            rr = 0.08 + 2.2 * dt
            p = np.stack([np.full(NRG, MUZ[0] + 0.03 + 2.0 * dt), MUZ[1] + rr * np.cos(RG_A), rr * np.sin(RG_A)], -1)
            parts.append((GW(kt(p)), np.tile([0, 0, 1.0], (NRG, 1)), np.tile([1.0, 0.9, 0.5], (NRG, 1)), np.ones(NRG),
                          np.full(NRG, 1 - dt / 0.24), np.zeros(NRG, bool), PID_RG, np.full(NRG, 0.8)))
        if dt < 1.8:
            v = SM_V[i]
            p = MUZ + v * ((1 - math.exp(-2.2 * dt)) / 2.2) + np.array([0, 0.25 * dt * dt, 0])
            f = (1 - dt / 1.8) * float(ss(0.02, 0.10, dt))
            parts.append((GW(p), np.tile([0, 0, 1.0], (NSM, 1)), np.tile([0.9, 0.9, 0.92], (NSM, 1)), np.ones(NSM),
                          np.full(NSM, f), np.zeros(NSM, bool), PID_SM, np.full(NSM, 0.25)))

    if 10.4 <= t < 11.4:
        k = float(ss(10.4, 11.4, t))
        pc = CC + CORE_G * (0.16 * (1 - 0.85 * k))
        parts.append((GW(pc), np.tile([0, 0, 1.0], (NCR, 1)), np.tile([1.0, 1.0, 0.9], (NCR, 1)), np.ones(NCR),
                      np.full(NCR, k), np.zeros(NCR, bool), PID_CR, np.full(NCR, 0.6 + 1.4 * k)))
    if t >= 11.4:
        dt = t - 11.4
        if dt < 1.3:
            pb = CC + BD * BSP[:, None] * (dt ** 0.75)
            cb = np.where((BSP < 2.2)[:, None], np.array([1.0, 0.95, 0.6]), np.array([1.0, 0.8, 0.15]))
            parts.append((GW(pb), np.tile([0, 0, 1.0], (NBU, 1)), cb, np.ones(NBU), np.full(NBU, 1 - float(ss(0.3, 1.2, dt))),
                          np.ones(NBU, bool), PID_BU, np.full(NBU, 0.7 * (1 - min(dt, 1.0)))))
        if dt < 0.16:
            pf = CC + BD[:250] * (0.1 + 1.6 * dt)
            parts.append((GW(pf), np.tile([0, 0, 1.0], (250, 1)), np.tile([1.0, 1.0, 0.9], (250, 1)), np.ones(250),
                          np.full(250, 1 - dt / 0.16), np.zeros(250, bool), PID_BU[:250], np.full(250, 1.6)))
        for dl in (0.0, 0.14):
            d2 = dt - dl
            if 0 <= d2 < 0.9:
                rr = 0.2 + 3.0 * d2 ** 0.8
                p = np.stack([CC[0] + rr * np.cos(RG2_A), CC[1] + 0.8 * rr * np.sin(RG2_A), np.zeros(420)], -1)
                parts.append((GW(p), np.tile([0, 0, 1.0], (420, 1)), np.tile([1.0, 0.9, 0.45], (420, 1)), np.ones(420),
                              np.full(420, 1 - d2 / 0.9), np.zeros(420, bool), PID_RG2, np.full(420, 0.8)))
    for dl in (0.0,):
        dt = t - 9.9 - dl
        if 0 <= dt < 0.8:
            rr = 0.15 + 2.6 * dt
            p = np.stack([0.1 + rr * np.cos(RG_A), -0.1 + 0.7 * rr * np.sin(RG_A), np.zeros(NRG)], -1)
            parts.append((GW(p), np.tile([0, 0, 1.0], (NRG, 1)), np.tile([1.0, 0.9, 0.4], (NRG, 1)), np.ones(NRG),
                          np.full(NRG, 1 - dt / 0.8), np.zeros(NRG, bool), PID_RG, np.full(NRG, 0.8)))

    for d in DEB:
        dt = t - d["t0"]
        if 0 <= dt < d["life"]:
            Rt = rodrigues(d["w"] * dt) @ d["R0"]
            pos = d["p0"] + d["v"] * dt + np.array([0, -4.0 * dt * dt, 0])
            Pd = d["P"] @ Rt.T + pos
            n = len(Pd)
            parts.append((GW(Pd), d["N"] @ Rt.T @ R.T, d["C"], np.ones(n), np.full(n, 1 - float(ss(d["life"] - 0.4, d["life"], dt))),
                          np.zeros(n, bool), np.arange(n) * 7 % 10_000, np.broadcast_to(np.asarray(d["G"], float), (n,)).copy()))

    if t > 2.5:
        y = (D_Y + D_V * (t - 2.5)) % 3.2 - 1.6
        pos = np.stack([D_X + 0.05 * np.sin(t * 0.9 + D_PH), y, D_Z], -1)
        k = float(ss(2.5, 4.0, t)) * (1 - float(ss(11.4, 12.3, t))) * (0.4 + 0.6 * np.sin(t * 1.5 + D_PH) ** 2)
        parts.append((pos, np.tile([0, 0, 1.0], (ND, 1)), np.tile([1.0, 0.9, 0.5], (ND, 1)), np.ones(ND),
                      np.full(ND, 0.0) + k * 0.35, np.ones(ND, bool), D_PID, np.full(ND, 0.3)))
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
            out.append(("_", COLS // 2, row, (255, 240, 190)))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, (255, 240, 190)))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > 12.5 and blink:
        out.append(("_", COLS // 2, row, (255, 240, 190)))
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
        chars = np.where(Lg > 0.985, MSG_GRID, chars)
        chars = np.where(edge, ech, chars)
        chars = np.where(Fg, LETTERS[Pg % len(LETTERS)], chars)
        colr = np.where(edge[..., None], Cg * 1.2 + np.array([0.10, 0.10, 0.06]), Cg)
        if t < 3.4:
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
