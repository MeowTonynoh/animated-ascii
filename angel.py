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
MESSAGE = "ascend "
TYPED = "ascend()"
RAMP = ".,:;-=+*oO#%@"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
BG = (0, 0, 0)
SCALE = 190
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
pygame.display.set_caption("angel.py - tonynoh")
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


# ---------------------------------------------------------------- feathers
CFG = [(26, 1.00, 0.090, 0.000, (0.80, 0.88, 1.00)),
       (24, 0.60, 0.085, 0.035, (0.92, 0.94, 1.00)),
       (22, 0.34, 0.072, 0.070, (1.00, 0.96, 0.88))]
FS = np.concatenate([np.linspace(0.03, 1, c[0]) for c in CFG])
FL = np.concatenate([np.full(c[0], c[1]) for c in CFG])
FWID = np.concatenate([np.full(c[0], c[2]) for c in CFG])
FZ = np.concatenate([np.full(c[0], c[3]) for c in CFG])
FTINT = np.concatenate([np.tile(c[4], (c[0], 1)) for c in CFG])
NF = len(FS)
FU, FW = 26, 9
fu = np.linspace(0, 1, FU)[None, :, None]
fw = np.linspace(-1, 1, FW)[None, None, :]
PROF = np.sqrt(np.clip(1 - fu ** 3, 0, 1)) * np.minimum(1, fu * 7 + 0.25)
SH = (NF, FU, FW)

rach = np.broadcast_to(np.abs(fw) < 0.11, SH)
uu = fu[..., None]
col = (np.array([0.70, 0.80, 1.0]) * (1 - uu) + uu) * FTINT[:, None, None, :]
rim = (ss(0.86, 1.0, fu) * 0.45)[..., None]
col = col * (1 - rim) + np.array([1.0, 0.88, 0.55]) * rim
WCOL = np.where(rach[..., None], np.array([1.0, 0.95, 0.8]), np.broadcast_to(col, SH + (3,)))
WAO = (0.70 + 0.30 * (0.5 + 0.5 * np.cos(fu * 38 - np.abs(fw) * 10))) * (0.6 + 0.4 * ss(0, 0.3, fu))
WAO = np.where(rach, 1.2, np.broadcast_to(WAO, SH))
S3 = FS[:, None, None]
NW = 2 * NF * FU * FW
W_PID = rng.integers(0, 10_000, NW)
W_JIT = rng.normal(size=(NW, 3))


def wings(t):
    grow = float(ss(T_WING0, T_WING1, t))
    ga = 0.3 + 0.7 * ss(0.0, 0.7, grow)
    g = ss(0, 1, grow * 1.7 - 0.7 * S3)
    phi0 = math.radians(-100)
    phi = phi0 + (np.radians(-104 + 78 * S3 ** 0.9) - phi0) * g
    L = (0.55 + 1.05 * np.sin(np.clip(S3, 0, 1) * 2.1) ** 1.2) * FL[:, None, None] * (0.3 + 0.7 * g) * 0.92
    ax, ay = 1.05 * S3 * ga, 0.95 * np.sin(1.3 * S3) * ga
    off = fw * FWID[:, None, None] * PROF
    ca, sa = np.cos(phi), np.sin(phi)
    x = ax + ca * fu * L - sa * off + 0.07 * L * fu ** 2
    y = ay + sa * fu * L + ca * off - 0.11 * L * fu ** 2
    z = FZ[:, None, None] + 0.05 * np.sin(math.pi * fu) + 0.03 * fw ** 2 * PROF
    x, y, z = [np.broadcast_to(a, SH) for a in (x, y, z)]

    fe = float(ss(T_FLAP, T_FLAP + 1.0, t))
    ph = 2 * math.pi * (t - T_FLAP) / 2.6
    r = np.hypot(x, y) / 1.8
    wave = np.sin(ph - 0.9 * r)
    droop = math.radians(-25) * (1 - grow)
    breath = math.radians(3) * math.sin(2 * math.pi * t / 3.0) * (1 - fe)
    alpha = droop + breath + math.radians(7) * fe + math.radians(20) * fe * wave
    c, s = np.cos(alpha), np.sin(alpha)
    x2, y2 = x * c - y * s, x * s + y * c
    psi = math.radians(86 - 74 * float(ss(T_WING0 + 0.3, T_WING1 + 0.5, t))) \
        + math.radians(9) * fe * np.sin(ph - 0.9 * r + 0.6)
    cp, sp = np.cos(psi), np.sin(psi)
    X = 0.07 + x2 * cp + z * sp
    Y = 0.14 + y2
    Z = -0.06 - x2 * sp + z * cp
    P = np.stack([X, Y, Z], -1)
    N = normals(P, 1, 2)
    Pm = P * np.array([-1, 1, 1])
    p = np.concatenate([P.reshape(-1, 3), Pm.reshape(-1, 3)])
    n = np.concatenate([N, N * np.array([-1, 1, 1])])
    cl = np.concatenate([WCOL.reshape(-1, 3)] * 2)
    ao = np.concatenate([WAO.reshape(-1)] * 2)
    pos_s = np.broadcast_to(S3, SH)
    shim = 0.22 * np.exp(-(((pos_s - ((t * 0.5) % 1.5 - 0.25)) / 0.09) ** 2)) * float(ss(5.0, 6.0, t))
    gl = np.concatenate([shim.reshape(-1)] * 2)
    return p, n, cl, ao, gl


# ---------------------------------------------------------------- body / halo
BU, BV = 170, 64
by = np.linspace(-0.95, 0.57, BU)
ky = [-0.95, -0.8, -0.5, -0.2, 0.0, 0.18, 0.26, 0.31, 0.345, 0.40, 0.47, 0.53, 0.57]
kr = [0.26, 0.22, 0.14, 0.085, 0.09, 0.13, 0.10, 0.04, 0.05, 0.10, 0.115, 0.08, 0.0]
br = np.interp(by, ky, kr)
br = np.convolve(np.pad(br, 6, mode="edge"), np.ones(13) / 13, mode="valid")
ba = np.linspace(0, 2 * math.pi, BV)
fold = 1 + 0.07 * np.cos(ba * 7)[None, :] * np.clip((0.1 - by) / 0.8, 0, 1)[:, None]
BODY = np.stack(np.broadcast_arrays(br[:, None] * fold * np.cos(ba)[None, :], by[:, None],
                                    br[:, None] * fold * np.sin(ba)[None, :]), -1)
skin, robe = np.array([1.0, 0.86, 0.72]), np.array([0.96, 0.93, 0.86])
BODY_COL = np.where((by > 0.33)[:, None, None], skin, robe) * np.ones((BU, BV, 1))
BODY_COL[np.abs(by + 0.05) < 0.02] = [1.0, 0.8, 0.3]
BODY_AO = (0.78 + 0.22 * (0.5 + 0.5 * np.cos(ba * 7)))[None, :] * np.ones((BU, 1))
BODY_N = normals(BODY)
NBODY = BU * BV

HN, HM = 220, 10
ha = np.linspace(0, 2 * math.pi, HN)[:, None]
hb = np.linspace(0, 2 * math.pi, HM)[None, :]
hx = (0.17 + 0.016 * np.cos(hb)) * np.cos(ha)
hz = (0.17 + 0.016 * np.cos(hb)) * np.sin(ha)
hy = 0.016 * np.sin(hb) * np.ones_like(ha)
tc, ts = math.cos(0.28), math.sin(0.28)
HALO = np.stack(np.broadcast_arrays(hx, 0.74 + hy * tc - hz * ts, hy * ts + hz * tc), -1)
HALO_N = normals(HALO)
NH = HN * HM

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
        parts.append((sp, np.tile([0, 0, 1.0], (NSEED, 1)), np.tile([0.85, 0.95, 1.0], (NSEED, 1)),
                      np.full(NSEED, 1.0), fade, np.ones(NSEED, bool), SEED_PID, np.full(NSEED, 1.0)))

    if t > T_BODY:
        # body + halo
        fb = float(ss(T_BODY, T_BODY + 0.7, t))
        keep = (B_PID % 100) < 100 * float(ss(T_BODY, T_BODY + 1.8, t))
        P = np.concatenate([BODY.reshape(-1, 3), HALO.reshape(-1, 3)])
        N = np.concatenate([BODY_N, HALO_N])
        C = np.concatenate([BODY_COL.reshape(-1, 3), np.tile([1.0, 0.82, 0.3], (NH, 1))])
        A = np.concatenate([BODY_AO.reshape(-1), np.full(NH, 1.0)])
        G = np.concatenate([np.zeros(NBODY), np.full(NH, 0.55)])
        fade = fb * keep * gfade
        P2 = P @ R.T + move
        P2[NBODY:, 1] += 0.012 * math.sin(2 * math.pi * t / 3.2)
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
        parts.append((pos, np.tile([0, 0, 1.0], (ND, 1)), np.tile([0.85, 0.93, 1.0], (ND, 1)),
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
            out.append(("_", COLS // 2, row, (220, 230, 255)))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, (220, 230, 255)))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > 11.3 and blink:
        out.append(("_", COLS // 2, row, (220, 230, 255)))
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
        colr = np.where(edge[..., None], Cg * 1.2 + np.array([0.08, 0.10, 0.16]), Cg)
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
