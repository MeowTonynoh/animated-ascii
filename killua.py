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
TYPED = "yawn()"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
RAMP = np.array(list(" .,:;-~=+*x#%@"))
T_REV, T_END = 1.4, 9.6
YAWNS = [(3.6, 5.6), (6.8, 8.8)]
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(HERE, "killua.jpg"))

RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("yawn.py - tonynoh")
FN = "consolas,menlo,dejavusansmono,liberationmono,couriernew"
fonts = {s: pygame.font.SysFont(FN, s, bold=True) for s in (FONT_SIZE, 14, 20, 28)}
font = fonts[FONT_SIZE]
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

src = pygame.image.load(IMG).convert()
iw, ih = src.get_size()
sc = min(W * 0.92 / iw, H * 0.94 / ih)
dw, dh = iw * sc, ih * sc
x0, y0 = (W - dw) / 2, (H - dh) / 2
tex = pygame.transform.smoothscale(src, (int(dw / cw * 2), int(dh / ch * 2)))
TEX = np.transpose(pygame.surfarray.array3d(tex), (1, 0, 2)).astype(float) / 255
U, V = np.meshgrid(((np.arange(COLS) + 0.5) * cw - x0) / dw, ((np.arange(ROWS) + 0.5) * ch - y0) / dh)
INSIDE = (U >= 0) & (U <= 1) & (V >= 0) & (V <= 1)
rng = np.random.default_rng(7)
RND = rng.random((ROWS, COLS))
R2, R3, R4 = rng.random((ROWS, COLS)), rng.random((ROWS, COLS)), rng.random((ROWS, COLS))
PH = rng.random((ROWS, COLS)) * 6.28
TR = T_REV + 1.9 * (0.7 * V + 0.3 * U) + 0.2 * RND
DLY = T_END + 1.1 * V + 0.3 * RND
ND = 60
D_P = rng.random((ND, 2))
D_V = rng.uniform(8, 24, ND)
D_PH = rng.uniform(0, 6.28, ND)


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def samp(A, u, v):
    h, w = A.shape[:2]
    x, y = np.clip(u, 0, 1) * (w - 1), np.clip(v, 0, 1) * (h - 1)
    xa, ya = np.floor(x).astype(int), np.floor(y).astype(int)
    xb, yb = np.minimum(xa + 1, w - 1), np.minimum(ya + 1, h - 1)
    fx, fy = x - xa, y - ya
    if A.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (A[ya, xa] * (1 - fx) * (1 - fy) + A[ya, xb] * fx * (1 - fy)
            + A[yb, xa] * (1 - fx) * fy + A[yb, xb] * fx * fy)


def blur5(a):
    p = np.pad(a, 2, mode="edge")
    h = sum(p[:, i:i + a.shape[1]] for i in range(5)) / 5
    return sum(h[i:i + a.shape[0]] for i in range(5)) / 5


def boxblur(a, k):
    ker = np.ones(k) / k
    a = np.apply_along_axis(lambda r: np.convolve(np.pad(r, k // 2, mode="edge"), ker, "valid"), 0, a)
    return np.apply_along_axis(lambda r: np.convolve(np.pad(r, k // 2, mode="edge"), ker, "valid"), 1, a)


LUM = TEX @ np.array([0.299, 0.587, 0.114])
BIN = (LUM > 0.33) | ((TEX[..., 2] - TEX[..., 0] > 0.05) & (LUM < 0.4))
FIG = ss(0.35, 0.7, boxblur(BIN.astype(float), 9))
MOUTH = (0.545, 0.505)


def make(t):
    ys = 0.0
    for a, b in YAWNS:
        ys += float(ss(a, a + 0.9, t) * (1 - ss(b - 0.9, b, t)))
    ys = min(ys, 1.0)
    fig = samp(FIG, U, V)
    k = 1 - 0.38 * ys * np.exp(-(np.hypot(U - MOUTH[0], V - MOUTH[1]) / 0.10) ** 2)
    u1 = MOUTH[0] + (U - MOUTH[0]) * k
    v1 = MOUTH[1] + (V - MOUTH[1]) * k
    wh = 1 - ss(0.50, 0.60, V)
    ang = (0.02 * math.sin(1.1 * t) - 0.05 * ys) * wh * fig
    pu, pv = 0.50, 0.58
    du, dv = u1 - pu, v1 - pv
    u2 = pu + du * np.cos(ang) + dv * np.sin(ang) - 0.003 * math.sin(0.7 * t)
    v2 = pv - du * np.sin(ang) + dv * np.cos(ang) - 0.004 * math.sin(1.5 * t) * fig + 0.012 * ys * wh * fig
    rgb = samp(TEX, u2, v2)
    L = rgb @ np.array([0.299, 0.587, 0.114])
    La = np.clip(np.clip((L - 0.05) / 0.60, 0, 1) ** 0.5 * 1.05, 0, 1)
    La = np.clip(La + 1.3 * (La - blur5(La)), 0, 1)
    La = La * np.clip(1 - 0.9 * ((U - 0.5) ** 2 + (V - 0.5) ** 2), 0, 1)
    col = np.clip(rgb * (La / (L + 1e-3))[..., None], 0, 1)
    col = np.clip(La[..., None] + (col - La[..., None]) * 1.3, 0, 1)
    idx = np.clip((La * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)
    chars = RAMP[idx]
    filled = (La > 0.06) & INSIDE
    return chars, col, filled


def text_layer(t, gen):
    row = int(ROWS // 2)
    out = []
    blink = (t * 2.2) % 1 < 0.55
    c0 = COLS // 2 - len(TYPED) // 2
    col = (210, 220, 255)
    if t < 0.3:
        if blink:
            out.append(("_", COLS // 2, row, col))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, col))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.6), int(v * 0.8), v)))
    elif t > 11.9:
        s = "zzz"[:min(3, int((t - 11.9) / 0.25) + 1)]
        for i, c in enumerate(s + ("_" if blink else "")):
            out.append((c, COLS // 2 - 1 + i, row, col))
    return out


glyph_cache = {}


def glyph(c, rgb, size=FONT_SIZE):
    key = (c, rgb, size)
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = fonts[size].render(c, True, rgb)
    return s


def draw(t, gen):
    screen.fill((0, 0, 0))
    blits = []
    chars, col, filled = make(t)
    state = t - TR
    vis = filled & (state >= 0)
    glitch = vis & (state < 0.3)
    age = t - DLY
    moving = vis & (age > 0)
    still = vis & ~moving
    cq = (np.clip(col, 0, 1) * 255 // 10 * 10).astype(int)
    for rr, cc in zip(*(a.tolist() for a in np.nonzero(still))):
        rgb = tuple(cq[rr, cc].tolist())
        if rgb == (0, 0, 0):
            continue
        if glitch[rr, cc]:
            c = GLITCH[gen.integers(len(GLITCH))]
            rgb = (min(255, rgb[0] // 2 + 120), min(255, rgb[1] // 2 + 130), min(255, rgb[2] // 2 + 160))
        else:
            c = str(chars[rr, cc])
        if c == " ":
            continue
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    if moving.any():
        rr, cc = np.nonzero(moving)
        a = age[rr, cc]
        px = cc * cw + np.sin(a * 3 + PH[rr, cc]) * (6 + 14 * R3[rr, cc])
        py = rr * ch - a * (40 + 120 * R2[rr, cc])
        f = 1 - ss(0.5, 1.4, a)
        cm = (np.clip(col[rr, cc] * f[:, None], 0, 1) * 255 // 10 * 10).astype(int)
        for i in range(len(rr)):
            if f[i] < 0.08 or py[i] < -10:
                continue
            rgb = tuple(cm[i].tolist())
            if rgb == (0, 0, 0):
                continue
            blits.append((glyph("z" if R4[rr[i], cc[i]] < 0.5 else "Z", rgb), (int(px[i]), int(py[i]))))

    for i, t0 in enumerate(np.arange(2.8, 8.6, 0.8)):
        a = t - t0
        if 0 < a < 3.2:
            x = x0 + dw * 0.70 + 38 * a + 14 * math.sin(a * 2.4 + i)
            y = y0 + dh * 0.20 - 62 * a
            size = 14 if a < 1 else (20 if a < 2 else 28)
            f = float(ss(0, 0.4, a) * (1 - ss(2.2, 3.2, a))) * float(ss(1.4, 2.4, t))
            rgb = (int(200 * f) // 10 * 10, int(215 * f) // 10 * 10, int(255 * f) // 10 * 10)
            if rgb != (0, 0, 0):
                blits.append((glyph("z" if i % 2 else "Z", rgb, size), (int(x), int(y))))
    kd = float(ss(2.4, 3.4, t)) * (1 - float(ss(T_END, T_END + 1.2, t)))
    if kd > 0:
        for i in range(ND):
            px = (D_P[i, 0] * W + 12 * math.sin(t * 0.8 + D_PH[i])) % W
            py = (D_P[i, 1] * H - D_V[i] * t) % H
            v = int(150 * kd * (0.4 + 0.6 * math.sin(t * 1.3 + D_PH[i]) ** 2)) // 10 * 10
            if v > 0:
                blits.append((glyph(".", (v, v, min(255, v + 40))), (int(px), int(py))))
    for c, cc, rr, rgb in text_layer(t, gen):
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    screen.blits(blits, doreturn=False)
    for div in (5, 18):
        small = pygame.transform.smoothscale(screen, (W // div, H // div))
        screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)


def main():
    gen = np.random.default_rng(5)
    start = time.perf_counter()
    frame = 0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = frame / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        draw(t, gen)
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
