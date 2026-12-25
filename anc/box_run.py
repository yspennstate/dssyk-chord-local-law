"""Runs behind the figures. Writes out/out.npz beside this file.

Needs walk.py beside it. Usage: python3 box_run.py
A file named STOP in out ends the run between cases. The largest cases need several hours.
"""
import os
import sys
import time

import numpy as np

from walk import MU, chain_size, f_of, grid, rho, rho_shift, walk_cheb, zero_data

out = {}
T0 = time.time()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT_DIR, exist_ok=True)


def save():
    np.savez_compressed(os.path.join(OUT_DIR, "out.tmp.npz"), **out)
    os.replace(os.path.join(OUT_DIR, "out.tmp.npz"), os.path.join(OUT_DIR, "out.npz"))
    if os.path.exists(os.path.join(OUT_DIR, "STOP")):
        sys.exit(0)


def probs(h, t):
    N = chain_size(h, t)
    psi = walk_cheb(h, t, N)
    p = np.abs(psi) ** 2
    return p, N


# 1. image of p_n / delta in the (s, x) plane, h = 1/144
m = 12
h = 1.0 / m ** 2
ss = np.linspace(0.15, 4.0, 193)
xs = np.linspace(-10.0, 6.0, 241)
img = np.zeros((len(xs), len(ss)))
for i, s in enumerate(ss):
    t = s * m
    p, N = probs(h, t)
    x, d = grid(h, t, N)
    n = np.clip(np.rint((xs - x[0]) / d).astype(int), 0, N - 1)
    img[:, i] = p[n] / d
out["img"] = np.clip(np.sqrt(img / 0.8) * 255, 0, 255).astype(np.uint8)
out["img_s"] = ss
out["img_x"] = xs
save()
print("image done", time.time() - T0, flush=True)

# 2. mean and variance of the site over long times
rows = []
for m in (4, 8, 16):
    h = 1.0 / m ** 2
    for t in np.linspace(0.5, 3.0 * m, 40):
        p, N = probs(h, t)
        n = np.arange(N)
        ed = float(np.dot(n, p))
        vd = float(np.dot((n - ed) ** 2, p))
        rows.append((m, t, ed - f_of(t) / h, vd, float(p.sum())))
out["moments_t"] = np.array(rows)
save()
print("moments done", time.time() - T0, flush=True)

# 3. single cases
cases = []
for s in (0.5, 1.0, 2.0, 3.0):
    for m in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 24, 30, 40):
        if m == 40 and s > 1.0:
            continue
        if m == 30 and s > 3.0:
            continue
        cases.append((s * m ** 3, s, m))
cases.sort()
summ = []
nodes = []
for _, s, m in cases:
    h = 1.0 / m ** 2
    t = s * m
    p, N = probs(h, t)
    x, d = grid(h, t, N)
    keep = np.abs(x) < 40
    q = p[keep] / d
    xx = x[keep]
    r0 = rho(xx, s)
    r1 = rho_shift(xx, s, d)
    n = np.arange(N)
    ed = float(np.dot(n, p))
    c2 = float(np.dot((n - ed) ** 2, p))
    c3 = float(np.dot((n - ed) ** 3, p))
    mx = d * (ed - f_of(t) / h)
    summ.append((s, m, d, np.abs(q - r0).max(), np.abs(q - r1).max(),
                 ((1 + np.abs(xx)) ** 3 * np.abs(q - r0)).max(),
                 mx, d ** 2 * c2, d ** 3 * c3, ed - f_of(t) / h, c2, p.sum()))
    for k in (1, 2, 3):
        a, z, dz, c = zero_data(s, k)
        r = (x - z) / d
        for j in np.nonzero(np.abs(r) <= 3.0)[0]:
            nodes.append((s, m, k, r[j], p[j] / d ** 3, c * (r[j] - MU + dz) ** 2, d))
    if m in (6, 15):
        sel = (x > -12) & (x < 8)
        out["dist_%g_%d" % (s, m)] = np.stack([x[sel], p[sel] / d]).astype(np.float32)
    out["summary"] = np.array(summ)
    out["nodes"] = np.array(nodes, dtype=np.float32)
    save()
    print("case s=%g m=%d N=%d %.0f s" % (s, m, N, time.time() - T0), flush=True)
print("all done", time.time() - T0, flush=True)
