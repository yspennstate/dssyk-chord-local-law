"""Draws the figures from out/out.npz (written by box_run.py) into ../figures.

Usage: python figs.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from walk import MU, rho, zero_data  # noqa: E402

z = np.load(os.path.join(HERE, "out", "out.npz"))
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
    "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
})
COL = {0.5: "#1b6ca8", 1.0: "#2a9d5c", 2.0: "#d1791f", 3.0: "#a4303f"}


def save(fig, name):
    fig.savefig(os.path.join(HERE, "..", "figures", name + ".pdf"), dpi=300)
    plt.close(fig)


def gauss(x, mean, var):
    return np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def chi_alternative(x, s):
    """Density of N - (s/4) N'^2 for independent standard normals N, N'."""
    w = np.linspace(-9, 9, 3601)
    weight = gauss(w, 0, 1) * (w[1] - w[0])
    return np.array([np.dot(gauss(v + s * w * w / 4, 0, 1), weight) for v in x])


# 1. the plane
s = z["img_s"]
x = z["img_x"]
fig, ax = plt.subplots(figsize=(6.2, 3.0))
val = (z["img"].astype(float) / 255.0) ** 2 * 0.8
im = ax.imshow(val ** 0.25, origin="lower", aspect="auto", cmap="magma",
          extent=(s[0], s[-1], x[0], x[-1]), interpolation="bilinear", rasterized=True)
ss = np.linspace(0.15, 4.0, 400)
for k in range(1, 7):
    zz = np.array([zero_data(v, k)[1] for v in ss])
    ax.plot(ss, zz, color="white", lw=0.6, ls=(0, (4, 3)))
ax.axhline(0, color="#7fd0ff", lw=0.7, ls=":")
ax.set_xlim(s[0], s[-1])
ax.set_ylim(x[0], x[-1])
ax.set_xlabel(r"$s=\varepsilon t$")
ax.set_ylabel(r"$x$")
bar = fig.colorbar(im, ax=ax, pad=0.015)
bar.set_label(r"$(p_n/\delta)^{1/4}$")
save(fig, "fig_plane")

# 2. profiles
fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.4), sharex=True)
xx = np.linspace(-9, 5, 1400)
for ax, sv in zip(axes.ravel(), (0.5, 1.0, 2.0, 3.0)):
    ax.plot(xx, rho(xx, sv), color=COL[sv], label=r"$\rho_s$")
    ax.plot(xx, gauss(xx, -sv / 4, 1 + sv * sv / 8), color="0.45", ls="--", lw=0.8,
            label="Gaussian, same mean and variance")
    for m, mk, ms in ((6, "o", 3.4), (15, ".", 3.0)):
        a = z["dist_%g_%d" % (sv, m)]
        sel = (a[0] > -9) & (a[0] < 5)
        px, py = a[0][sel], a[1][sel]
        if m == 15:
            px, py = px[::2], py[::2]
        ax.plot(px, py, mk, ms=ms, mfc="none" if m == 6 else "black", mec="black",
                mew=0.6, ls="", label=r"walk, $h=%d^{-2}$" % m)
    ax.set_title(r"$s=%g$" % sv, fontsize=9)
    ax.set_xlim(-9, 5)
    ax.set_ylim(0, None)
for ax in axes[1]:
    ax.set_xlabel(r"$x_n$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$p_n/\delta$")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.02, 1, 1))
save(fig, "fig_profiles")

# 3. logarithmic view at s = 3
fig, ax = plt.subplots(figsize=(6.2, 2.7))
xx = np.linspace(-11, 4, 3000)
ax.semilogy(xx, rho(xx, 3.0), color=COL[3.0], label=r"$\rho_3$")
ax.semilogy(xx, gauss(xx, -0.75, 1 + 9 / 8), color="0.45", ls="--", lw=0.8, label="Gaussian, same two moments")
xc = np.linspace(-11, 4, 600)
ax.semilogy(xc, chi_alternative(xc, 3.0), color="#1b6ca8", ls="-.", lw=0.9, label=r"cubic phase removed")
a = z["dist_3_15"]
sel = (a[0] > -11) & (a[0] < 4)
ax.semilogy(a[0][sel], a[1][sel], ".", ms=3, color="black", label=r"walk, $h=15^{-2}$")
ax.set_ylim(1e-7, 1.5)
ax.set_xlim(-11, 4)
ax.set_xlabel(r"$x_n$")
ax.set_ylabel(r"$p_n/\delta$")
ax.legend(fontsize=8, loc="upper left")
save(fig, "fig_log")

# 4. convergence
S = z["summary"]
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
ax = axes[0]
for sv in (0.5, 1.0, 2.0, 3.0):
    r = S[S[:, 0] == sv]
    r = r[np.argsort(r[:, 2])]
    ax.loglog(r[:, 2], r[:, 3], "o-", ms=2.6, color=COL[sv], lw=0.8, label=r"$s=%g$" % sv)
    ax.loglog(r[:, 2], r[:, 4], "s--", ms=2.4, color=COL[sv], lw=0.8, mfc="none")
d = np.array([0.03, 0.2])
ax.loglog(d, 0.3 * d, color="0.6", lw=0.7)
ax.loglog(d, 0.012 * d ** 2, color="0.6", lw=0.7)
ax.text(0.085, 0.036, r"$\delta$", color="black")
ax.text(0.085, 3.6e-5, r"$\delta^2$", color="black")
ax.set_xlabel(r"$\delta$")
ax.set_ylabel("largest error")
ax.legend(fontsize=7)
ax = axes[1]
for sv in (0.5, 1.0, 2.0, 3.0):
    r = S[S[:, 0] == sv]
    r = r[np.argsort(r[:, 2])]
    ax.plot(r[:, 2], r[:, 8], "o", ms=2.6, color=COL[sv])
    ax.plot(0, sv / 2 - sv ** 3 / 8, "*", ms=8, color=COL[sv], clip_on=False)
    ax.plot(0, -sv ** 3 / 8, "x", ms=5, color=COL[sv], clip_on=False)
ax.set_xlim(0, 0.26)
ax.set_xlabel(r"$\delta$")
ax.set_ylabel(r"third cumulant of $x_n$")
fig.tight_layout()
save(fig, "fig_rates")

# 5. sites next to a zero
N = z["nodes"]
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.3))
for ax, (sv, k) in zip(axes, ((1.0, 1), (3.0, 1), (3.0, 2))):
    sel = (N[:, 0] == sv) & (N[:, 2] == k) & (np.abs(N[:, 3]) <= 2)
    rows = N[sel]
    a, zz, dz, c = zero_data(sv, k)
    rr = np.linspace(-1.6, 1.6, 200)
    ax.plot(rr, c * (rr - MU + dz) ** 2, color=COL[sv])
    for lo, hi, mk, ms, fc, lab in ((4, 8, "o", 3.2, "none", r"$m\leq 8$"), (10, 17, "s", 2.6, "none", r"$10\leq m\leq 17$"),
                                    (20, 40, "o", 2.6, "black", r"$m\geq 20$")):
        g = rows[(rows[:, 1] >= lo) & (rows[:, 1] <= hi) & (np.abs(rows[:, 3]) <= 1.5)]
        ax.plot(g[:, 3], g[:, 4], mk, ms=ms, mfc=fc, mec="black", mew=0.5, ls="", label=lab)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(0, 1.2 * c * (1.5 + abs(dz - MU)) ** 2)
    ax.set_title(r"$s=%g$, zero %d" % (sv, k), fontsize=9)
    ax.set_xlabel(r"$r=(x_n-z)/\delta$")
axes[0].set_ylabel(r"$p_n/\delta^3$")
axes[0].legend(fontsize=6.5, loc="upper center")
fig.tight_layout()
save(fig, "fig_nodes")

# 6. mean and variance over long times
M = z["moments_t"]
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.3))
for m, col, mk in ((4, "#1b6ca8", "o"), (8, "#2a9d5c", "s"), (16, "#a4303f", "^")):
    r = M[M[:, 0] == m]
    h = 1.0 / m ** 2
    t = r[:, 1]
    b = np.tanh(t)
    main = 0.75 * t * b - np.log(np.cosh(t)) - b * b / 4
    tt = np.linspace(0.5, 3 * m, 600)
    bb = np.tanh(tt)
    axes[0].plot(tt, 0.75 * tt * bb - np.log(np.cosh(tt)) - bb ** 2 / 4 - 3 * h * tt / 64, color=col, lw=0.8)
    axes[0].plot(t[::2], r[::2, 2], mk, ms=2.6, mfc="none", mec=col, mew=0.6, label=r"$h=%d^{-2}$" % m)
    axes[1].plot(t / m, (r[:, 2] - main + 3 * h * t / 64) / h, mk, ms=2.2, mfc="none", mec=col, mew=0.5)
    var_main = b * b / h + t * t / 8 * b * b - t * b ** 3 / 4
    axes[2].plot(t / m, r[:, 3] - var_main, mk, ms=2.2, mfc="none", mec=col, mew=0.5)
axes[0].set_xlabel(r"$t$")
axes[0].set_title(r"$\mathbb{E}D-f/h$", fontsize=9)
axes[0].legend(fontsize=7)
axes[1].set_xlabel(r"$s=\varepsilon t$")
axes[1].set_title(r"error in the mean, over $h$", fontsize=9)
axes[1].set_ylim(0, 0.08)
axes[2].set_xlabel(r"$s=\varepsilon t$")
axes[2].set_title("error in the variance", fontsize=9)
axes[2].set_ylim(-0.3, 0.3)
fig.tight_layout()
save(fig, "fig_moments")
print("done")
