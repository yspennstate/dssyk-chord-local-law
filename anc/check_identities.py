"""Checks of the main identities of the paper on truncated chains.

Written separately from walk.py. The chain is H e_n = c_n e_{n-1} + c_{n+1} e_{n+1},
c_n = sqrt(1 - q^n), h = 1 - q, eps = sqrt(h), U(t) = exp(-i t H / h).

Usage: python check_identities.py          (writes out/check_identities.json)
"""
import json
import os

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import airy, jv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
MU = np.log(2.0) - 0.5


def couplings(q, N):
    return np.sqrt(1.0 - q ** np.arange(1, N)) if q > 0 else np.ones(N - 1)


def logcosh(t):
    return np.abs(t) + np.log1p(np.exp(-2 * np.abs(t))) - np.log(2.0)


def size(h, t):
    return int(2 * logcosh(t) / h + 30 * max(t, h ** -0.5) + 80)


def evolve(c, v, T):
    """exp(-i T H) v by the Chebyshev series; the spectrum of H lies in [-2, 2]."""
    x = 2.0 * abs(T)
    K = int(x + 12 * x ** (1 / 3) + 40)
    bessel = jv(np.arange(K), x)
    sign = -1j if T >= 0 else 1j

    def half(w):
        out = np.zeros_like(w)
        out[1:] += c * w[:-1]
        out[:-1] += c * w[1:]
        return out / 2

    prev = v.astype(complex)
    cur = half(prev)
    total = bessel[0] * prev + 2 * sign * bessel[1] * cur
    phase = sign
    for k in range(2, K):
        prev, cur = cur, 2 * half(cur) - prev
        phase *= sign
        total += 2 * phase * bessel[k] * cur
    return total


def vacuum_state(h, t):
    N = size(h, t)
    c = couplings(1 - h, N)
    e0 = np.zeros(N)
    e0[0] = 1
    return c, evolve(c, e0, t / h)


def vacuum_probs(h, t):
    return np.abs(vacuum_state(h, t)[1]) ** 2


# 1. velocity and length, fixed q
rows = []
for q, t, N in [(0.0, 1.0, 260), (0.3, 1.5, 320), (0.7, 2.0, 640)]:
    h = 1 - q
    c = couplings(q, N)
    w, Q = eigh_tridiagonal(np.zeros(N), c)
    f = lambda v: (Q * v) @ Q.T
    A = np.diag(c, 1)
    V0 = 1j * (A - A.T)
    U = (Q * np.exp(-1j * w * t / h)) @ Q.T
    lam = np.sqrt(np.clip(4 - w * w, 0, None))
    rate = 1 / (1 + q)
    safe = np.where(lam > 1e-12, lam, 1.0)
    cosh = f(np.cosh(rate * lam * t))
    sinhc = f(np.where(lam > 1e-12, np.sinh(rate * lam * t) / safe, rate * t))
    psi = cosh + V0 @ sinhc
    dpsi_over_c = f(lam * np.sinh(rate * lam * t)) + V0 @ cosh
    k = 6
    Vt = U.conj().T @ V0 @ U[:, :k]
    eV = np.abs(np.linalg.solve(psi, dpsi_over_c[:, :k]) - Vt).max()
    qD = np.diag(q ** np.arange(N).astype(float)) if q > 0 else np.diag(np.r_[1.0, np.zeros(N - 1)])
    lhs = U.conj().T @ qD @ U[:, :k]
    X = np.linalg.solve(psi.conj().T, np.eye(N)[:, :k])
    rhs = np.linalg.solve(psi, qD @ X)
    eq = np.abs(rhs[:k] - lhs[:k]).max()
    rows.append(dict(q=q, t=t, err_V=float(eV), err_qD=float(eq)))
    print("velocity q=%.1f t=%.1f  V error %.1e  q^D error %.1e" % (q, t, eV, eq))
OUT["velocity"] = rows

# 2. moments up to times of order h^{-1/2}
rows = []
for m in (8, 12, 16):
    for s in (0.5, 1.0, 2.0):
        h = 1.0 / m ** 2
        t = s * m
        eps = 1.0 / m
        b = np.tanh(t)
        d = eps / b
        p = vacuum_probs(h, t)
        n = np.arange(len(p))
        mean = np.dot(n, p)
        var = np.dot((n - mean) ** 2, p)
        k3 = np.dot((n - mean) ** 3, p)
        f = 2 * logcosh(t)
        m_form = f / h + 0.75 * t * b - logcosh(t) - 0.25 * b * b - 3 * h * t / 64
        v_form = b * b / h + t * t * b * b / 8 - t * b ** 3 / 4
        lam = -np.log1p(-h)
        tau = t * np.sqrt(lam / h)
        l_form = 2 * logcosh(tau) / lam + (tau * np.tanh(tau) - np.tanh(tau) ** 2) / 4 + 7 * lam * tau / 192
        row = dict(m=m, s=s, norm=float(p.sum() - 1), mean_res_over_h=float((mean - m_form) / h),
                   var_res=float(var - v_form), third_res_over_delta=float((d ** 3 * k3 - (s / 2 - s ** 3 / 8)) / d),
                   lambda_form_res_over_lambda=float((mean - l_form) / lam))
        rows.append(row)
        print("moments h=%d^-2 s=%.1f  mean %.4f  var %.4f  third %.4f  lambda-form %.4f"
              % (m, s, row["mean_res_over_h"], row["var_res"], row["third_res_over_delta"],
                 row["lambda_form_res_over_lambda"]))
OUT["moments"] = rows

# 3. third cumulant at bounded time against the formal one-loop term of Alfinito and Beccaria, eq. (7.9)
rows = []
for t in (0.7, 1.5, 3.0):
    for m in (8, 16, 32):
        h = 1.0 / m ** 2
        p = vacuum_probs(h, t)
        n = np.arange(len(p))
        mean = np.dot(n, p)
        k3 = np.dot((n - mean) ** 3, p)
        lam = -np.log1p(-h)
        x = t * np.sqrt(lam / h)
        T = np.tanh(x)
        formal = 0.5 * T * T * (2 + x * T - 3 * T * T)
        rows.append(dict(t=t, m=m, lam_k3=float(lam * k3), formal=float(formal)))
        print("third cumulant t=%.1f h=%d^-2  lambda*k3 %.5f  formal %.5f" % (t, m, lam * k3, formal))
OUT["third_bounded_time"] = rows


# 4. local law, with rho_s computed from its Fourier transform
def rho_fourier(x, s):
    u = np.linspace(-12, 12, 4801)
    cf = np.exp(-u * u / 2 - 1j * s * u ** 3 / 12) / np.sqrt(1 + 0.5j * s * u)
    du = u[1] - u[0]
    out = np.empty(len(x))
    for i in range(0, len(x), 500):
        out[i:i + 500] = (np.exp(-1j * np.outer(x[i:i + 500], u)) @ cf).real * du / (2 * np.pi)
    return out


def rho_airy(x, s):
    return (2 * np.sqrt(2 * np.pi) * s ** (-2 / 3) * np.exp(4 / (3 * s * s) + 2 * x / s)
            * airy(x * s ** (-1 / 3) + s ** (-4 / 3))[0] ** 2)


xx = np.linspace(-10, 6, 801)
for s in (0.5, 1.0, 3.0):
    e = np.abs(rho_fourier(xx, s) - rho_airy(xx, s)).max()
    print("rho_%.1f  Fourier transform against Airy formula %.1e" % (s, e))
    OUT["airy_%g" % s] = float(e)

rows = []
for s in (0.5, 1.0, 3.0):
    for m in (8, 12, 16):
        h = 1.0 / m ** 2
        t = s * m
        p = vacuum_probs(h, t)
        d = (1.0 / m) / np.tanh(t)
        x = d * np.arange(len(p)) - 2 * logcosh(t) * m / np.tanh(t)
        keep = np.abs(x) < 14
        x, q = x[keep], p[keep] / d
        e1 = np.abs(q - rho_fourier(x, s)).max()
        e2 = np.abs(q - rho_fourier(x - MU * d, s - d)).max()
        rows.append(dict(s=s, m=m, delta=float(d), e1_over_delta=float(e1 / d), e2_over_delta2=float(e2 / d ** 2)))
        print("local law s=%.1f h=%d^-2  E1/delta %.4f  E2/delta^2 %.4f" % (s, m, e1 / d, e2 / d ** 2))
OUT["local_law"] = rows

# 5. sites next to the first zero, s = 3: (sqrt(p/delta^3) - sqrt(kappa)|r - mu + z'|)/delta stays bounded
a1 = -2.338107410459767
aip = airy(a1)[1]
rows = []
s = 3.0
z = s ** (1 / 3) * a1 - 1 / s
dz = s ** (-2 / 3) * a1 / 3 + 1 / s ** 2
kap = 2 * np.sqrt(2 * np.pi) * s ** (-4 / 3) * np.exp(4 / (3 * s * s) + 2 * z / s) * aip ** 2
for m in (8, 10, 12, 14, 16, 18):
    h = 1.0 / m ** 2
    t = s * m
    p = vacuum_probs(h, t)
    d = (1.0 / m) / np.tanh(t)
    x = d * np.arange(len(p)) - 2 * logcosh(t) * m / np.tanh(t)
    idx = np.nonzero(np.abs(x - z) <= d)[0]
    res = [float((np.sqrt(p[j] / d ** 3) - np.sqrt(kap) * abs((x[j] - z) / d - MU + dz)) / d) for j in idx]
    rows.append(dict(m=m, residuals=res))
    print("zero h=%d^-2  residuals/delta %s" % (m, np.round(res, 4)))
OUT["zero"] = rows

# 6. <sqrt(4 - H^2)> = 2 - h/4 - 3h^2/64 + O(h^3), and <H^4> = h^2 (2 + q)
rows = []
for h in (0.2, 0.1, 0.05):
    N = 2000
    w, Q = eigh_tridiagonal(np.zeros(N), couplings(1 - h, N))
    weight = Q[0] ** 2
    lamv = np.dot(weight, np.sqrt(np.clip(4 - w * w, 0, None)))
    m4 = np.dot(weight, w ** 4)
    rows.append(dict(h=h, res_over_h3=float((lamv - (2 - h / 4 - 3 * h * h / 64)) / h ** 3),
                     h4_err=float(m4 - h * h * (3 - h))))
    print("h=%.2f  velocity mean residual/h^3 %.4f  <H^4> error %.1e" % (h, rows[-1]["res_over_h3"], rows[-1]["h4_err"]))
OUT["terminal"] = rows

# 7. the expansion of the velocity, uniformly in time: ||(V(t) - W0 - eps W1 - eps^2 W2) Omega|| / eps^3
rows = []
for m in (5, 10, 20):
    h = 1.0 / m ** 2
    eps = 1.0 / m
    for t in (0.5, 2.0, 6.0):
        c, psi = vacuum_state(h, t)
        N = len(psi)
        Vpsi = np.zeros(N, dtype=complex)
        Vpsi[:-1] += 1j * c * psi[1:]
        Vpsi[1:] += -1j * c * psi[:-1]
        v = evolve(c, Vpsi, -t / h)
        b = np.tanh(t)
        k = (t + np.sinh(t) * np.cosh(t)) / 4
        approx = np.zeros(N, dtype=complex)
        approx[0] = 2 * b
        approx[1] += eps * (1 - b * b) * (-1j)
        approx[0] += eps ** 2 * (1 - b * b) * (t - k - b / 2)
        approx[2] += eps ** 2 * (1 - b * b) * np.sqrt(2) * (-k + b / 2)
        r = float(np.linalg.norm(v - approx) / eps ** 3)
        rows.append(dict(m=m, t=t, res_over_eps3=r))
        print("velocity expansion h=%d^-2 t=%.1f  residual/eps^3 %.4f" % (m, t, r))
OUT["expansion"] = rows

os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
with open(os.path.join(HERE, "out", "check_identities.json"), "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
