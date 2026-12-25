"""Vacuum walk on the q-oscillator chain and the limit density.

p_n = |<e_n, exp(-i t H/h) e_0>|^2,  H e_n = c_n e_{n-1} + c_{n+1} e_{n+1},
c_n = sqrt(1 - q^n),  q = 1 - h.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import airy, airye, ai_zeros, jv

MU = np.log(2.0) - 0.5


def f_of(t):
    return 2.0 * (np.abs(t) + np.log1p(np.exp(-2.0 * np.abs(t))) - np.log(2.0))


def chain_size(h, t):
    eps = np.sqrt(h)
    mean = f_of(t) / h
    width = max(1.0, eps * t) / eps
    return int(mean + 30 * width + 80)


def coupling(h, N):
    n = np.arange(1, N)
    return np.sqrt(-np.expm1(n * np.log1p(-h)))


def walk_eig(h, t, N=None):
    """Amplitudes by full diagonalisation of the truncated chain."""
    N = N or chain_size(h, t)
    w, v = eigh_tridiagonal(np.zeros(N), coupling(h, N))
    return v @ (np.exp(-1j * w * t / h) * v[0])


def walk_cheb(h, t, N=None, extra=0):
    """Amplitudes by the Chebyshev expansion of exp(-i z0 H/2), z0 = 2t/h."""
    N = N or chain_size(h, t)
    c = coupling(h, N) / 2.0
    z0 = 2.0 * t / h
    K = int(np.ceil(z0 + 14 * (z0 + 1) ** (1 / 3) + 40)) + extra
    bess = jv(np.arange(K + 1), z0)

    def apply(x, top):
        y = np.zeros(N)
        y[: top - 1] = c[: top - 1] * x[1:top]
        y[1:top] += c[: top - 1] * x[: top - 1]
        return y

    # g_k = i^k T_k(H/2) e_0 (-1)^k is real: g_{k+1} = (H) g_k + g_{k-1}
    prev = np.zeros(N)
    prev[0] = 1.0
    cur = apply(prev, 2)
    re = bess[0] * prev
    im = np.zeros(N)
    for k in range(1, K + 1):
        # (-i)^k J_k T_k
        T = cur
        ph = k % 4
        if ph == 0:
            re += 2 * bess[k] * T
        elif ph == 1:
            im -= 2 * bess[k] * T
        elif ph == 2:
            re -= 2 * bess[k] * T
        else:
            im += 2 * bess[k] * T
        top = min(N, k + 2)
        nxt = 2.0 * apply(cur, top) - prev
        prev, cur = cur, nxt
    return re + 1j * im


def rho(x, s):
    """Limit density, eq. (1.3)."""
    x = np.asarray(x, dtype=float)
    z = x * s ** (-1 / 3) + s ** (-4 / 3)
    pref = 2 * np.sqrt(2 * np.pi) * s ** (-2 / 3)
    out = np.empty_like(x)
    pos = z > 0
    zp = z[pos]
    out[pos] = pref * np.exp(4 / (3 * s * s) + 2 * x[pos] / s - (4 / 3) * zp ** 1.5) * airye(zp)[0] ** 2
    zn = z[~pos]
    out[~pos] = pref * np.exp(4 / (3 * s * s) + 2 * x[~pos] / s) * airy(zn)[0] ** 2
    return out


def rho_shift(x, s, delta):
    return rho(x - MU * delta, s - delta)


def grid(h, t, N):
    eps = np.sqrt(h)
    b = np.tanh(t)
    n = np.arange(N)
    return (h * n - f_of(t)) / (eps * b), eps / b


def zero_data(s, k=1):
    a = ai_zeros(k)[0][k - 1]
    z = s ** (1 / 3) * a - 1 / s
    dz = s ** (-2 / 3) * a / 3 + 1 / s ** 2
    aip = airy(a)[1]
    c = 2 * np.sqrt(2 * np.pi) * s ** (-4 / 3) * np.exp(4 / (3 * s * s) + 2 * z / s) * aip ** 2
    return a, z, dz, c
