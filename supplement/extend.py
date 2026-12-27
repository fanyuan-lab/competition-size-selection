"""Contest-size increments, weak thresholds and the independent-label comparison."""

import numpy as np
from founder_sizes import block, grid, logratio
from scipy.special import roots_hermitenorm
from scipy.stats import binom, hypergeom


def out(file, header, rows):
    np.savetxt(file + ".csv", rows, delimiter=",", comments="", header=header)


def compare(order, step):
    N = 96
    u, d = grid(N, 120, 0.8, [1.38], order, step)[0, :2]
    ref = np.exp(logratio(u, d))
    x = np.arange(1, N) / N
    rows = []

    def chain(m):
        up, down = u[:, m - 2], d[:, m - 2]
        V = np.linalg.inv(np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1))
        f = V[:, -1] * up[-1]
        s = np.diff(np.r_[0, f, 1])
        return V[0], (1 - x) * s[1:] + x * s[:-1], up / (1 - x)

    for a, b in [(3, 4), (8, 9), (48, 49)]:
        _, w, p = chain(a)
        v, _, q = chain(b)
        # Use visits at the new size and fixation increments at the old size for the exact change.
        y = N * v * w * (q - p)
        delta = ref[b - 2] - ref[a - 2]
        assert abs(delta - y.sum()) < 1e-9
        rows.extend(zip([a] * 95, [b] * 95, range(1, N), p, q, v, w, y))
    return np.array(rows)


r = compare(36, 0.22)
print("refinement", max(abs(r[:, -1] - compare(28, 0.27)[:, -1])))
out("switches", "old,new,i,Pold,Pnew,visits,newborn_value,contribution", r)


# Independently sum conditional slopes over compositions. The conditional
# environmental term is minus Cov(indicator, response times mean response).
def weak(N, g, A, B, H):
    m = np.arange(2, N + 1)[:, None, None]
    n = np.arange(N + 1)[None, :, None]
    i = np.arange(1, N)[None, None, :]
    d = m - n
    p = hypergeom.pmf(n, N, i, m)
    slopes = (p * n * d / m**2 * (g + ((d - 1) * (B - H) - (n - 1) * (A - H)) / m)).sum(1)
    x = i.ravel() / N
    u = x * (1 - x)
    M = np.diag(2 * u) - np.diag(u[:-1], 1) - np.diag(u[1:], -1)
    # The same neutral transition matrix applies to every contest size.
    fix = np.linalg.solve(M, slopes.T / N).T
    return slopes, fix


N = 60
M = np.arange(2, N + 1)
a = 1 - 1 / M
alpha = 1 - 2 / M
x = np.arange(1, N) / N
P, L = weak(N, -0.05, 0.09 * x, x, 0.3 * x)
for s in (P, L):
    v = s / a[:, None]
    assert abs(v - v[0] - 3 * alpha[:, None] * (v[1] - v[0])).max() < 1e-12
lo = alpha * 0.7 / N
hi = alpha * 0.91 * (N + 1) / (6 * N)
np.testing.assert_allclose(P[:, 0], a / N * (lo - 0.05), atol=1e-14)
np.testing.assert_allclose(L[:, 0], a / 2 * (hi - 0.05), atol=1e-14)
out("cutoffs", "m,local,fix,Pslope,Lslope", np.c_[M, lo, hi, P[:, 0], L[:, 0]])
# All initial counts. Validate the predicted sign boundary against the
# separately assembled linear system used above for N=60.
rows = []
i = np.arange(1, N)
for m in range(2, N + 1):
    e = x * ((N - i - 1) * 0.7 + (i - 1) * 0.21) / (N - 2)
    grad = -0.05 + (1 - 2 / m) * e
    w = np.minimum(i[:, None], i) * (N - np.maximum(i[:, None], i))
    avg = (w @ grad) / w.sum(axis=1)
    np.testing.assert_allclose(P[m - 2], (1 - 1 / m) * x * (1 - x) * N / (N - 1) * grad, atol=1e-13)
    np.testing.assert_allclose(L[m - 2], (1 - 1 / m) * i * (N - i) / (2 * (N - 1)) * avg, atol=1e-13)
    rows.extend(zip([m] * len(i), i, grad, avg))
out("starting_counts", "m,i,gradient,weighted", rows)

rows = []
for size in range(3, 61):
    for m in range(2, size + 1):
        l = (1 - 2 / m) * 0.7 / size
        h = (1 - 2 / m) * 0.91 * (size + 1) / (6 * size)
        # A zero means no first-order prediction for that endpoint.
        rows.append([size, m, l, h])
out("size_map", "N,m,local,fix", rows)

# The first positive bias in the independent-label limit (Supplementary Fig. 1f).


def independent(order, step):
    z, w = roots_hermitenorm(order)
    t = np.arange(-40, 20, step)
    _, marked_c = block(64, -0.04, 1, 0.252, t, z, w / w.sum())
    ordinary_d, _ = block(64, 0, 1, 0.7, t, z, w / w.sum())
    Q = step * (marked_c @ ordinary_d.T)
    rows = []
    for m in range(2, 65):
        n = np.arange(m + 1)
        bias = Q[n, m - n] @ binom.pmf(n, m, 0.7) - 0.7
        weak = (m - 1) / m * 0.7 * 0.3 * (-0.04 + 0.0336 * (1 - 2 / m))
        rows.append([m, weak, bias])
    return np.array(rows)


base = independent(40, 0.2)
fine = independent(56, 0.125)
np.testing.assert_allclose(base, fine, atol=1e-9, rtol=0)
assert fine[fine[:, 2] > 0, 0].min() == 16
out("independent", "m,weak_bias,bias", fine)
