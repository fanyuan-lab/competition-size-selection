"""Direct normal quadrature in score contrasts. No Laplace representation."""

import csv
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm, softmax


@lru_cache(None)
def nodes(dim, order):
    z, w = roots_hermitenorm(order)
    idx = np.indices((order,) * dim).reshape(dim, -1)
    return z[idx].T, (w[idx] / sum(w)).prod(axis=0)


def contest(m, n, cov, g, beta, variance, order):
    if n in (0, m):
        return np.array([float(n == m), 0, 0])
    A, B, H = cov
    S = np.full((m, m), float(H))
    S[:n, :n] = A
    S[n:, n:] = B
    np.fill_diagonal(S, 1)
    D = np.eye(m)[:-1] - np.eye(m)[-1]
    # Using eigenvectors also handles perfect sharing, where a contrast can have zero variance.
    val, U = np.linalg.eigh(D @ S @ D.T)
    assert min(val) > -1e-12
    z, w = nodes(m - 1, order)
    y = np.zeros((len(w), m))
    y[:, :-1] = (z * np.sqrt(variance * np.maximum(val, 0))) @ U.T
    y[:, :n] += beta * g
    p = softmax(y, axis=1)
    q = p[:, :n].sum(1)

    def pairs(arr):
        return sum((arr[:, i] * arr[:, j] for i in range(arr.shape[1]) for j in range(i)), 0.0)

    return w @ np.column_stack((q, pairs(p[:, :n]) * (1 - q), pairs(p[:, n:]) * q))


def parent(N, i, m, cov, g, beta, variance, order, independent=False):
    # With independent labels, i already denotes a frequency. Otherwise it is a count.
    x = i / N if not independent else i

    def prob(n):
        if independent:
            return comb(m, n) * x**n * (1 - x) ** (m - n)
        return comb(i, n) * comb(N - i, m - n) / comb(N, m)

    return sum(prob(n) * contest(m, n, cov, g, beta, variance, order) for n in range(m + 1) if prob(n))


def solve(p):
    x = np.arange(1, len(p) + 1) / (len(p) + 1)
    u, d = (1 - x) * p, x * (1 - p)
    M = np.diag(u + d) - np.diag(u[:-1], 1) - np.diag(d[1:], -1)
    f = np.linalg.solve(M, np.eye(len(p))[-1] * u[-1])
    return f, M


def write(name, header, rows):
    with open(name + ".csv", "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(header.split())
        out.writerows(rows)


# Covariance paths, including a singular endpoint and separate CC and DD changes.
rows = []
for start, end in [
    ((0.5, 0.4, 0.12), (0.2, 0.4, 0.12)),
    ((0.3, 0.3, -0.1), (0.3, 0.8, -0.1)),
    ((0.7, 0.4, 0.0), (0.0, 1.0, 0.0)),
]:
    a, b = np.array(start), np.array(end)
    for m in range(2, 5):
        for i in range(1, 6):

            def test(order, path):
                def F(t):
                    return parent(6, i, m, a + t * (b - a), -0.12, 0.6, 0.16, order)

                z, w = leggauss(path)
                _, C, D = sum(weight * F((t + 1) / 2) / 2 for t, weight in zip(z, w))
                cc, dd = -0.32 * (b - a)[0] * C, 0.32 * (b - a)[1] * D
                return F(1)[0] - F(0)[0], cc + dd, cc, dd

            left, right, cc, dd = test(17, 12)
            low = test(12, 8)
            rows.append(
                [
                    *start,
                    *end,
                    m,
                    i,
                    left,
                    right,
                    abs(left - right),
                    max(abs(left - low[0]), abs(right - low[1])),
                    cc,
                    dd,
                ]
            )
write("path", "A0 B0 H0 A1 B1 H1 m i direct integral error refinement cc dd", rows)
print("Path integral and quadrature errors", np.max(np.array(rows)[:, 10:12], axis=0))
assert np.max(np.array(rows)[:, 10:12]) < 1e-8


# Evaluate actual probabilities at positive beta, then extrapolate the slopes.
def slope(fun, neutral, h=0.0002):
    return (4 * fun(h / 2) - fun(h) - 3 * neutral) / h


N = 6
I = np.arange(1, N)
X = I / N
cases = [
    ("positive", lambda x: 0.12, (0.1, 0.6, 0.1), False),
    ("negative", lambda x: -0.12, (0.6, 0.1, 0.1), False),
    ("rise", lambda x: -0.085, (0.1, 0.6, 0.1), False),
    ("fall", lambda x: 0.085, (0.6, 0.1, 0.1), False),
    ("feedback", lambda x: -0.05, (0.09, 1.0, 0.3), True),
    ("coordination", lambda x: 0.6 * x - 0.32, (0.09, 1.0, 0.3), True),
    ("snowdrift", lambda x: 0.27 - 0.55 * x, (0.4, 0.15, -0.1), False),
    ("nonlinear", lambda x: 0.16 * np.cos(5 * x), (0.1, 0.9, -0.2), True),
    ("tie", lambda x: -0.25, (0.0, 0.5, 0.0), False),
    ("neutral", lambda x: 0.0, (0.4, 0.4, 0.4), False),
]
rows = []
for name, g, entries, feedback in cases:
    cov = lambda x: np.array(entries) * (x if feedback else 1)
    E = np.array(
        [((N - i - 1) * (B - H) - (i - 1) * (A - H)) / (N - 2) for i, (A, B, H) in zip(I, map(cov, X))]
    )
    M = np.minimum.outer(I, I) * (N - np.maximum.outer(I, I))
    weights = M / M.sum(axis=1)[:, None]
    for m in range(2, N + 1):
        a, alpha = (m - 1) / m, (m - 2) / m

        def actual(t):
            p = np.array([parent(N, i, m, cov(x), g(x), t, t, 5)[0] for i, x in zip(I, X)])
            return np.array([p, solve(p)[0]])

        num = slope(actual, X)
        G = np.array(list(map(g, X))) + alpha * E
        theory = np.array(
            [a * N / (N - 1) * X * (1 - X) * G, a * I * (N - I) / (2 * (N - 1)) * (weights @ G)]
        )
        if m == 2:
            pair = num / a
        if m == 3:
            triple = num / a
        pred = pair if m == 2 else pair + 3 * alpha * (triple - pair)
        for r, i in enumerate(I):
            t = theory[:, r]
            y = num[:, r]
            signed = lambda ar: np.where(abs(ar) < 1e-8, 0, np.sign(ar))
            assert np.array_equal(signed(t), signed(y))
            signs = signed(t)
            rows.append(
                [name, m, i, *t, *y, *abs(y - t), *abs(y / a - pred[:, r]), *signs, int(signs.prod() < 0)]
            )
write(
    "weak",
    "case m i P_slope phi_slope numeric_P numeric_phi error_P error_phi interpolation_P interpolation_phi sign_P sign_phi opposite",
    rows,
)
err = np.array([r[7:11] for r in rows])
print("Weak slopes, cases, errors and opposite signs", len(rows), err.max(0), sum(r[-1] for r in rows))
assert err.max() < 1e-8
for t in (11, 12):
    signs = set()
    for name, *_ in cases:
        for i in I:
            seq = [r[t] for r in rows if r[0] == name and r[2] == i and r[t]]
            if seq:
                signs.add((int(seq[0]), int(seq[-1])))
                assert sum(np.diff(seq) != 0) <= 1
    print("endpoint classes", signs)
    assert len(signs) == 4

# Independent labels, frequency derivatives via nested numerical differences.
rows = []
for qname, q, dq in [
    ("fixed", lambda x: 0.6, lambda x: 0),
    ("linear", lambda x: x, lambda x: 1),
    ("affine", lambda x: 0.2 + 0.5 * x, lambda x: 0.5),
]:
    for m in (2, 3, 4, 5):
        for x in (0.1, 0.35, 0.65, 0.9):

            def grad(y):
                fun = lambda t: parent(
                    None, y, m, q(y) * np.array([0.09, 1.0, 0.15]), 0.18 * y - 0.06, t, t, 5, True
                )[0]
                return slope(fun, y) / ((1 - 1 / m) * y * (1 - y))

            h = 0.001
            actual = (grad(x + h) - grad(x - h)) / (2 * h)
            composition = -0.79 * q(x)
            feedback = dq(x) * (0.85 - 0.79 * x)
            expected = 0.18 + (1 - 2 / m) * (composition + feedback)
            rows.append([qname, m, x, composition, feedback, expected, actual, abs(expected - actual)])
write("frequency", "law m x composition feedback slope numeric error", rows)
print("Frequency derivative error", max(r[-1] for r in rows))
assert max(r[-1] for r in rows) < 2e-6

# All starting counts, finite strength. Use a one-sided stencil at zero.
rows = []
for m in (2, 3, 4):

    def chain(k):
        values = np.array(
            [parent(N, i, m, x * np.array([k * k, 1.0, 0.0]), -0.08, 0.5, 0.16, 17) for i, x in zip(I, X)]
        )
        p, C, _ = values.T
        f, M = solve(p)
        s = np.diff(np.r_[0, f, 1])
        derivative = np.linalg.inv(M) @ (((1 - X) * s[1:] + X * s[:-1]) * 4 * 0.16 * k * X * C)
        return p, f, derivative

    pa, fa, _ = chain(0.2)
    pb, fb, _ = chain(0.8)
    assert abs(pa[0] - pb[0]) < 1e-12 and abs(fa[0] / fb[0] - fa[1] / fb[1]) < 1e-12
    for k in (0.0, 0.3, 0.7):
        _, f, d = chain(k)
        h = 1e-4
        fd = (chain(k - h)[1] - chain(k + h)[1]) / (2 * h) if k else np.zeros_like(d)
        if not k:
            fd = (3 * f - 4 * chain(h)[1] + chain(2 * h)[1]) / (2 * h)
        for i, l, r in zip(I, d, fd):
            rows.append([m, i, k, l, r, abs(l - r)])
write("sensitivity_small", "m i kappa minus_dphi numerical error", rows)
print("Sharing sensitivity error", max(r[-1] for r in rows))
assert max(r[-1] for r in rows) < 1e-8

# Enumerate all subsets for a finite-difference check of the composition slope.

counts = 0
maxerr = 0.0
for N in range(3, 13):
    for m in range(2, N + 1):
        vals = []
        for i in range(1, N):
            n = np.array([sum(r < i for r in sample) for sample in combinations(range(N), m)])
            d = m - n
            vals.append(np.mean(n * d * ((d - 1) * 0.85 - (n - 1) * (-0.06)) / m**3))
            counts += 1
        x = np.arange(1, N) / N
        normalized = np.array(vals) / (x * (1 - x) * (1 - 1 / m) * N / (N - 1))
        maxerr = max(maxerr, max(abs(np.diff(normalized) + (1 - 2 / m) * 0.79 / (N - 2))))
print("subset counts, slope error", counts, maxerr)
assert maxerr < 1e-12

# Finite-population thresholds for q=x. Compare extrapolated roots with the two formulas.

N = 6
cut = []
for m in range(3, 7):

    def test(c):
        def actual(t):
            p = np.array(
                [parent(N, i, m, x * np.array([0.09, 1.0, 0.3]), -c, t, t, 5)[0] for i, x in zip(I, X)]
            )
            return np.array([p[0], solve(p)[0][0]])

        return slope(actual, 1 / N)

    for index, expected in enumerate([(1 - 2 / m) * 0.7 / N, (1 - 2 / m) * 0.91 * (N + 1) / (6 * N)]):
        root = brentq(lambda c: test(c)[index], 0.0, 0.4)
        cut.append([m, index, expected, root, abs(root - expected)])
write("small_thresholds", "m type theoretical numerical error", cut)
print("cost root error", max(r[-1] for r in cut))
assert max(r[-1] for r in cut) < 1e-8
