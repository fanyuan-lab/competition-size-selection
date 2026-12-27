"""Finite Gaussian contests with q=x, omega=0. Compute all sizes at once."""

from math import comb
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy.special import logsumexp, roots_hermitenorm

root = Path.cwd()


def block(n, shift, var, rho, y, z, w):
    """Averaged Laplace transforms and first tilted moments for 0,...,n."""
    W = np.exp(
        y[:, None, None] + shift + np.sqrt(var * rho) * z[None, :, None] + np.sqrt(var * (1 - rho)) * z
    )
    f = np.exp(-W)
    b = f @ w
    d = (f * W) @ w
    p = np.empty((n + 1, *b.shape))
    p[0] = 1
    p[1:] = b
    np.multiply.accumulate(p, axis=0, out=p)
    T = p @ w
    J = np.zeros_like(T)
    J[1:] = (p[:-1] * d) @ w * np.arange(1, n + 1)[:, None]
    return T, J


def grid(N, R, k, costs, order=16, step=0.35):
    """Row j-1 gives transitions at count j and column m-2 gives size m."""
    z, w = roots_hermitenorm(order)
    w /= w.sum()
    t = np.arange(-40, 15, step)
    rates = np.empty((len(costs), 4, N - 1, N - 1))
    residual = 0
    for j in range(1, N):
        x = j / N
        D, J = block(N - j, 0, R / N, x, t, z, w)
        n, d = np.indices((j + 1, N - j + 1))
        m = n + d
        prob = np.array(
            [
                [comb(j, a) * comb(N - j, b) / comb(N, a + b) for b in range(N - j + 1)]
                for a in range(j + 1)
            ]
        )

        def reduce(values):
            return np.bincount(m.ravel(), (prob * values).ravel())[2:]

        for l, L in enumerate(costs):
            C, I = block(j, -L / N, R / N, k * k * x, t, z, w)
            pc = (I @ D.T) * step
            pd = (C @ J.T) * step
            residual = max(residual, np.max(abs(pc + pd - 1)[m > 0]))
            # Store gain and loss first for population-wide replacement, then for local replacement.
            rates[l, :, j - 1, :] = [
                (1 - x) * reduce(pc),
                x * reduce(pd),
                reduce(pc * d / np.maximum(m, 1)),
                reduce(pd * n / np.maximum(m, 1)),
            ]
    assert residual < 2e-8
    assert np.max(abs(rates[:, 0] - rates[:, 1] - rates[:, 2] + rates[:, 3])) < 2e-8
    return rates


def logratio(u, d):
    """Log fixation ratio from a single copy, across columns."""
    b = np.cumsum(np.log(d) - np.log(u), axis=0)
    return np.log(len(u) + 1) - np.logaddexp(0, logsumexp(b, axis=0))


def generate(N, R, k, order, step, nodes, H=3):
    z = ch.chebpts1(nodes)
    rates = grid(N, R, k, z * H, order, step)
    # Interpolate rates in cost so each bisection step avoids a new quadrature.
    coef = ch.chebfit(z, rates.reshape(nodes, -1), nodes - 1).reshape(rates.shape)

    def value(L):
        return ch.chebval(L / H, coef, tensor=False)

    def threshold(mode):
        def f(L):
            u, d, a, b = value(L)
            if mode == "rep":
                return N * (u[0] - d[0])
            return logratio(u, d) if mode == "global" else logratio(a, b)

        low = np.zeros(N - 1)
        high = np.full(N - 1, float(H))
        active = f(low) > 1e-10
        assert np.all(f(high) < 0)
        for _ in range(43):
            mid = (low + high) / 2
            pos = f(mid) > 0
            low = np.where(pos, mid, low)
            high = np.where(pos, high, mid)
        return np.where(active, (low + high) / 2, 0)

    u, d, a, b = value(1.38)
    assert np.max(abs(logratio(u, d)[-1] - logratio(a, b)[-1])) < 1e-10
    results = np.column_stack(
        [np.full(N - 1, v) for v in (N, R, k)]
        + [
            np.arange(2, N + 1),
            threshold("rep"),
            threshold("global"),
            threshold("local"),
            N * (u[0] - d[0]),
            np.exp(logratio(u, d)),
            np.exp(logratio(a, b)),
        ]
    )
    for col in [4, 5, 6]:
        vals = results[:, col]
        print(col, "peak m,L", vals.argmax() + 2, vals.max(), "m=N", vals[-1], flush=True)
    return results


header = "N,R,kappa,m,L_rep,L_fix,L_contest,NP1_minus_1_at_1.38,Nphi_at_1.38,contest_Nphi_at_1.38"


def save(name, arr):
    np.savetxt(root / name, arr, header=header, comments="", delimiter=",", fmt="%.14g")


def curve(N, R, k, L, order, step):
    u, d, a, b = grid(N, R, k, [L], order, step)[0]
    m = np.arange(2, N + 1)
    x = np.arange(1, N)[:, None] / N
    l = np.vstack([np.zeros(N - 1), np.cumsum(np.log(d) - np.log(u), axis=0)])
    tails = np.logaddexp.accumulate(l[::-1], axis=0)[::-1]
    h = N // 2
    reach = -logsumexp(l[:h], axis=0)
    # Every successful path hits h. Subtract the log probability of reaching h from log fixation.
    finish = -tails[0] - reach

    P = u / (1 - x)
    series = np.column_stack(
        [
            np.full(N - 1, k),
            m,
            N * P[0] - 1,
            np.exp(logratio(u, d)),
            np.exp(logratio(a, b)),
            h * np.exp(reach),
            N / h * np.exp(finish),
        ]
    )
    assert np.all(series[:, 2] < 0)
    np.testing.assert_allclose(series[:, 3], series[:, 5] * series[:, 6], rtol=1e-12)
    return series, P


def critical(nodes, order, step):
    z = ch.chebpts1(nodes)
    vals = np.array([logratio(*grid(96, 120, 0.8 + 0.04 * j, [1.38], order, step)[0, :2]) for j in z])
    cf = ch.chebfit(z, vals, nodes - 1)
    assert np.max(ch.chebval(1.0, cf)) < 0 and np.min(ch.chebval(-1.0, cf)[1:]) > 0
    lo = np.full(95, -1.0)
    hi = -lo
    for _ in range(43):
        mid = (lo + hi) / 2
        pos = ch.chebval(mid, cf, tensor=False) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return np.where(np.arange(95) == 0, np.nan, 0.8 + 0.04 * (hi + lo) / 2)


def main():
    """Check Figure 6 and generate the replacement and population comparisons for Note 7."""
    rows = []
    for k in (0.795, 0.800, 0.805, 0.820):
        series, P = curve(96, 120, k, 1.38, 36, 0.22)
        if rows:
            np.testing.assert_allclose(series[:, 2], rows[0][:, 2], atol=1e-12, rtol=0)
            assert np.all(series[1:, 3] < rows[-1][1:, 3])
        rows.append(series)
        if k == 0.8:
            i, j = np.indices(P.shape)
            np.savetxt(
                root / "parent_states.csv",
                np.column_stack([i.ravel() + 1, j.ravel() + 2, P.ravel()]),
                delimiter=",",
                header="j,m,P",
                comments="",
            )
            m = series[:, 1]
            assert np.array_equal(series[:, 3] > 1, ((m >= 4) & (m <= 8)) | (m >= 49))
            assert np.array_equal(series[:, 4] > 1, m >= 58)
    np.savetxt(
        root / "curves.csv",
        np.vstack(rows),
        delimiter=",",
        header="kappa,m,NP1_minus1,Nphi,contest_Nphi,reach_ratio,finish_ratio",
        comments="",
    )
    # Bracket each neutral cost using the interpolated transition probabilities.
    base = generate(96, 120, 0.8, order=36, step=0.22, nodes=8)
    second = generate(96, 120, 0.8, order=26, step=0.28, nodes=7)
    print("threshold differences", abs(base - second).max())
    assert abs(base - second).max() < 1e-8
    save("cost96.csv", base)
    data = []
    for N in range(72, 121):
        # Keep the physical cost, payoff intensity and noise variance fixed.
        rates = [grid(N, N * 1.25, 0.8, [N * 1.25 * 0.0115], o, s)[0] for o, s in [(30, 0.25), (38, 0.2)]]
        v, w = [np.exp(logratio(*r[:2])) for r in rates]
        assert np.array_equal(v > 1, w > 1) and max(abs(v - w)) < 1e-8
        data.extend([N, m, y, z] for m, (y, z) in enumerate(zip(v, w), 2))
    np.savetxt(root / "population.csv", data, delimiter=",", header="N,m,Nphi,refined_Nphi", comments="")


if __name__ == "__main__":
    main()
