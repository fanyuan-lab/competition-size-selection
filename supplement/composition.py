"""Changes at fixed composition, cost thresholds and a frequency-dependent example."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from contests import check_covariance, mixed, normal, save
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit


def kernel(x, q, omega, beta, order, step, shared=False):
    """Return normalized bias for any cost and group size at this state."""
    z, w = normal(order)
    u = np.arange(-36.0, 20.0, step)
    dc, dd = (0.0, 0.0) if shared else (1 - 0.09 * q, 1 - q)
    contrast = np.sqrt(beta * (2 - dc - dd - 0.6 * omega * q)) * z

    def moments(y):
        a = np.exp(y)
        l = np.exp(-a)
        return l @ w, (a * l) @ w

    ld, jd = moments(u[:, None] + np.sqrt(beta * dd) * z)
    grid = np.arange(-80.0, 65.0, step / 8)
    lc, jc = moments(grid[:, None] + np.sqrt(beta * dc) * z)
    # A change in cost shifts the log weight, so the same transform can be reused.
    spline = CubicSpline(grid, np.stack((lc, jc), axis=1))

    def bias(c, m):
        l, j = spline(u[:, None] + contrast - beta * c).transpose(2, 0, 1)
        # Each of the other m-1 positions independently draws a C or D weight at frequency x.
        mix = x * l + (1 - x) * ld[:, None]
        return m * step * ((j - jd[:, None]) * mix ** (m - 1)).sum(axis=0) @ w

    return bias


def triples_cost(x, eta, order):
    z, w = normal(order)
    q = eta * x

    def logits(r):
        return np.sqrt(1.5 + 0.5 * r - 0.36 * q) * z[:, None] - np.log(
            2 * np.cosh(np.sqrt(0.5 * (1 - r)) * z)
        )

    a, b = logits(q), logits(0.09 * q)

    def excess(c):
        return (1 - x) * (w @ expit(a - c) @ w - 1 / 3) - x * (w @ expit(b + c) @ w - 1 / 3)

    return brentq(excess, -0.1, 0.4, xtol=2e-12)


def envelope(f, count):
    # Check the coarse scan for additional peaks before local refinement.
    x = np.linspace(0, 1, count)
    y = np.array([f(t) for t in x])
    idx = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    if len(idx) != 1:
        raise ArithmeticError((idx, y))
    i = idx[0]
    opt = minimize_scalar(
        lambda t: -f(t), bounds=(x[i - 1], x[i + 1]), method="bounded", options={"xatol": 1e-7}
    )
    assert opt.success and -opt.fun >= y.max() - 1e-10
    return [opt.x, -opt.fun, y[-1]]


def costs():
    eta = np.array([float(f"{v:.13g}") for v in np.linspace(0, 1, 61)])

    def scan(k, n):
        return np.array(
            [[e, *envelope(lambda t: triples_cost(t, e, k), n)] if e else [0, 0, 0, 0] for e in eta]
        )

    a, b = scan(32, 41), scan(56, 81)
    print("Exposure refinement", np.max(abs(a - b), axis=0))
    np.testing.assert_allclose(a[:, 2:], b[:, 2:], atol=1e-7, rtol=0)
    save("exposure", "eta,peak_x,maximum,maintenance", b)

    def scan_sizes(k, h, n):
        @lru_cache(None)
        def fn(t):
            return kernel(t, t, 0.6, 1, k, h)

        def cost(t, m):
            return brentq(lambda c: fn(t)(c, m), -0.05, 0.45, xtol=2e-11)

        result = [[2, 0, 0, 0]]
        for m in range(3, 13):
            result.append([m, *envelope(lambda t: cost(t, m), n)])
        return np.array(result)

    a, big = scan_sizes(28, 0.20, 31), scan_sizes(48, 0.1, 61)
    print("Size refinement", np.max(abs(a - big), axis=0))
    np.testing.assert_allclose(a[:, 2:], big[:, 2:], atol=3e-6, rtol=0)
    np.testing.assert_allclose(big[1, 2:], b[-1, 2:], atol=1e-7, rtol=0)
    # Test a cost inside each open band independently of the peak search.
    for m, _, upper, lower in big[1:]:
        probes = [lower / 2, (upper + lower) / 2, upper + 0.01, 0.03]
        signs = np.sign(
            [
                [fn(c, int(m)) for c in probes]
                for fn in [kernel(t, t, 0.6, 1, 32, 0.2) for t in np.linspace(0, 1, 101)]
            ]
        )
        for col, expected in zip(signs.T, [1, 2, 0, 2 if m == 3 else 1]):
            assert col[0] < 0 and np.count_nonzero(np.diff(col)) == expected
    print("Cost bands verified at 101 frequencies per probe")
    save("windows", "m,peak_x_zero_if_flat,maximum,maintenance", big)


def columns(name, names, *columns):
    np.savetxt(
        Path.cwd() / f"{name}.csv",
        np.column_stack(columns),
        delimiter=",",
        header=names,
        comments="",
        fmt="%.13g",
    )


def three_pool(x, cov, cost=0.04, beta=1.0, sigma=1.0, order=40):
    """Expected composition-specific shares for CDD and CCD."""
    cc, dd, cd = cov
    x, cc, dd, cd, cost = np.broadcast_arrays(x, cc, dd, cd, cost)
    check_covariance(cc, dd, cd)
    z, w = normal(order)
    shares = []
    for within, sign in [(dd, -1), (cc, 1)]:
        mean = sigma * np.sqrt((3 + within - 4 * cd) / 2)
        gap = sigma * np.sqrt((1 - within) / 2)
        logpair = np.logaddexp(gap[..., None] * z, -gap[..., None] * z)
        argument = (
            -beta * cost[..., None, None]
            + mean[..., None, None] * z[:, None]
            + sign * logpair[..., None, :]
        )
        shares.append(np.sum(expit(argument) * w[:, None] * w, axis=(-2, -1)))
    return shares


def drift3(x, cov, cost=0.04, beta=1.0, sigma=1.0, order=40):
    q1, q2 = three_pool(x, cov, cost, beta, sigma, order)
    return 3 * x * (1 - x) * ((1 - x) * (q1 - 1 / 3) + x * (q2 - 2 / 3))


def critical(x, eta, kappa, omega, order=36):
    x = np.asarray(x, dtype=float)
    cov = mixed(x, eta, kappa, omega)
    low, high = np.full_like(x, -0.5), np.full_like(x, 0.5)

    # Divide out x(1-x) so the boundary criteria are one-sided limits.
    def score(cost):
        q1, q2 = three_pool(x, cov, cost=cost, order=order)
        return (1 - x) * (q1 - 1 / 3) + x * (q2 - 2 / 3)

    if not (np.all(score(low) > 0) and np.all(score(high) < 0)):
        raise ValueError("The cost interval does not bracket every root.")
    for _ in range(34):
        mid = (low + high) / 2
        increase = score(mid) > 0
        low = np.where(increase, mid, low)
        high = np.where(increase, high, mid)
    return (low + high) / 2


def multiple_crossings():
    x = np.array([0.005, 0.20, 0.35, 0.50, 0.80, 0.999])
    cov = mixed(x, 0.2, 0.3, 1.0)
    control = (1.0, 1.0, 0.06 * x)
    gap = 20 * (0.5 - x)
    differences = [
        drift3(x, cov, cost=-gap, order=order) - drift3(x, control, cost=-gap, order=order)
        for order in [48, 80, 112]
    ]
    assert np.all(np.sign(differences) == np.array([-1, 1, -1, 1, -1, 1]))
    assert np.max(np.ptp(differences, axis=0)) < 1e-12
    columns("matched_affine_counterexample", "x,order48,order80,order112", x, *differences)


def calculate(order, step):
    z, w = normal(order)
    rows = []
    for x in np.linspace(0, 1, 121):
        # A singleton versus a pair of correlation r. The mean and half-gap
        # of the paired scores are independent Gaussian variables.
        def singleton(r, c):
            gap = np.sqrt((1 - r) / 2) * z
            mean = np.sqrt(1.5 + 0.5 * r - 0.6 * x) * z[:, None]
            return w @ expit(mean + c - np.logaddexp(gap, -gap)) @ w

        cc = singleton(1, 0.04) - singleton(0.09 * x, 0.04)
        dd = singleton(x, -0.04) - singleton(1, -0.04)
        a, b = 3 * x * x * (1 - x) * cc, 3 * x * (1 - x) ** 2 * dd

        def limit(dc, dd):
            if x == 0 or x == 1:
                return x
            return w @ expit(logit(x) - 0.04 + 0.5 * (dc - dd) + np.sqrt(2 - dc - dd - 0.6 * x) * z)

        ps, fs = [kernel(x, x, 1, 1, order, step, s) for s in (False, True)]
        delta = [x * (1 - x) * (ps(0.04, m) - fs(0.04, m)) for m in (2, 3, 5, 10)]
        rows.append([x, cc, dd, a, b, a + b, *delta, limit(1 - 0.09 * x, 1 - x) - limit(0, 0)])
    return np.array(rows)


if __name__ == "__main__":
    a, b = calculate(32, 0.2), calculate(64, 0.1)
    for u, v in [(a, b), (b[:, 5], b[:, 7])]:
        print("Maximum absolute difference", abs(u - v).max())
        np.testing.assert_allclose(u, v, atol=1e-7, rtol=0)
    assert np.all(b[1:-1, 3] > 0) and np.all(b[1:-1, 4] < 0)
    b[:, 6] = 0  # exact pair invariance
    save("composition", "x,delta_Q2,delta_Q1,CCD,CDD,sum,m2,m3,m5,m10,infinite", b)
    costs()
    multiple_crossings()
    x = np.linspace(0, 1, 121)
    curve = critical(x, 1.0, 0.3, 0.3)
    assert np.max(abs(curve - critical(x, 1.0, 0.3, 0.3, order=54))) < 1e-8
    columns("cost_curves", "x,exact,weak", x, curve, 0.91 * x * (1 - x) / 3)

    # Resolve sign changes over the whole frequency grid for each eta and cost.
    eta_grid = np.linspace(0, 1, 61)
    grid = np.linspace(0, 1, 241)
    cc = np.linspace(0.0005, 0.0815, 163)
    rows = []
    for eta in eta_grid:
        threshold = critical(grid, eta, 0.3, 0.6, order=24)
        positive = threshold[:, None] > cc
        entries = (positive[1:] != positive[:-1]).sum(axis=0)
        regime = np.where(entries > 2, 3, np.where(positive[-1], 2, np.where(positive.any(axis=0), 1, 0)))
        rows.extend(zip(np.full(len(cc), eta), cc, regime))
    # Compare grid classifications to the independently optimised cost boundaries.
    exposure, cost, regime = np.array(rows).T
    peak, maintenance = np.loadtxt("exposure.csv", delimiter=",", skiprows=1)[:, 2:4].T
    idx = np.searchsorted(eta_grid, exposure)
    from_boundaries = np.where(cost > peak[idx], 0, np.where(cost < maintenance[idx], 2, 1))
    np.testing.assert_array_equal(regime, from_boundaries)
    columns("classification", "eta,c,regime,from_boundaries", exposure, cost, regime, from_boundaries)
