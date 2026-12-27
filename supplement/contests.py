"""Finite sampling, feedback and fixation. See Supplementary Figures 1, 3 and 5."""

from functools import lru_cache
from math import comb

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, roots_hermitenorm


@lru_cache
def normal(order):
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Expected a positive integer quadrature order.")
    nodes, weights = roots_hermitenorm(order)
    return nodes, weights / weights.sum()


def mixed(x, eta=1.0, kappa=0.6, omega=0.0):
    """Return the CC, DD and CD covariances at unit marginal variance."""
    if not (
        0 <= eta <= 1
        and 0 <= kappa <= 1
        and -1 <= omega <= 1
        and np.all((0 <= np.asarray(x)) & (np.asarray(x) <= 1))
    ):
        raise ValueError("Invalid frequency or environmental loading.")
    return eta * x * kappa**2, eta * x, eta * x * omega * kappa


def check_covariance(cc, dd, cd):
    """Check the shared two-strategy covariance, allowing singular factors."""
    cc, dd, cd = np.broadcast_arrays(cc, dd, cd)
    if (
        not all(np.isfinite(a).all() for a in (cc, dd, cd))
        or np.any((cc < 0) | (cc > 1) | (dd < 0) | (dd > 1))
        or np.any(np.abs(cd) > np.sqrt(cc) * np.sqrt(dd) * (1 + 8 * np.finfo(float).eps))
    ):
        raise ValueError("Invalid shared covariance at unit individual variance.")


def founder(n, lam, order, shared):
    """Integrate singleton vs pair using independent mean contrast and half-gap."""
    z, w = normal(order)
    beta = lam / n
    j = np.arange(1.0, n)
    x = j / n

    def singleton(r, sign):
        if shared:
            r = np.ones_like(x)
        scale = np.sqrt(beta * (1.5 + 0.5 * r - 0.6 * x))
        gap = np.sqrt(0.5 * beta * (1 - r))
        ans = np.zeros_like(x)
        for node, mass in zip(z, w):
            offset = sign * 0.04 * beta - np.log(2 * np.cosh(gap * node))
            ans += mass * (expit(offset[:, None] + scale[:, None] * z) @ w)
            if shared:
                return ans / mass
        return ans

    # Subtract neutral shares within each mixed composition.
    delta = (
        3
        * x
        * (n - j)
        / ((n - 1) * (n - 2))
        * ((n - j - 1) * (singleton(x, -1) - 1 / 3) - (j - 1) * (singleton(0.09 * x, 1) - 1 / 3))
    )
    ratios = np.log1p(-delta / (1 - x)) - np.log1p(delta / x)
    return n * np.exp(-logsumexp(np.r_[0.0, np.cumsum(ratios)]))


def save(name, fields, rows, fmt="%.14g"):
    np.savetxt(name + ".csv", rows, delimiter=",", comments="", header=fields, fmt=fmt)


def pool(n, order, step):
    """Integrate all feasible compositions at fixed population count."""
    z, w = normal(order)
    t = np.exp(np.arange(-32.0, 12.0, step))
    lookup = {}
    for j in range(1, n):
        x = j / n

        # Divide all weights by the shared D factor. Only its contrast remains.
        def moments(r):
            y = np.exp(np.sqrt(0.1 * (1 - r)) * z)
            return y

        c = np.exp(-0.004 - 0.7 * np.sqrt(0.1 * x) * z[:, None]) * moments(0.09 * x)
        d = moments(x)
        L = np.exp(-t[:, None, None] * c)
        J = ((L * c) @ w) * t[:, None] * w
        C, D = L @ w, np.exp(-t[:, None] * d) @ w
        # Integrate i C weights against k D weights using the Laplace identity.
        mat = np.array([(J * C**i).sum(axis=1) * (i + 1) * step for i in range(j)])
        Q = mat @ np.array([D**k for k in range(1, n - j + 1)]).T
        lookup[j] = Q
    results, states = [], []
    for m in range(2, n + 1):
        x = np.arange(1, n) / n
        p, local = np.zeros(n - 1), np.zeros(n - 1)
        for j in range(1, n):
            for i in range(max(0, m - n + j), min(j, m) + 1):
                prob = comb(j, i) * comb(n - j, m - i) / comb(n, m)
                # Pure contests have known outcomes. The lookup table starts at one of each type.
                q = (i == m) if i in (0, m) else lookup[j][i - 1, m - i - 1]
                p[j - 1] += prob * q
                local[j - 1] += prob * q * (1 - i / m)
        drift = p - x

        def solve(up, down):
            A = np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
            visits = np.linalg.inv(A)[0]
            phi = visits[-1] * up[-1]
            check = 1 / (1 + np.cumprod(down / up).sum())
            np.testing.assert_allclose([phi, 1 / n + visits @ drift / n], check, atol=2e-12, rtol=0)
            return phi, visits

        phi, g = solve((1 - x) * p, x * (1 - p))
        # Within-contest replacement preserves the mean drift, so loss equals gain minus drift.
        loc, _ = solve(local, local - drift)
        results.append([n, m, p[0], phi, loc])
        if m == 3:
            states.extend(zip([n] * (n - 1), range(1, n), drift, g, g * drift / n))
    return np.array(results), np.array(states)


def crossing():
    def limit(lam):
        def slope(a, b, c):
            return (
                1
                / quad(lambda y: np.exp(-lam * y * (a + b * y + c * y * y) / 1350), 0, 1, epsabs=1e-12)[0]
            )

        return slope(-36, 105, -49) - slope(264, -345, 60)

    grid = np.arange(190, 226, 1)
    rows = [grid, [limit(l) for l in grid]]
    roots = [[0, brentq(limit, 190, 225)]]
    for n in [1000, 10000, 100000]:

        def diff(lam, k=16):
            return founder(n, lam, k, False) - founder(n, lam, k, True)

        root = brentq(diff, 190, 225, xtol=1e-6)
        roots.append([n, root])
        print("crossing", n, root, diff(root, 22), flush=True)
        assert abs(diff(root, 22)) < 1e-7
        rows.append([diff(l) for l in grid])
    save("crossing", "lambda,limit,N1000,N10000,N100000", np.array(rows).T)
    save("roots", "N_zero_for_limit,lambda", roots)


def founders():
    rows = []
    for n in range(3, 31):
        a = pool(n, 16, 0.25)[0]
        b, visits = pool(n, 24, 0.125)
        if n in (12, 24):
            np.testing.assert_allclose(a[:, 2:4], b[:, 2:4], atol=1e-12, rtol=0)
            save(f"size{n}", "N,m,recruitment,global_phi,local_phi", b)
            save(f"visits{n}", "N,count,drift,visits,contribution", visits)
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
        for _, m, p, f, _ in b:
            # Integer numerators preserve ties at (14,10) and (15,14).
            m = int(m)
            rec = (35 * (m - 2) - 2 * m * n) / (50 * m * n)
            fix = (91 * (m - 2) * (n + 1) - 24 * m * n) / (600 * m * n)
            rows.append([n, m, n * p - 1, n * f - 1, rec, fix])
    save(
        "founder_grid", "N,m,relative_recruitment,relative_fixation,weak_rec_margin,weak_fix_margin", rows
    )
    y = np.array(rows)
    assert len(y) == 434
    assert set(map(tuple, y[y[:, 4] == 0, :2])) == {(14, 10), (15, 14)}
    assert set(map(tuple, y[y[:, 2] * y[:, 4] < 0, :2])) == {(13, 8), (15, 15)}
    assert np.all(y[:, 3] * y[:, 5] > 0)
    print("Founder discrepancies", np.sum(y[:, 2:4] * y[:, 4:] < 0, axis=0), flush=True)


def finite_scan(order, step):
    """Divide by the common D factor, then integrate every composition."""
    z, w = normal(order)
    t = np.exp(np.arange(-35.0, 29.0, step))
    c = np.exp(-0.04 + np.sqrt(0.952) * z[:, None] + np.sqrt(0.748) * z)
    d = np.exp(np.sqrt(0.3) * z)
    e = np.exp(-t[:, None, None] * c)
    lc, ld = e @ w, np.exp(-t[:, None] * d) @ w
    focal = t[:, None] * ((e * c) @ w) * w * step
    a = np.array([(focal * lc**i).sum(axis=1) * (i + 1) for i in range(140)])
    q = a @ np.array([ld**i for i in range(61)]).T
    np.testing.assert_allclose(q[:, 0], 1, atol=2e-10, rtol=0)
    rows = []
    for n in range(10, 201, 10):
        j = 7 * n // 10
        for m in range(2, n + 1):
            p = sum(
                comb(j, i) * comb(n - j, m - i) * q[i - 1, m - i]
                for i in range(max(1, j + m - n), min(j, m) + 1)
            ) / comb(n, m)
            rows.append([n, m, p - 0.7])
    return np.array(rows)


def triples(q, omega, beta, cost, order):
    """C share with one C and excess C share with two C, relative to neutrality."""
    z, w = normal(order)

    def excess(r, delta):
        contrast = np.sqrt(beta * (1.5 + 0.5 * r - 0.6 * omega * q)) * z
        gap = np.sqrt(0.5 * beta * (1 - r)) * z
        y = beta * delta + contrast[:, None] - np.log(2 * np.cosh(gap))
        return w @ expit(y) @ w - 1 / 3

    return excess(q, -cost), -excess(0.09 * q, cost)


def feedback(x, q, order):
    a, b = triples(q, 0.3, 1.0, 0.03, order)
    return 3 * ((1 - x) * a + x * b)


def thresholds(n, q0, eta):
    """First-order cost cutoffs for m=3, kappa=.3, omega=chi=v=1."""
    slope = eta - q0
    return (
        0.7 * (q0 + slope / n) / 3,
        (q0 * (3 * 0.7 - 0.49) / 3 + slope * 0.91 * (n + 1) / (6 * n)) / 3,
    )


def direct(n, q0, eta, beta):
    # Recover cutoffs from scaled biases at zero cost by a finite birth–death chain.
    j = np.arange(1, n)
    x = j / n
    a, b = np.array([triples(q0 + (eta - q0) * y, 1.0, beta, 0.0, 20) for y in x]).T
    drift = 3 * x * (n - j) * ((n - j - 1) * a + (j - 1) * b) / ((n - 1) * (n - 2))
    log_ratio = np.log1p(-drift / (1 - x)) - np.log1p(drift / x)
    phi = 1 / (1 + np.exp(np.cumsum(log_ratio)).sum())
    return np.array([n * drift[0], 2 * (phi - 1 / n)]) * 1.5 / beta


def main():
    low, high = finite_scan(32, 0.25), finite_scan(56, 0.125)
    print("Finite sampling maximum discrepancy", abs(low - high).max())
    np.testing.assert_allclose(low, high, atol=1e-9, rtol=0)
    save("sampling", "N,m,bias", high)
    first = []
    for n in np.unique(high[:, 0]):
        selected = high[(high[:, 0] == n) & (high[:, 2] > 0)]
        first.append([n, selected[0, 1] if len(selected) else 0])
    print("First positive m (zero if absent)", np.array(first, dtype=int).T)
    save("first", "N,first_positive_m_or_zero", first)

    grid = np.linspace(0, 1, 241)

    def compare(order):
        return np.array([[x, feedback(x, x, order), feedback(x, 0.5, order)] for x in grid])

    low, high = compare(48), compare(80)
    print("Feedback maximum discrepancy", abs(low - high).max())
    np.testing.assert_allclose(low, high, atol=1e-9, rtol=0)
    save("feedback", "x,proportional,constant", high)
    roots = [brentq(lambda x: feedback(x, x, 80), a, b) for a, b in [(0, 0.5), (0.5, 1)]]
    roots.append(brentq(lambda x: feedback(x, 0.5, 80), 0, 1))
    print("Equilibria", roots)
    np.testing.assert_allclose(roots[:2], [0.1753211, 0.8408574], atol=1e-6, rtol=0)
    save("equilibria", "entry,stable,constant_stable", [roots])
    save(
        "thresholds",
        "N,rec_x,fix_x,rec_constant,fix_constant",
        [[n, *thresholds(n, 0, 1), *thresholds(n, 0.5, 0.5)] for n in range(3, 121)],
    )
    checks = []
    for n in [3, 6, 12, 24, 60, 120]:
        for q0, eta in [(0, 1), (0.5, 0.5), (0.2, 0.8), (0.7, 0.3)]:
            exact = thresholds(n, q0, eta)
            estimate = 2 * direct(n, q0, eta, 5e-5) - direct(n, q0, eta, 1e-4)
            checks.append([n, q0, eta, *exact, *estimate])
    rows = np.array(checks)
    print("Extrapolated cutoff error", abs(rows[:, 3:5] - rows[:, 5:]).max())
    np.testing.assert_allclose(rows[:, 3:5], rows[:, 5:], atol=3e-8, rtol=0)
    save("threshold_check", "N,q0,eta,rec,fix,rec_chain,fix_chain", rows)


if __name__ == "__main__":
    main()
    founders()
    crossing()
    y = np.linspace(-2.5, 1.3, 301)
    softplus = np.logaddexp(0, 2 * np.log(2) * y) / np.log(2)
    save(
        "weights",
        "y,exponential,softplus,bounded",
        np.c_[y, np.exp(y), softplus, 1 + np.tanh(y)],
        fmt="%.17g",
    )
    k = np.linspace(0, 1, 201)
    save("boundary", "kappa,omega_boundary", np.c_[k, k], fmt="%.17g")
