"""Evaluate two weak-selection examples at positive intensities (Notes 5 and 7)."""

import csv
from functools import lru_cache
from math import comb

import numpy as np
from scipy.special import roots_hermitenorm


@lru_cache(maxsize=4)
def cubature(m, order):
    """Product Gauss–Hermite rule for m-1 independent standard normal contrasts."""
    z, weights = roots_hermitenorm(order)
    weights /= weights.sum()
    idx = np.indices([order] * (m - 1)).reshape(m - 1, -1)
    return z[idx], weights[idx].prod(axis=0)


def share(m, n, x, kappa, omega, cost, beta, order):
    """Condition on a mixed composition and divide all weights by the last defector's."""
    assert 0 < n < m
    cov = np.full((m, m), x * kappa * omega)
    cov[:n, :n] = x * kappa * kappa
    cov[n:, n:] = x
    np.fill_diagonal(cov, 1.0)
    # Subtract the last score from every other score. Its weight then equals one.
    diff = np.eye(m)[:-1]
    diff[:, -1] = -1.0
    z, w = cubature(m, order)
    scores = np.sqrt(beta) * np.linalg.cholesky(diff @ cov @ diff.T) @ z
    scores[:n] -= beta * cost
    weights = np.exp(scores)
    return w @ (weights[:n].sum(axis=0) / (1.0 + weights.sum(axis=0)))


def growth(beta, order):
    """Fig. 4b at x=1/2.72, the maximizer of the weak gradient only."""
    m, x = 5, 1 / 2.72
    total = 0.0
    for n in range(1, m):
        q = share(m, n, x, 0.6, 0.0, 0.11, beta, order)
        # Pure groups have zero bias. Here the remaining compositions have binomial weights.
        total += comb(m, n) * x**n * (1 - x) ** (m - n) * (q - n / m)
    return total / (beta * (m - 1) / m * x * (1 - x))


def founder(beta, order):
    """Fig. 5a. Solve the full transient system using hypergeometric probabilities."""
    N, m = 6, 3
    p = np.zeros(N - 1)
    for i in range(1, N):
        for n in range(1, m + 1):
            q = 1.0 if n == m else share(m, n, i / N, 0.3, 1.0, 0.05, beta, order)
            p[i - 1] += comb(i, n) * comb(N - i, m - n) / comb(N, m) * q
    x = np.arange(1, N) / N
    up, down = (1 - x) * p, x * (1 - p)
    system = np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
    # Only the transition from N-1 to fixation contributes to the right-hand side.
    phi = np.linalg.solve(system, np.eye(N - 1)[-1] * up[-1])
    np.testing.assert_allclose(phi[0], 1 / (1 + np.cumprod(down / up).sum()), rtol=1.0e-13)
    return phi[0] - 1 / N


if __name__ == "__main__":
    with open("finite_checks.csv", "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["figure", "quantity", "beta", "order", "value", "check_order", "check"])
        for fig, label, fun, steps, orders in (
            (4, "scaled_bias_at_weak_peak", growth, (0.005, 0.01), (12, 9)),
            (5, "phi_1_minus_1_over_6", founder, (0.1, 0.5), (56, 32)),
        ):
            for sign, beta in zip((1, -1), steps):
                value, check = (fun(beta, order) for order in orders)
                assert min(sign * value, sign * check) > 0 and abs(value - check) < 1.0e-10
                print(fig, label, beta, value, check)
                out.writerow([fig, label, beta, orders[0], value, orders[1], check])
