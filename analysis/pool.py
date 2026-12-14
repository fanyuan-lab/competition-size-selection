"""Deterministic quadrature for independent-label finite and infinite pools."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit, logit, roots_hermitenorm


@lru_cache
def normal(order):
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Expected a positive integer quadrature order.")
    nodes, weights = roots_hermitenorm(order)
    return nodes, weights / weights.sum()


def mixed(x, eta=1.0, kappa=0.6, omega=0.0):
    """Return the CC, DD and CD covariances at unit marginal variance."""
    if not (0 <= eta <= 1 and 0 <= kappa <= 1 and -1 <= omega <= 1
            and np.all((0 <= np.asarray(x)) & (np.asarray(x) <= 1))):
        raise ValueError("Invalid frequency or environmental loading.")
    return eta * x * kappa**2, eta * x, eta * x * omega * kappa


def check_covariance(cc, dd, cd):
    """Check the shared two-strategy covariance, allowing singular factors."""
    cc, dd, cd = np.broadcast_arrays(cc, dd, cd)
    if (not all(np.isfinite(a).all() for a in (cc, dd, cd))
            or np.any((cc < 0) | (cc > 1) | (dd < 0) | (dd > 1))
            or np.any(np.abs(cd) > np.sqrt(cc) * np.sqrt(dd) * (1 + 8*np.finfo(float).eps))):
        raise ValueError("Invalid shared covariance at unit individual variance.")


def check_parameters(x, beta, sigma, cost):
    if not (0 <= x <= 1 and np.isfinite([beta, sigma, cost]).all() and min(beta, sigma) >= 0):
        raise ValueError("Invalid frequency, intensity or cost.")


def noise(cov):
    # Private variances and the variance of the shared C minus D contrast.
    cc, dd, cd = cov
    check_covariance(cc, dd, cd)
    return 1 - cc, 1 - dd, max(0., cc + dd - 2 * cd)


def full_pool(x, pools, cov, beta=1.0, sigma=4.0, cost=0.04, order=100, step=0.05, extent=60):
    """Compute P_m - x through a Laplace integral conditional on shared noise."""
    pools = np.atleast_1d(pools)
    if pools.ndim != 1 or not np.issubdtype(pools.dtype, np.integer) or np.any(pools < 2):
        raise ValueError("Pool sizes must be integers of at least two.")
    check_parameters(x, beta, sigma, cost)
    if not np.isfinite([step, extent]).all() or not 0 < step <= extent:
        raise ValueError("Check the frequency, quadrature grid and intensities.")
    dc, dd, variance = noise(cov)
    nodes, weights = normal(order)
    shifts = -beta * cost + sigma * np.sqrt(variance) * nodes
    log_t = np.arange(-extent, extent + step / 2, step)
    margins = max(abs(shifts))
    log_grid = np.arange(-extent - margins - step, extent + margins + 2 * step, step)

    def transform(arguments, private):
        wt = np.exp(np.clip(arguments[:, None] + sigma * np.sqrt(private) * nodes, -745, 45))
        return np.column_stack((-np.expm1(-wt) @ weights, (wt * np.exp(-wt)) @ weights))

    cooperator = CubicSpline(log_grid, transform(log_grid, dc))
    lc, qc = cooperator(log_t[None, :] + shifts[:, None]).transpose(2, 0, 1)
    ld, qd = transform(log_t, dd).T
    # L is the Laplace transform of a randomly labelled candidate's weight.
    one_minus_l = np.clip(x * lc + (1 - x) * ld, 0, 1 - np.finfo(float).eps)
    log_l = np.log1p(-one_minus_l)
    centered = qc - qd
    centered[:, [0, -1]] *= 0.5
    integrals = np.array(
        [weights @ np.sum(centered * np.exp((m - 1) * log_l), axis=1) for m in pools]
    )
    return pools * x * (1 - x) * step * integrals


def large_pool(x, cov, beta=1.0, sigma=4.0, cost=0.04, order=240):
    """Return P_inf - x and the first two coefficients of P_m - P_inf."""
    check_parameters(x, beta, sigma, cost)
    dc, dd, variance = noise(cov)
    nodes, weights = normal(order)
    if not 0 < x < 1:
        raise ValueError("The large-pool moment ratios require an interior frequency.")
    p = expit(
        logit(x) - beta * cost + 0.5 * sigma**2 * (dc - dd) + sigma * np.sqrt(variance) * nodes
    )
    q = 1 - p

    def moments(n):
        power = 0.5 * n * (n - 1) * sigma**2
        mc = x * (p / x) ** n * np.exp(power * dc)
        md = (1 - x) * (q / (1 - x)) ** n * np.exp(power * dd)
        return mc + md, q * mc - p * md

    second, contrast2 = moments(2)
    _, contrast3 = moments(3)
    return (
        weights @ (p - x),
        -weights @ contrast2,
        weights @ (contrast3 + (1 - 3 * second) * contrast2),
    )


def small_pool(x, cov, beta=1.0, sigma=4.0, cost=0.04, order=240):
    """Independent direct Gaussian integration of P_2 - x and P_3 - x."""
    check_parameters(x, beta, sigma, cost)
    cc, dd, cd = cov
    check_covariance(cc, dd, cd)
    nodes, weights = normal(order)
    mixed_pair = expit(-beta * cost + sigma * np.sqrt(2 * (1 - cd)) * nodes)
    q2 = 2 * x * (1 - x) * (weights @ mixed_pair - 0.5)
    shares = []
    for within, sign in [(dd, -1), (cc, 1)]:
        mean = sigma * np.sqrt((3 + within - 4 * cd) / 2) * nodes
        gap = sigma * np.sqrt((1 - within) / 2) * nodes
        score = -beta * cost + mean[:, None] + sign * np.logaddexp(gap, -gap)
        shares.append(weights @ expit(score) @ weights)
    q3 = 3 * x * (1 - x) * ((1 - x) * (shares[0] - 1 / 3) + x * (shares[1] - 2 / 3))
    return np.array([q2, q3])
