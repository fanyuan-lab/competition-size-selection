"""Calculate full-kernel and analytic inputs for the revised figures."""

from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit

HERE = Path(__file__).resolve().parent
from pool import check_covariance, full_pool, mixed, normal

DATA = HERE / "results"


def save(name, names, *columns):
    np.savetxt(
        DATA / f"{name}.csv",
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


def moments_ratio(sigma, m, order=120, step=0.05):
    z, w = normal(order)
    y = np.arange(-50.0, 50.01, step)
    t_w = np.exp(np.clip(y[:, None] + sigma * z, -745, 45))
    l = np.exp(-t_w) @ w
    d = (t_w * np.exp(-t_w)) @ w
    return (m - 2) / 2 * np.sum(d**3 * l ** (m - 3)) / np.sum(d**2 * l ** (m - 2))


def cyclic(m):
    matrix = np.array([[0, -0.13, 0.10], [0.10, 0, -0.13], [-0.13, 0.10, 0]])
    matrix -= 0.03 * (m - 2) / m * np.eye(3)

    def flow(_, x):
        payoffs = matrix @ x
        return x * (payoffs - x @ payoffs)

    duration = 350 if m == 3 else 650
    t = np.linspace(0, duration, 1301)
    start = np.array([0.60, 0.27, 0.13])
    sol = solve_ivp(flow, (0, duration), start, rtol=2e-10, atol=1e-12, t_eval=t)
    assert sol.success and np.max(abs(sol.y.sum(axis=0) - 1)) < 1e-10
    save(f"fig5_m{m}", "t,R,P,S", t, *sol.y)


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
    save("matched_affine_counterexample", "x,order48,order80,order112", x, *differences)


def main():
    DATA.mkdir(exist_ok=True)
    x = np.linspace(0, 1, 121)
    cov = mixed(x, kappa=0.3, omega=1)
    ss = (1.0, 1.0, 0.3 * x)
    three = drift3(x, cov) - drift3(x, ss)
    five = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        value = x[i]
        five[i] = (
            full_pool(value, [5], mixed(value, kappa=0.3, omega=1), sigma=1.0, order=70, step=0.07)[
                0
            ]
            - full_pool(value, [5], (1.0, 1.0, 0.3 * value), sigma=1.0, order=70, step=0.07)[0]
        )
    for i in range(10, 120, 10):
        value = x[i]
        refine = (
            full_pool(
                value, [5], mixed(value, kappa=0.3, omega=1), sigma=1.0, order=120, step=0.03
            )[0]
            - full_pool(value, [5], (1.0, 1.0, 0.3 * value), sigma=1.0, order=120, step=0.03)[0]
        )
        assert abs(five[i] - refine) < 4e-8
    assert np.max(abs(three - (drift3(x, cov, order=60) - drift3(x, ss, order=60)))) < 1e-10
    save("fig1c", "x,m2,m3,m5", x, np.zeros_like(x), three, five)

    panels = []
    for beta, sigma in [(1.0, 1.0), (1.0, 2.0)]:
        for eta, kappa, omega in [(0.5, 0.8, 0.75), (0.75, 0.6, 2 / 3), (1, 0.3, 1)]:
            res = drift3(x, mixed(x, eta, kappa, omega), beta=beta, sigma=sigma, order=60)
            panels.append(res)
        assert np.min(np.diff(panels[-3:], axis=0)) >= -1e-12
    save("fig2c", "x,M1_s1,M2_s1,opt_s1,M1_s2,M2_s2,opt_s2", x, *panels)

    costs = critical(x, 1.0, 0.3, 0.3)
    assert np.max(abs(costs - critical(x, 1.0, 0.3, 0.3, order=54))) < 1e-8
    save("fig4a", "x,exact,weak", x, costs, 0.91 * x * (1 - x) / 3)
    for lo, hi in [(0.05, 0.5), (0.5, 0.98)]:
        root = brentq(
            lambda q: float(drift3(q, mixed(q, 1.0, 0.3, 0.3), cost=0.03, order=60)), lo, hi
        )
        print("Fig4A root:", root)

    # Resolve sign changes over the whole frequency grid for each eta and cost.
    eta_grid = np.linspace(0, 1, 61)
    grid = np.linspace(0, 1, 241)
    cc = np.linspace(0.0005, 0.0815, 163)
    rows = []
    for eta in eta_grid:
        threshold = critical(grid, eta, 0.3, 0.6, order=24)
        positive = threshold[:, None] > cc
        entries = (positive[1:] != positive[:-1]).sum(axis=0)
        regime = np.where(
            entries > 2, 3, np.where(positive[-1], 2, np.where(positive.any(axis=0), 1, 0))
        )
        rows.extend(zip(np.full(len(cc), eta), cc, regime))
    save("fig4c", "eta,c,regime", *np.array(rows).T)

    sigmas = np.linspace(0, 4, 81)
    sizes = [3, 5, 10, 20]
    ratios = np.array([[moments_ratio(sigma, m) for m in sizes] for sigma in sigmas])
    ref = np.array(
        [[moments_ratio(sigma, m, order=180, step=0.025) for m in sizes] for sigma in sigmas[::10]]
    )
    assert np.max(abs(ratios[::10] - ref)) < 1e-5
    assert np.max(abs(ratios[0] - (np.array(sizes) - 2) / sizes)) < 1e-14
    save("fig4d", "sigma,m3,m5,m10,m20", sigmas, *ratios.T)
    cyclic(3)
    cyclic(6)
    multiple_crossings()


if __name__ == "__main__":
    main()
