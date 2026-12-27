"""Frequency dynamics in Note 5 and single-founder cutoffs in Note 6."""

import csv
from fractions import Fraction as F

import founder_sizes as founder
import numpy as np
from scipy.integrate import solve_ivp


def exposure():
    """Integrate the weak-selection ODE from the same frequency and exposure."""
    x0, s0, cost = F(1, 5), F(34, 25), F(11, 100)
    alpha, a = F(2, 3), F(5, 6)
    g0 = -cost + alpha * x0 * (1 - s0 * x0)
    equilibrium = (1 - cost / (alpha * x0)) / s0
    assert 0 < equilibrium < x0 < F(1, 4)
    assert g0 < 0 and -cost + alpha * F(1, 4) * (1 - s0 / 4) == 0
    assert -cost + alpha * x0 * (1 - s0 * equilibrium) == 0
    with open("exposure.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["m", "x0", "exposure", "G_initial", "x_limit", "tau_last", "x_last", "x_limit_exact"]
        )
        for constant, limit in ((True, equilibrium), (False, 0)):

            def drift(tau, y):
                x = y[0]
                # Both paths start at the same exposure. Only the feedback path tracks frequency.
                q = float(x0) if constant else x
                g = -float(cost) + float(alpha) * q * (1 - float(s0) * x)
                return [float(a) * x * (1 - x) * g]

            end = 2000
            sol = solve_ivp(
                drift, (0, end), [float(x0)], method="DOP853", rtol=1.0e-11, atol=1.0e-14, max_step=5
            )
            last = sol.y[0, -1]
            assert sol.success and abs(last - float(limit)) < 1.0e-10
            assert np.max(np.diff(sol.y[0])) < 1.0e-12
            writer.writerow(
                [
                    6,
                    float(x0),
                    "constant" if constant else "proportional",
                    float(g0),
                    float(limit),
                    end,
                    last,
                    limit,
                ]
            )


def intervals(k):
    """Neutral ties are omitted. Count sign changes in m, including m=2 (negative)."""
    m = np.arange(3, 97)
    assert k.shape == m.shape and np.all((0.76 < k) & (k < 0.84))
    edges = np.sort(np.r_[0.0, k, 1.0])
    assert np.all(np.diff(edges) > 0)
    requested = np.isin(m, np.r_[4:9, 49:97])
    # The sign pattern is constant between adjacent thresholds, so test each midpoint.
    signs = k[None, :] > ((edges[1:] + edges[:-1]) / 2)[:, None]
    changes = np.count_nonzero(
        np.diff(np.column_stack((np.zeros(len(signs), bool), signs)), axis=1), axis=1
    )
    assert changes.max() == 3
    for name, ok in (
        ("three_changes", changes == 3),
        ("sizes_4_8_and_49_96", (signs == requested).all(axis=1)),
    ):
        idx = np.flatnonzero(ok)
        assert len(idx) and np.all(np.diff(idx) == 1)
        lower, upper = edges[idx[0]], edges[idx[-1] + 1]
        yield name, lower, upper, m[np.argmin(abs(k - lower))], m[np.argmin(abs(k - upper))]


def sharing():
    """Recover all 94 thresholds, then check the four limiting sizes by direct integration."""
    k = founder.critical(17, 28, 0.25)[1:]
    check = founder.critical(13, 22, 0.30)[1:]
    assert max(abs(k - check)) < 1.0e-7
    with open("kappa.csv", "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["m", "kappa_star", "coarse"])
        out.writerows(zip(range(3, 97), k, check))
    windows = list(intervals(k))
    assert [(row[3], row[4]) for row in windows] == [(16, 96), (48, 49)]
    assert [(row[3], row[4]) for row in intervals(check)] == [(16, 96), (48, 49)]
    with open("windows.csv", "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "criterion",
                "lower",
                "upper",
                "m_lower",
                "m_upper",
                "Nphi_minus_1_lower",
                "Nphi_minus_1_upper",
            ]
        )
        for name, low, high, left, right in windows:
            errors = []
            for value, m in ((low, left), (high, right)):
                rates = founder.grid(96, 120, value, [1.38], 40, 0.195)
                # At a fixation threshold the ratio to neutral fixation is one.
                err = np.expm1(founder.logratio(*rates[0, :2])[m - 2])
                assert abs(err) < 1.0e-9
                errors.append(err)
            out.writerow([name, low, high, left, right, *errors])
            print(name, low, high, left, right, *errors)


if __name__ == "__main__":
    exposure()
    sharing()
