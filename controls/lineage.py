"""Visit and sensitivity profiles at m=3 in Fig. 6. Direct two-dimensional integration."""

import csv
from math import comb

import numpy as np
from scipy.special import roots_hermitenorm


def profile(order):
    N, nu, cost, kappa = 96, 1.25, 0.0115, 0.8
    i = np.arange(1, N)
    x = i / N
    z, w = roots_hermitenorm(order)
    weight = np.outer(w, w) / w.sum() ** 2
    p, loss = np.zeros_like(x), np.zeros_like(x)
    for row, j in enumerate(i):
        # The two log weights are relative to the singleton's weight.
        p[row] = comb(j, 3) / comb(N, 3)
        for n in (1, 2):
            prob = comb(j, n) * comb(N - j, 3 - n) / comb(N, 3)
            corr = x[row] if n == 1 else kappa**2 * x[row]
            h = (1 + corr) / 2
            mean = nu * cost * (3 - 2 * n)
            common = mean + np.sqrt(nu * (1 + h)) * z[:, None]
            contrast = np.sqrt(nu * (1 - h)) * z[None, :]
            a, b = np.exp(common + contrast), np.exp(common - contrast)
            total = 1 + a + b
            share = (1 if n == 1 else a + b) / total
            p[row] += prob * np.sum(weight * share)
            # Only a CCD triple contains a cooperator pair whose covariance changes with kappa.
            if n == 2:
                triple = np.sum(weight * a * b / total**3)
                loss[row] = prob * 4 * nu * kappa * x[row] * triple
    up, down = (1 - x) * p, x * (1 - p)
    s = np.r_[1.0, np.cumprod(down / up)]
    s /= s.sum()
    phi = s.cumsum()[:-1]
    # Solve for visits from one copy using the transposed transient system.
    mat = np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
    visits = np.linalg.solve(mat.T, np.eye(N - 1)[0])
    # Weight each visit by the fixation gain from a C birth instead of a D birth.
    weighted = visits * ((1 - x) * s[1:] + x * s[:-1])
    np.testing.assert_allclose(weighted, s[0] * (1 - phi) / (p * (1 - p)), atol=1.0e-11, rtol=1.0e-10)
    return np.column_stack((p, visits, weighted, loss, weighted * loss))


if __name__ == "__main__":
    data = profile(80)
    coarse = profile(64)
    totals = data[48:, 1:].sum(axis=0) / data[:, 1:].sum(axis=0)
    other = coarse[48:, 1:].sum(axis=0) / coarse[:, 1:].sum(axis=0)
    print(
        "m=3, fractions above 48 for visits, weighted visits, birth and fixation sensitivities",
        totals,
        "max change",
        max(abs(totals - other)),
    )
    np.testing.assert_allclose(totals, other, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(
        totals, [0.19972045, 0.20181262, 0.81606047, 0.77473216], atol=1.0e-7, rtol=0.0
    )
    with open("lineage.csv", "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "i",
                "P_i",
                "visits",
                "weighted_visits",
                "minus_dP_dkappa",
                "fixation_sensitivity_contribution",
            ]
        )
        out.writerows([j, *row] for j, row in enumerate(data, 1))
