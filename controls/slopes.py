"""Fig. 2. Separate estimating a derivative from predicting a finite change.

The calibration uses sizes 2 and 3 only. The other sizes are reserved for checking.
All inputs are computed probabilities without observation noise.
"""

import csv

import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import hypergeom

N = 60
I = np.arange(1, N)
M = np.arange(2, N + 1)
X = I / N
A = (M - 1) / M
ALPHA = (M - 2) / M
STEPS = (0.001, 0.01, 0.025, 0.10)
H = hypergeom.pmf(np.arange(N + 1)[None, None, :], N, N - I[None, :, None], M[:, None, None])
assert np.max(abs(H.sum(axis=-1) - 1)) < 1e-12  # Last index counts D in the contest.


def tangents():
    """Analytic derivatives divided by a_m, ordered by size then current or founder count."""
    gradient = -0.085 + np.outer(ALPHA, 0.5 * (59 - I) / 58)
    d = N / (N - 1) * X * (1 - X) * gradient
    v0 = np.minimum.outer(I, I) * (N - np.maximum.outer(I, I)) * N / (I * (N - I))
    return d, d @ v0.T / N


def finite(beta, order, dy):
    """Evaluate the full finite-strength chain, independently of its weak expansion."""
    z, w = roots_hermitenorm(order)
    w /= w.sum()
    # Remove the shared D factor. Var(Zc-Zd) = .1+.6-2(.1) = .5.
    # Variances of the independent components for C and D are .9 and .4.
    y = np.arange(-42, 12, dy)
    t_wc = np.exp(
        y[:, None, None]
        + np.sqrt(0.5 * beta) * z[None, :, None]
        - beta * 0.085
        + np.sqrt(0.9 * beta) * z[None, None, :]
    )
    lc = np.exp(-t_wc) @ w
    jc = (t_wc * np.exp(-t_wc)) @ w
    t_wd = np.exp(y[:, None] + np.sqrt(0.4 * beta) * z[None, :])
    ld = np.exp(-t_wd) @ w
    # Integrate 1/sum(W) by a Laplace transform, with t = exp(y).
    c = np.array([np.sum(jc * lc**k * w, axis=1) for k in range(N)])
    d = ld ** np.arange(N + 1)[:, None]
    shares = dy * (c @ d.T) * np.arange(1, N + 1)[:, None]
    assert np.max(abs(shares[:, 0] - 1)) < 1e-11
    shares[:, 0] = 1
    shares = np.vstack((np.zeros((1, N + 1)), shares))
    n_d = np.arange(N + 1)
    n_c = np.maximum(M[:, None] - n_d, 0)
    p = np.einsum("mij,mj->mi", H, shares[n_c, n_d])
    assert np.all((0 < p) & (p < 1))
    # Each row accumulates log loss-to-gain ratios over increasing cooperator counts.
    log_weights = np.cumsum(np.log(X * (1 - p) / ((1 - X) * p)), axis=1)
    sums = np.cumsum(np.column_stack((np.ones(len(M)), np.exp(log_weights))), axis=1)
    phi = sums[:, :-1] / sums[:, [-1]]
    ext = np.column_stack((np.zeros(len(M)), phi, np.ones(len(M))))
    residual = (1 - X) * p * (ext[:, 2:] - phi) - X * (1 - p) * (phi - ext[:, :-2])
    assert np.max(abs(residual)) < 1e-12
    return p - X, phi - X


def predict(inputs):
    assert inputs.shape == (2, N - 1)
    return inputs[0] + np.outer(3 * ALPHA, inputs[1] - inputs[0])


def evaluate(order, dy, save_details=False):
    table = []
    full = {b: finite(b, order, dy) for b in sorted(set(STEPS) | {b / 2 for b in STEPS})}
    for index, exact in enumerate(tangents()):
        for h in STEPS:
            delta = full[h][index]
            half = full[h / 2][index]
            # For F = P or phi and baseline X, delta = F(h)-X.
            single = predict(delta[:2] / (h * A[:2, None]))
            # Combining the two step sizes cancels the leading error in the slope estimate.
            two = predict((4 * half[:2] - delta[:2]) / (h * A[:2, None]))
            target = exact[2:]
            assert min(np.min(abs(y[2:])) for y in (exact, single, two, delta)) > 1.0e-11
            errors = [int(np.sum(target * y[2:] < 0)) for y in (single, two, delta)]
            label = ("reproduction", "fixation")[index]
            table.append([label, h, target.size, *errors, np.max(abs(two[2:] - target))])
            if save_details:
                for m in range(4, N + 1):
                    for i in I:
                        key = (m - 2, i - 1)
                        save_details.writerow(
                            [label, h, m, i, exact[key], single[key], two[key], delta[key]]
                        )
    return table, full


if __name__ == "__main__":
    coarse, c = evaluate(18, 0.22)
    with open("slope_grid.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "quantity",
                "h",
                "m",
                "count",
                "normalized_slope",
                "one_step_estimate",
                "two_step_estimate",
                "finite_probability_minus_neutral",
            ]
        )
        fine, d = evaluate(28, 0.18, out)
    assert [r[:6] for r in fine] == [r[:6] for r in coarse]
    assert [r[3:6] for r in fine] == [
        [0, 0, 0],
        [1, 0, 0],
        [8, 0, 0],
        [53, 1, 3],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [3, 0, 1],
    ]
    with open("slope_inputs.csv", "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["quantity", "beta", "m", "count", "F_minus_neutral"])
        for beta in sorted(d):
            for name, values in zip(("reproduction", "fixation"), d[beta]):
                w.writerows([name, beta, m, i, values[m - 2, i - 1]] for m in (2, 3) for i in I)
    diff = max(np.max(np.abs(np.array(c[b]) - np.array(d[b]))) for b in c)
    assert diff < 1.0e-11
    print("Maximum absolute difference between quadratures for full biases:", diff)
    with open("slopes.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "quantity",
                "h",
                "held_out",
                "one_step_vs_derivative",
                "two_step_vs_derivative",
                "finite_direction_vs_derivative",
                "max_abs_two_step_slope_error",
            ]
        )
        for row in fine:
            print(*row)
            out.writerow(row)
