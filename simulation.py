"""Auxiliary Monte Carlo weight samples and scrambled Sobol integrals for three competitors."""

import csv
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtri, softmax
from scipy.stats import chi2, qmc

SEED = 2026
POOLS_PER_SIZE = 120
FREQUENCY = 0.9
NOISE_AMPLITUDE = 1.6
PAYOFF_INTENSITY = 1.0
MARGINAL_VARIANCE = 1.0
EXPOSURE = 1.0
COOPERATOR_LOADING = 0.6
DONATION_COST = 0.04

SHARED_FRACTION = EXPOSURE * FREQUENCY
PRIVATE_C = MARGINAL_VARIANCE * (1 - COOPERATOR_LOADING**2 * SHARED_FRACTION)
PRIVATE_D = MARGINAL_VARIANCE * (1 - SHARED_FRACTION)


def draw_mixed_counts(rng, size):
    """Sample independent candidate labels conditional on both strategies being present."""
    cooperators = rng.binomial(size, FREQUENCY, size=POOLS_PER_SIZE)
    unmixed = (cooperators == 0) | (cooperators == size)
    # Only redraw pure contests. Both sample means require at least one competitor of each type.
    while np.any(unmixed):
        cooperators[unmixed] = rng.binomial(size, FREQUENCY, size=np.count_nonzero(unmixed))
        unmixed = (cooperators == 0) | (cooperators == size)
    return cooperators


def draw_log_mean_weights(rng, counts, private_variance, payoff_term):
    """Draw each candidate weight conditional on the zero shared field."""
    # Pack unequal pools into one vector. Each offset starts a separate sum in reduceat.
    starts = np.r_[0, np.cumsum(counts[:-1])]
    weights = rng.standard_normal(int(counts.sum()))
    weights *= NOISE_AMPLITUDE * np.sqrt(private_variance)
    np.exp(weights, out=weights)
    return payoff_term + np.log(np.add.reduceat(weights, starts) / counts)


def simulate(destination, seed=SEED):
    rng = np.random.default_rng(seed)
    pool_sizes = np.unique(np.rint(np.geomspace(2, 1_000_000, 53)).astype(int))
    batch_size = 15
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "candidate_count",
                "cooperator_count",
                "log_mean_weight_ratio",
            ]
        )
        for m in pool_sizes:
            counts = draw_mixed_counts(rng, m)
            for start in range(0, POOLS_PER_SIZE, batch_size):
                stop = start + batch_size
                c_counts = counts[start:stop]
                c_log_mean = draw_log_mean_weights(
                    rng, c_counts, PRIVATE_C, -PAYOFF_INTENSITY * DONATION_COST
                )
                d_log_mean = draw_log_mean_weights(rng, m - c_counts, PRIVATE_D, 0.0)
                writer.writerows(
                    zip(
                        np.full(len(c_counts), m),
                        c_counts,
                        c_log_mean - d_log_mean,
                    )
                )


def save(name, names, *columns):
    np.savetxt(
        Path.cwd() / f"{name}.csv",
        np.column_stack(columns),
        delimiter=",",
        header=names,
        comments="",
        fmt="%.13g",
    )


NAMES = ["exp", "softplus", "bounded", "student", "mixture"]
SEEDS = range(31001, 31009)


def replicate(seed, frequencies):
    """Reuse a scramble across x and maps. Replicates, not points, determine the SE."""
    u = qmc.Sobol(d=5, scramble=True, seed=seed).random_base2(14)
    if not np.all((u > 0) & (u < 1)):
        raise ArithmeticError("Sobol endpoint in inverse CDF")
    z = ndtri(u[:, :4])
    # Pair each Gaussian draw with its negative, keeping the same scale for both.
    z = np.vstack([z, -z])
    scales = [np.sqrt(5 / chi2.ppf(u[:, 4], 7)), np.where(u[:, 4] < 0.5, 0.5, np.sqrt(1.75))]
    result = []
    for x in frequencies:
        terms = []
        for count in (1, 2):
            c = np.arange(3) < count
            loading = np.where(c, 0.2, 1.0) * np.sqrt(x)
            noise = 0.1 * (z[:, :1] * loading + z[:, 1:] * np.sqrt(1 - loading**2))
            mean = 0.01 * (x - 0.04 * c)
            y = mean + noise
            shares = [softmax(y, axis=1)]
            for weights in (np.logaddexp(0, 2 * np.log(2) * y), expit(2 * y)):
                shares.append(weights / weights.sum(axis=1, keepdims=True))
            for scale in scales:
                shares.append(softmax(mean + noise * np.tile(scale, 2)[:, None], axis=1))
            terms.append(np.array([w[:, :count].sum(axis=1).mean() for w in shares]) - count / 3)
        # Divide the bias by beta * (2/3) * x * (1-x), with beta=0.01.
        result.append(450 * ((1 - x) * terms[0] + x * terms[1]))
    return np.array(result)


def noise_check():
    x = np.linspace(0.02, 0.98, 49)
    draws = np.array([replicate(seed, x) for seed in SEEDS])
    save(
        "sobol_replicates",
        "seed,x," + ",".join(NAMES),
        np.repeat(list(SEEDS), len(x)),
        np.tile(x, len(SEEDS)),
        *draws.reshape(-1, 5).T,
    )
    means = draws.mean(axis=0)
    # Estimate uncertainty across independent scrambles. Points within a scramble are dependent.
    se = draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
    save("mapping_noise", ",".join(["x"] + NAMES + [n + "_se" for n in NAMES]), x, *means.T, *se.T)


if __name__ == "__main__":
    simulate(Path("conditional_weights.csv"))
    noise_check()
