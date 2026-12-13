"""Generate the conditional mean-weight samples plotted in Figure 3a."""

from pathlib import Path
import argparse
import csv

import numpy as np

SEED = 2026
POOLS_PER_SIZE = 120
FREQUENCY = 0.9
NOISE_AMPLITUDE = 1.6
PAYOFF_INTENSITY = 1.0
MARGINAL_VARIANCE = 1.0
EXPOSURE = 1.0
COOPERATOR_LOADING = 0.6
DONATION_COST = 0.04
DATA_FILE = "Figure_3a_Conditional_Simulation.csv"

SHARED_FRACTION = EXPOSURE * FREQUENCY
PRIVATE_C = MARGINAL_VARIANCE * (1 - COOPERATOR_LOADING**2 * SHARED_FRACTION)
PRIVATE_D = MARGINAL_VARIANCE * (1 - SHARED_FRACTION)
LOG_RATIO_LIMIT = -PAYOFF_INTENSITY * DONATION_COST + 0.5 * NOISE_AMPLITUDE**2 * (
    PRIVATE_C - PRIVATE_D
)


def draw_mixed_counts(rng, size):
    """Sample independent candidate labels conditional on both strategies being present."""
    cooperators = rng.binomial(size, FREQUENCY, size=POOLS_PER_SIZE)
    unmixed = (cooperators == 0) | (cooperators == size)
    while np.any(unmixed):
        cooperators[unmixed] = rng.binomial(size, FREQUENCY, size=np.count_nonzero(unmixed))
        unmixed = (cooperators == 0) | (cooperators == size)
    return cooperators


def draw_log_mean_weights(rng, counts, private_variance, payoff_term):
    """Draw each candidate weight conditional on the zero shared field."""
    starts = np.r_[0, np.cumsum(counts[:-1])]
    weights = rng.standard_normal(int(counts.sum()))
    weights *= NOISE_AMPLITUDE * np.sqrt(private_variance)
    np.exp(weights, out=weights)
    return payoff_term + np.log(np.add.reduceat(weights, starts) / counts)


def simulate(destination, seed=SEED):
    rng = np.random.default_rng(seed)
    display_rng = np.random.default_rng(seed + 1)
    pool_sizes = np.unique(np.rint(np.geomspace(2, 1_000_000, 53)).astype(int))
    batch_size = 15
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "candidate_count",
                "cooperator_count",
                "log_mean_weight_ratio",
                "display_candidate_count",
            ]
        )
        for m in pool_sizes:
            counts = draw_mixed_counts(rng, m)
            visual_x = m * np.exp(display_rng.uniform(-0.055, 0.055, size=POOLS_PER_SIZE))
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
                        visual_x[start:stop],
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path(DATA_FILE))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    simulate(args.output, args.seed)
