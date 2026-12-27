"""Reproduce the conditional biases reported for Fig. 3b,c.

All sums use fractions. Only percentage-point columns are rounded.
"""

import csv
from fractions import Fraction as F
from math import comb
from pathlib import Path

STATES = [(F(10, 100), F(15, 100)), (F(60, 100), F(40, 100)), (F(80, 100), F(95, 100))]


def draws(n, p):
    for a in range(n + 1):
        yield a, comb(n, a) * p**a * (1 - p) ** (n - a)


def birth(m, p, q):
    """Cooperator birth given a state, beta = sigma = 1, six of each type."""
    total = F(0)
    for n in range(max(0, m - 6), min(6, m) + 1):
        k = m - n
        # Choose the m competitors without replacement before drawing high weights.
        composition = F(comb(6, n) * comb(6, k), comb(12, m))
        for a, pa in draws(n, p):
            for b, pb in draws(k, q):
                # One unit per draw plus 20 for a high draw. Multiply both totals by 100.
                wc = 99 * (n + 20 * a)
                wd = 100 * (k + 20 * b)
                total += composition * pa * pb * F(wc, wc + wd)
    return total


def points(probability):
    return f"{float(100 * probability):.12f}"


def main():
    rows = []
    for env in ("A", "B"):
        previous = None
        for m in range(2, 13):
            # B complements both high probabilities within each of the three states.
            probs = [birth(m, p, q) if env == "A" else birth(m, 1 - p, 1 - q) for p, q in STATES]
            mean = sum(probs) / 3
            bias = [points(v - F(1, 2)) for v in probs + [mean]]
            increment = "" if previous is None else points(mean - previous)
            rows.append([env, m, *bias, increment, *map(str, probs), str(mean)])
            previous = mean
    with Path("by_state.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "environment",
                "m",
                "bias_state_1_pp",
                "bias_state_2_pp",
                "bias_state_3_pp",
                "mean_bias_pp",
                "change_from_m_minus_1_pp",
                "P_state_1_fraction",
                "P_state_2_fraction",
                "P_state_3_fraction",
                "P_fraction",
            ]
        )
        writer.writerows(rows)
    assert len(rows) == 22


if __name__ == "__main__":
    main()
