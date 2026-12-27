"""Fig. 3 environments, equal payoffs vs the original cost. All comparisons are exact."""

import csv
from fractions import Fraction as F
from itertools import product
from math import comb, prod

N = 12
STATES = [(2, 3), (12, 8), (16, 19)]  # High-draw probabilities in A, in twentieths.


def states(name):
    if name == "A":
        return STATES
    if name != "B":
        raise ValueError("Use environment A or B.")
    # Complement the two probabilities in the same state, preserving the C and D labels.
    return [(20 - c, 20 - d) for c, d in STATES]


def labelled(n, m, name, a, t):
    """Enumerate every labelled high/low vector, then average over states."""
    total = F()
    for bits in product((0, 1), repeat=m):
        weights = [(1 + t * z) * (a if k < n else 1) for k, z in enumerate(bits)]
        q = F(sum(weights[:n]), sum(weights))
        for c, d in states(name):
            probabilities = [c] * n + [d] * (m - n)
            total += q * prod(p if z else 20 - p for p, z in zip(probabilities, bits))
    return total / (3 * 20**m)


def counts(n, m, name, a, t):
    """Sum over the two high counts, as in S50."""

    def mass(pop, hits, p):
        return comb(pop, hits) * F(p, 20) ** hits * (1 - F(p, 20)) ** (pop - hits)

    result = F()
    for c, d in states(name):
        for r in range(n + 1):
            for s in range(m - n + 1):
                wc = a * (n + t * r)
                wd = m - n + t * s
                result += mass(n, r, c) * mass(m - n, s, d) * F(wc, wc + wd)
    return result / 3


def chain(m, name, a, t):
    q = [counts(n, m, name, a, t) for n in range(m + 1)]
    assert q[0] == 0 and q[-1] == 1
    # Check the count-based sum against every labelled outcome before averaging over groups.
    assert q == [labelled(n, m, name, a, t) for n in range(m + 1)]
    p = [
        sum(F(comb(i, n) * comb(N - i, m - n), comb(N, m)) * q[n] for n in range(m + 1))
        for i in range(N + 1)
    ]
    # Accumulate birth–death scale increments, then check all backward equations.
    b = F(1)
    sums = [F(), F(1)]
    for i in range(1, N):
        b *= i * (1 - p[i]) / ((N - i) * p[i])
        sums.append(sums[-1] + b)
    phi = [v / sums[-1] for v in sums]
    assert phi[0] == 0 and phi[-1] == 1
    for i in range(1, N):
        assert (N - i) * p[i] * (phi[i + 1] - phi[i]) == i * (1 - p[i]) * (phi[i] - phi[i - 1])
    return q, p, phi


def run():
    with open("compositions.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["C_multiplier", "high_low_ratio", "environment", "m", "C_count", "mean_share_exact"]
        )
        for a in (F(1), F(99, 100)):
            for m in (2, 3, 4, 12):
                for env in "AB":
                    for n in range(m + 1):
                        writer.writerow([a, 21, env, m, n, counts(n, m, env, a, 20)])
    with open("matched.csv", "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(
            [
                "C_multiplier",
                "high_low_ratio",
                "environment",
                "m",
                "i_or_j",
                "P_exact",
                "phi_exact",
                "P_minus_x_pp",
                "phi_minus_x_pp",
            ]
        )
        for a in (F(1), F(99, 100)):
            for m in (2, 3, 4, 12):
                results = [chain(m, name, a, 20) for name in "AB"]
                if a == 1 and m <= 3:
                    assert results[0] == results[1]  # All compositions, counts and founders.
                    print("m =", m, "equal-payoff Q by #C", [str(v) for v in results[0][0]])
                if a == 1 and m == 4:
                    assert results[0][0][3] == F(25327, 33792) < F(3, 4)
                    assert results[1][0][3] == F(25405, 33792) > F(3, 4)
                if a == F(99, 100) and m == 3:
                    assert results[0][1][6] != results[1][1][6]
                if a == 1 and m == 12:
                    for obs in (1, 2):
                        assert results[0][obs][6] < F(1, 2) < results[1][obs][6]
                    assert all(result[2][1] > F(1, N) for result in results)
                for name, (_, p, phi) in zip("AB", results):
                    for j in range(1, N):
                        bias = [float(100 * (y[j] - F(j, N))) for y in (p, phi)]
                        out.writerow([a, 21, name, m, j, p[j], phi[j], *bias])
                        if j == 6:
                            print(a, name, m, "P and fixation bias at six, in pp", *bias)


if __name__ == "__main__":
    run()
