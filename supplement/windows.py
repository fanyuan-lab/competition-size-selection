"""Exact finite lotteries and an independent check by sequential draws."""

import csv
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

# High-response probabilities in twentieths. Each state has probability 1/3.
STATES = [((2, 3), (12, 8), (16, 19)), ((18, 17), (8, 12), (4, 1)), ((0, 8), (16, 0), (12, 20))]
SPREAD = (20, 20, 10)


def mass(n, k, p):
    return comb(n, k) * p**k * (20 - p) ** (n - k)


@lru_cache(None)
def share(law, n, d, multiplier):
    """Mean C share at fixed counts, including homogeneous contests."""
    if not n or not d:
        return F(int(n > 0))
    t = SPREAD[law]
    total = F(0)
    for k in range(n + 1):
        for h in range(d + 1):
            count = sum(mass(n, k, p) * mass(d, h, q) for p, q in STATES[law])
            wc = multiplier * (n + t * k)
            total += count * wc / (wc + d + t * h)
    return total / (3 * 20 ** (n + d))


def chain(law, N, m, a):
    probs, scale = [], [F(1)]
    for j in range(1, N):
        p = sum(
            comb(j, n) * comb(N - j, m - n) * share(law, n, m - n, a)
            for n in range(max(0, m - N + j), min(m, j) + 1)
        ) / comb(N, m)
        assert 0 < p < 1
        probs.append(p)
        # The loss-to-gain ratio relates successive increments of the fixation probability.
        scale.append(scale[-1] * j * (1 - p) / ((N - j) * p))
    cumulative = [F(0)]
    for b in scale:
        cumulative.append(cumulative[-1] + b)
    phi = [s / cumulative[-1] for s in cumulative]
    for j, p in enumerate(probs, 1):
        assert p * (N - j) * (phi[j + 1] - phi[j]) == (1 - p) * j * (phi[j] - phi[j - 1])
    return probs, phi


def sequential(law, N, a):
    """Propagate (number of C, C highs, D highs) one draw at a time."""
    out = np.zeros((N + 1, N - 1))
    for j in range(1, N):
        for p, q in STATES[law]:
            dist = {(0, 0, 0): 1.0}
            for i in range(N):
                nxt = {}
                for (n, k, h), v in dist.items():
                    # After i draws, j-n of the N-i remaining individuals are cooperators.
                    r = (j - n) / (N - i)
                    for key, prob in [
                        ((n + 1, k + 1, h), r * p / 20),
                        ((n + 1, k, h), r * (20 - p) / 20),
                        ((n, k, h + 1), (1 - r) * q / 20),
                        ((n, k, h), (1 - r) * (20 - q) / 20),
                    ]:
                        if prob:
                            nxt[key] = nxt.get(key, 0.0) + v * prob
                dist = nxt
                for (n, k, h), v in dist.items():
                    w = a * (n + SPREAD[law] * k)
                    out[i + 1, j - 1] += v * w / (w + i + 1 - n + SPREAD[law] * h) / 3
    return out


def backward(p):
    x = np.arange(1, len(p) + 1) / (len(p) + 1)
    up, down = p * (1 - x), (1 - p) * x
    A = np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
    rhs = np.zeros_like(p)
    rhs[-1] = up[-1]
    return np.linalg.solve(A, rhs)


def verify_identities():
    """Check the binary kernel and the first-order restriction using exact sums."""
    for law in [0, 1]:
        states = [(F(p, 20), F(q, 20)) for p, q in STATES[law]]
        moment = sum((p - F(1, 2)) ** 2 * (q - F(1, 2)) for p, q in states) / 3
        assert moment == (2 * law - 1) * F(11, 2000)
        for x in [F(1, 4), F(1, 2), F(3, 4)]:
            for m in range(2, 13):
                direct = sum(
                    comb(m, n) * x**n * (1 - x) ** (m - n) * share(law, n, m - n, F(1))
                    for n in range(m + 1)
                )
                average = F(0)
                for p, q in states:
                    u = x * p + (1 - x) * q
                    average += (
                        (p - q)
                        * sum(
                            comb(m - 2, k) * u**k * (1 - u) ** (m - 2 - k) / (m + 20 * (1 + k))
                            for k in range(m - 1)
                        )
                        / 3
                    )
                assert direct - x == 20 * x * (1 - x) * (m - 1) * average
        large = sum((p - q) / (1 + 10 * (p + q)) for p, q in states) / 3
        assert large == F([-4, 26][law], 2849)
    # Expand individual group shares locally. Set the score cost to 1/100
    # and the high-minus-low environmental score to sqrt(beta).
    for N in range(3, 13):
        derivatives, fixation_slopes = [], []
        for m in range(2, N + 1):
            slopes = []
            for n in range(m + 1):
                d = m - n
                val = F(0)
                for k in range(n + 1):
                    for h in range(d + 1):
                        weight = sum(mass(n, k, p) * mass(d, h, q) for p, q in STATES[0])
                        # Ratio of n+k*s+(k/2-n/100)*s^2 to the analogous
                        # total weight through s^2, where s=sqrt(beta).
                        total = k + h
                        term = F(k, 2 * m) - F(n, 100 * m) - F(k * total, m * m)
                        term += F(n * total**2, m**3) - F(n * total, 2 * m * m) + F(n * n, 100 * m * m)
                        val += weight * term
                slopes.append(val / (3 * 20**m))
            local = [
                sum(comb(i, n) * comb(N - i, m - n) * slopes[n] for n in range(m + 1))
                * F(m, (m - 1) * comb(N, m))
                for i in range(1, N)
            ]
            # Differentiate the scale-product expression for each starting count.
            db = [F(0)]
            for i, y in enumerate(local, 1):
                db.append(db[-1] - y * F(N * N, i * (N - i)))
            fixation = [(N * sum(db[:j]) - j * sum(db)) / N**2 for j in range(1, N)]
            derivatives.append(local)
            fixation_slopes.append(fixation)
            for data in (derivatives, fixation_slopes):
                if m > 3:
                    assert all(
                        v == a + F(3 * (m - 2), m) * (b - a)
                        for a, b, v in zip(data[0], data[1], data[-1])
                    )
    print("Binary identity and two-size predictions verified with fractions.")


def main():
    verify_identities()
    folder = Path.cwd()
    rows, detail = [], []
    max_error = 0.0
    for law, sizes in enumerate([range(6, 26, 2), [12], [12]]):
        for N in sizes:
            for permille in [989, 990, 991] if N == 12 and law == 0 else [990]:
                a = F(permille, 1000)
                check = sequential(law, N, float(a))
                for m in range(2, N + 1):
                    P, phi = chain(law, N, m, a)
                    err = max(
                        np.max(abs(check[m] - np.array(P, float))),
                        np.max(abs(backward(check[m]) - np.array(phi[1:-1], float))),
                    )
                    max_error = max(max_error, err)
                    assert err < 1e-12
                    bias, fix = P[N // 2 - 1] - F(1, 2), N * phi[1] - 1
                    if N == 12:
                        upper = [(6, 9), (12, 12), (5, 12)][law]
                        assert bias and fix
                        assert (bias > 0) == (3 <= m <= upper[0])
                        assert (fix > 0) == (3 <= m <= upper[1])
                        for j, p in enumerate(P, 1):
                            detail.append([law, permille, m, j, str(p), str(phi[j])])
                    rows.append([law, N, permille, m, float(bias), float(fix)])
    for name, header, data in [
        ("windows_double", "law,N,multiplier_per_mille,m,P_half_minus_half,N_phi1_minus_1", rows),
        (
            "windows_exact",
            "law,multiplier_per_mille,m,j,P_fraction,phi_fraction",
            [r for r in detail if (r[0], r[1]) in {(0, 989), (0, 991), (1, 990)} and r[3] in (1, 6)],
        ),
    ]:
        with (folder / (name + ".csv")).open("w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(header.split(","))
            out.writerows(data)
    print(len(rows), "chains checked. Maximum absolute discrepancy:", max_error)


if __name__ == "__main__":
    main()
