"""Exact comparisons in Supplementary Note 7 and checks on finite-population thresholds."""

import csv
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb


def read(name):
    with open(name + ".csv", newline="") as stream:
        return list(csv.DictReader(stream))


# Taylor coefficient by division of the two realized sums with independent binary factors
M = 0
for curvature in (0, 1, 2):
    for m in range(2, 8):
        rates = []
        for n in range(m + 1):
            # cooperator response 2U + e_a, defector response -U + e_a
            values = 0
            for u in (-1, 1):
                for r in range(n + 1):
                    for j in range(m - n + 1):
                        a = 2 * u * n + 2 * r - n
                        b = -u * (m - n) + 2 * j - (m - n)
                        c = -F(n, 10) + F(curvature, 2) * (5 * n + 4 * u * (2 * r - n))
                        d = F(curvature, 2) * (2 * (m - n) - 2 * u * (2 * j - m + n))
                        # solve (m + t(a+b) + t^2(c+d)) Q = n + ta + t^2c
                        q0 = F(n, m)
                        q1 = (a - (a + b) * q0) / m
                        values += comb(n, r) * comb(m - n, j) * (c - q0 * (c + d) - q1 * (a + b)) / m
            # The m private signs and one shared sign give 2**(m+1) equally likely outcomes.
            rates.append(values / 2 ** (m + 1))
        for N in range(max(m, 3), 8):
            for i in range(1, N):
                actual = sum(comb(i, n) * comb(N - i, m - n) * rates[n] for n in range(m + 1)) / comb(
                    N, m
                )
                env = F((N - i - 1) * 3 - (i - 1) * 6, N - 2)
                theory = (
                    F(m - 1, m)
                    * F(i * (N - i), N * (N - 1))
                    * (-F(1, 10) + 3 * (F(curvature, 2) - F(1, m)) + F(m - 2, m) * env)
                )
                assert actual == theory
                M += 1
assert M == 270
L = 0
for N in range(3, 35):
    for q0, eta in [(0, 1), (F(1, 2), F(1, 2)), (F(1, 5), F(4, 5)), (F(7, 10), F(3, 10))]:
        for k, w in product([F(3, 10), 0, 1], [1, F(-1, 2), 0]):
            u = 1 - k * w
            s = 1 + k * k - 2 * k * w
            # Exposure changes linearly from q0 at zero frequency to eta at fixation.
            r = eta - q0
            z = sum(
                F(2 * (N - i), N * (N - 1)) * (q0 + F(r * i, N)) * (u - F((i - 1) * s, N - 2))
                for i in range(1, N)
            )
            assert z == q0 * (u - F(s, 3)) + F(r * (1 - k * k) * (N + 1), 6 * N)
            L += 1
assert L == 1152
# Compare all founder scans with their refined estimates and the cost cutoffs.
scan = defaultdict(dict)
for row in read("population"):
    count, size, raw, refined = map(float, row.values())
    assert (raw - 1) * (refined - 1) > 0
    scan[int(count)][int(size)] = refined
assert sorted(scan) == list(range(72, 121))
three = []
for count, curve in sorted(scan.items()):
    assert sorted(curve) == list(range(2, count + 1))
    if sum((curve[m] - 1) * (curve[m + 1] - 1) < 0 for m in range(2, count)) == 3:
        three.append(count)
assert three == list(range(92, 100))
print("Population scan", sum(map(len, scan.values())), three)
cost = read("cost96")
chosen = set(range(4, 9)) | set(range(49, 97))
fix = {int(x["m"]): float(x["L_fix"]) / float(x["R"]) for x in cost}
assert len(cost) == len(fix) == 95
rep = max(float(x["L_rep"]) / float(x["R"]) for x in cost)
lo = max(rep, max(fix[m] for m in fix if m not in chosen))
hi = min(fix[m] for m in chosen)
assert lo < 0.0115 < hi
assert rep < 0.01054 and max(fix[2], fix[18]) < 0.01054 < 0.01235 < min(fix[5], fix[96])
print("Cost thresholds", len(cost), rep, lo, hi)
