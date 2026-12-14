"""Independent candidate-composition and neutral-chain checks for three strategies."""

from pathlib import Path
from math import comb
import itertools, json
import numpy as np

PACKAGE = Path(__file__).resolve().parent
OUT = PACKAGE / "results" / "validation"
OUT.mkdir(parents=True, exist_ok=True)


def compositions(total):
    return [(i, j, total - i - j) for i in range(total + 1) for j in range(total - i + 1)]


def states_and_neutral(N):
    states = [n for n in compositions(N) if max(n) < N]
    lookup = {n: i for i, n in enumerate(states)}
    mat = np.eye(len(states))
    for s, n in enumerate(states):
        x = np.array(n, dtype=float) / N
        for i in range(3):
            for j in range(3):
                nn = list(n)
                nn[i] += 1
                nn[j] -= 1
                if min(nn) < 0:
                    continue
                dest = lookup.get(tuple(nn))
                if dest is not None:
                    mat[s, dest] -= x[i] * x[j]
    return states, lookup, mat


def candidate_rhs(N, m, states, A, chi, zeta, h=0.1):
    rhs = []
    for n in states:
        x = np.array(n, dtype=float) / N
        pay = A @ x
        parent_prime = np.zeros(3)
        for pool in compositions(m):
            if any(pool[i] > n[i] for i in range(3)):
                continue
            probability = np.prod([comb(n[i], pool[i]) for i in range(3)]) / comb(N, m)
            types = np.repeat(np.arange(3), pool)
            means = pay[types]
            Sigma = h + zeta * (types[:, None] == types[None, :])
            np.fill_diagonal(Sigma, 1.0)
            # Direct expansion of normalized weights, including all candidate entries.
            for i in range(3):
                mask = types == i
                ni = mask.sum()
                dp = np.sum(means[mask]) / m - ni * np.sum(means) / m**2
                dp += chi * (-np.sum(Sigma[mask, :]) / m**2 + ni * np.sum(Sigma) / m**3)
                parent_prime[i] += probability * dp
        analytic = (
            (m - 1)
            / m
            * N
            / (N - 1)
            * x
            * (pay - x @ pay + chi * zeta * (m - 2) / m * N / (N - 2) * (np.sum(x * x) - x))
        )
        rhs.append((parent_prime / N, analytic / N))
    return np.array(rhs)


def full_fixation(N, beta, A, zeta, h=0.1, chi=1.0, order=11):
    states, lookup, unused = states_and_neutral(N)
    M = np.eye(len(states))
    rhs = np.zeros(len(states))
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    grid = np.array(list(itertools.product(np.sqrt(2) * nodes, repeat=3)))
    gw = np.array(
        [
            weights[i] * weights[j] * weights[k] / np.pi**1.5
            for i, j, k in itertools.product(range(order), repeat=3)
        ]
    )
    pools = []
    for pool in compositions(3):
        types = np.repeat(np.arange(3), pool)
        Sigma = zeta * (types[:, None] == types[None, :]) + (1 - h - zeta) * np.eye(3)
        eig, vec = np.linalg.eigh(Sigma)
        noises = grid @ (vec * np.sqrt(np.maximum(eig, 0))).T
        pools.append((pool, types, noises))
    for s, n in enumerate(states):
        x = np.array(n) / N
        pay = A @ x
        parent = np.zeros(3)
        for pool, types, noises in pools:
            if any(pool[i] > n[i] for i in range(3)):
                continue
            probability = np.prod([comb(n[i], pool[i]) for i in range(3)]) / comb(N, 3)
            logw = beta * pay[types] + np.sqrt(chi * beta) * noises
            logw -= logw.max(axis=1, keepdims=True)
            w = np.exp(logw)
            w /= w.sum(axis=1, keepdims=True)
            shares = gw @ w
            for i in range(3):
                parent[i] += probability * shares[types == i].sum()
        for i in range(3):
            for j in range(3):
                p = parent[i] * x[j]
                if not p:
                    continue
                nn = list(n)
                nn[i] += 1
                nn[j] -= 1
                dest = lookup.get(tuple(nn))
                if dest is not None:
                    M[s, dest] -= p
                elif nn[0] == N:
                    rhs[s] += p
    return states, np.linalg.solve(M, rhs)


def main():
    results = {
        "method": "Direct multivariate-hypergeometric pool enumeration; neutral Poisson solve; full 3D Gaussian kernel at positive intensities.",
        "checks": [],
    }
    A = np.array([[0, -0.13, 0.10], [0.10, 0, -0.13], [-0.13, 0.10, 0]])
    for N in [5, 9, 15, 21]:
        states, lookup, M = states_and_neutral(N)
        x = np.array(states, dtype=float) / N
        initial = lookup[(1, (N - 1) // 2, (N - 1) // 2)]
        P = np.linalg.solve(M, x[:, 0] * x[:, 1] ** 2 - x[:, 0] ** 2 * x[:, 2])[initial]
        Q = np.linalg.solve(M, x[:, 0] * (np.sum(x * x, axis=1) - x[:, 0]))[initial]
        for m in [2, 3, 4]:
            pair = candidate_rhs(N, m, states, A, 1.0, 0.3)
            slopes = np.linalg.solve(M, pair[:, 0, 0])
            am = (m - 1) / m
            d = 0.3 * (m - 2) / m
            expected = am * (0.10 - 0.13) * (N - 3) / (24 * N) + am * d * (N - 3) / (12 * (N - 2))
            item = {
                "N": N,
                "m": m,
                "candidate_vs_formula_max": float(np.max(abs(pair[:, 0, :] - pair[:, 1, :]))),
                "neutral_cubic_sum": float(P),
                "neutral_cubic_formula": (N - 1) * (N - 3) / (24 * N),
                "neutral_noise_sum": float(Q),
                "neutral_noise_formula": (N - 1) * (N - 3) / (12 * N),
                "fixation_slope": float(slopes[initial]),
                "fixation_formula": expected,
                "poisson_residual": float(np.max(abs(M @ slopes - pair[:, 0, 0]))),
            }
            results["checks"].append(item)
    full = []
    for N in [9, 15]:
        vals = []
        for beta in [2e-4, 1e-4, 5e-5]:
            states, f = full_fixation(N, beta, A, 0.3, order=11)
            idx = states.index((1, (N - 1) // 2, (N - 1) // 2))
            vals.append((f[idx] - 1 / N) / beta)
        exact = (0.10 - 0.13) * (N - 3) / (36 * N) + 0.1 * (N - 3) / (18 * (N - 2))
        full.append(
            {
                "N": N,
                "positive_intensity_slopes": vals,
                "two_level_extrapolation": 2 * vals[-1] - vals[-2],
                "formula": exact,
            }
        )
    states, f11 = full_fixation(9, 2e-4, A, 0.3, order=11)
    _, f15 = full_fixation(9, 2e-4, A, 0.3, order=15)
    results["full_kernel"] = full
    results["full_gaussian_11_15_max"] = float(np.max(abs(f11 - f15)))
    results["max_candidate_error"] = max(c["candidate_vs_formula_max"] for c in results["checks"])
    results["max_slope_error"] = max(
        abs(c["fixation_slope"] - c["fixation_formula"]) for c in results["checks"]
    )
    for key in ("max_candidate_error", "max_slope_error", "full_gaussian_11_15_max"):
        np.testing.assert_allclose(results[key], 0., atol=1e-10)
    for item in results["checks"]:
        for name in ("neutral_cubic", "neutral_noise"):
            np.testing.assert_allclose(item[name+"_sum"], item[name+"_formula"], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(item["poisson_residual"], 0., atol=1e-10)
    for row in full:
        np.testing.assert_allclose(row["two_level_extrapolation"], row["formula"], atol=1e-8, rtol=0.)
    (OUT / "three_strategy_checks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "checks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
