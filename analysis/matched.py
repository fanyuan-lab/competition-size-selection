"""Matched finite-population kernels and partial-sharing reversal control."""

from pathlib import Path
import json
import numpy as np
from scipy.special import log_expit, logsumexp
from pool import check_covariance, normal

HERE = Path(__file__).resolve().parent / "results" / "matched"


def conditional(x, beta, sigma, cc, dd, cd, order=41):
    """Integrate the C share in CDD and CCD pools, in that order."""
    x, cc, dd, cd = np.broadcast_arrays(np.atleast_1d(x), cc, dd, cd)
    check_covariance(cc, dd, cd)
    t, w = np.polynomial.hermite.hermgauss(order)
    u = np.sqrt(2) * t[:, None]
    v = np.sqrt(2) * t[None, :]
    quadrature = w[:, None] * w[None, :] / np.pi
    out = np.empty((2, len(x)))
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        for row, within in enumerate([dd, cc]):
            aa = sigma * np.sqrt(np.maximum(0, (3 + within[sl] - 4 * cd[sl]) / 2))[:, None, None]
            bb = sigma * np.sqrt(np.maximum(0, (1 - within[sl]) / 2))[:, None, None]
            loggroup = np.logaddexp(bb * v, -bb * v)
            score = -beta * 0.04 + aa * u + ((-1 if row == 0 else 1) * loggroup)
            share = np.exp(-np.logaddexp(0, -score))
            out[row, sl] = np.sum(quadrature * share, axis=(1, 2))
    return out


def log_parent_shares(N, k, m, beta, sigma, cc, dd, cd, order):
    """Compute both tails directly when recovery from the centred drift loses digits."""
    check_covariance(cc, dd, cd)
    z, weights = normal(order)
    keep = weights > 0
    z, lw = z[keep], np.log(weights[keep])
    result = np.empty((2, len(k)))
    from math import comb
    for idx, j in enumerate(k.astype(int)):
        terms = [[], []]
        for count in range(max(0, m-N+j), min(m, j)+1):
            mass = np.log(comb(j, count)*comb(N-j, m-count)/comb(N, m))
            if count in (0, m):
                terms[int(count == 0)].append(mass)
                continue
            if m == 2:
                logits = -beta*.04 + sigma*np.sqrt(2*(1-cd[idx]))*z
                logw = lw
            else:
                within = dd[idx] if count == 1 else cc[idx]
                a = sigma*np.sqrt(max(0., (3+within-4*cd[idx])/2))
                b = sigma*np.sqrt((1-within)/2)
                pair = np.logaddexp(b*z, -b*z)
                logits = -beta*.04 + a*z[:, None] + (2*count-3)*pair
                logw = lw[:, None]+lw
            for side, sign in enumerate((1, -1)):
                terms[side].append(mass + logsumexp(logw + log_expit(sign*logits)))
        result[:, idx] = [logsumexp(t) for t in terms]
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite log share. Check intensity and quadrature.")
    return result


def transition_rates(N, m, beta, sigma, drift, cc, dd, cd, order):
    """Centre near neutrality and integrate in log space near either probability boundary."""
    k = np.arange(1, N, dtype=float)
    x = k/N
    c, d = x + drift, 1 - x - drift
    safe = (c > 1e-5*x) & (d > 1e-5*(1-x))
    ratio = np.empty_like(x)
    ratio[safe] = (np.log1p(-drift[safe]/(1-x[safe]))
                   - np.log1p(drift[safe]/x[safe]))
    if not safe.all():
        tail = ~safe
        lc, ld = log_parent_shares(N, k[tail], m, beta, sigma,
                                   cc[tail], dd[tail], cd[tail], order)
        ratio[tail] = np.log(k[tail]/(N-k[tail])) + ld - lc
        c[tail], d[tail] = np.exp(lc), np.exp(ld)
    return ratio, (1-x)*c, x*d


def fixation(N, m, beta, sigma, environment, order=41):
    """Solve the finite chain with cost 0.04 and C loading 0.3."""
    if environment not in ("mixed", "shared"):
        raise ValueError("Expected mixed or shared.")
    if (not isinstance(N, (int, np.integer)) or m not in (2, 3) or m > N
            or not np.all(np.isfinite([beta, sigma])) or min(beta, sigma) < 0):
        raise ValueError("Require N >= m, m in {2, 3} and nonnegative intensities.")
    k = np.arange(1, N, dtype=float)
    x = k / N
    cd = 0.3 * x
    cc = dd = np.ones_like(x)
    if m == 2:
        nodes, w = np.polynomial.hermite.hermgauss(order)
        score = -beta * 0.04 + sigma * np.sqrt(2 * (1 - cd))[:, None] * np.sqrt(2) * nodes
        mixed = np.sum(np.exp(-np.logaddexp(0, -score)) * w / np.sqrt(np.pi), axis=1)
        drift = 2 * k * (N - k) / (N * (N - 1)) * (mixed - 0.5)
    elif m == 3:
        cc, dd = (0.3**2 * x, x) if environment == "mixed" else (np.ones_like(x), np.ones_like(x))
        q1, q2 = conditional(x, beta, sigma, cc, dd, cd, order)
        den = N * (N - 1) * (N - 2)
        p1 = 3 * k * (N - k) * (N - k - 1) / den
        p2 = 3 * k * (k - 1) * (N - k) / den
        drift = p1 * (q1 - 1 / 3) + p2 * (q2 - 2 / 3)
    else:
        raise ValueError("m must be 2 or 3")
    # Accumulate ratios in log space before normalizing fixation increments.
    logratio, up, down = transition_rates(N, m, beta, sigma, drift, cc, dd, cd, order)
    logs = np.r_[np.longdouble(0), np.cumsum(logratio, dtype=np.longdouble)]
    weights = np.exp(logs - logs.max())
    phi = np.asarray(np.r_[0, np.cumsum(weights, dtype=np.longdouble) / weights.sum()], float)
    if not np.isfinite(phi).all() or np.any(np.diff(phi) < 0) or abs(phi[-1]-1) > 1e-12:
        raise ArithmeticError("Invalid cumulative fixation probabilities.")
    phi[-1] = 1.
    residual = up * (phi[2:] - phi[1:-1]) + down * (phi[:-2] - phi[1:-1])
    return phi, float(np.max(abs(residual)))


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    N = 10000
    beta = 0.01
    sigma = 0.1
    x = np.arange(N + 1) / N
    checks = {
        "parameters": {
            "N": N,
            "beta": beta,
            "sigma": sigma,
            "c": 0.04,
            "kappa": 0.3,
            "omega": 1.0,
            "v": 1.0,
            "eta": 1.0,
            "q": "x",
        },
        "curves": {},
    }
    curves = {}
    for m in [2, 3]:
        for env in ["mixed", "shared"]:
            phi, res = fixation(N, m, beta, sigma, env, 41)
            refined, _ = fixation(N, m, beta, sigma, env, 61)
            np.testing.assert_allclose(phi, refined, atol=1e-9, rtol=0)
            np.testing.assert_allclose(res, 0., atol=1e-12)
            curves[(m, env)] = phi
            checks["curves"][f"m{m}_{env}"] = {
                "backward_residual": res,
                "quadrature_41_61_max": float(np.max(abs(phi - refined))),
                "rho_C": float(phi[1]),
                "rho_D": float(1 - phi[-2]),
                "phi_015": float(phi[1500]),
                "phi_060": float(phi[6000]),
            }
    checks["m2_invariance_max"] = float(np.max(abs(curves[2, "mixed"] - curves[2, "shared"])))
    np.savetxt(
        HERE / "matched_fixation.csv",
        np.column_stack(
            [x, curves[2, "mixed"], curves[2, "shared"], curves[3, "mixed"], curves[3, "shared"]]
        ),
        delimiter=",",
        header="x,m2_mixed,m2_shared,m3_mixed,m3_shared",
        comments="",
        fmt="%.17g",
    )
    partial = []
    for order in [101, 141]:
        q1, q2 = conditional(np.array([0.6]), 1.0, 1.0, 0.4, 0.4, 0.12, order)
        p = 0.6**3 + 3 * 0.6 * 0.4**2 * q1[0] + 3 * 0.6**2 * 0.4 * q2[0]
        partial.append(float(p - 0.6))
    checks["partial_control"] = {
        "individual_variance": 1.0,
        "cc": 0.4,
        "dd": 0.4,
        "cd": 0.12,
        "common_eigenvalues": [0.52, 0.28],
        "private_variance": 0.6,
        "drift_orders_101_141": partial,
    }
    (HERE / "checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
