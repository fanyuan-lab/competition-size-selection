"""Check the occupation identity and the founder example in Supplementary Note 7."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from math import comb, factorial
from pathlib import Path

import numpy as np
from contests import check_covariance, normal
from scipy.special import log_expit, logsumexp, roots_hermitenorm, softmax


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

    for idx, j in enumerate(k.astype(int)):
        terms = [[], []]
        for count in range(max(0, m - N + j), min(m, j) + 1):
            mass = np.log(comb(j, count) * comb(N - j, m - count) / comb(N, m))
            if count in (0, m):
                terms[int(count == 0)].append(mass)
                continue
            if m == 2:
                logits = -beta * 0.04 + sigma * np.sqrt(2 * (1 - cd[idx])) * z
                logw = lw
            else:
                within = dd[idx] if count == 1 else cc[idx]
                a = sigma * np.sqrt(max(0.0, (3 + within - 4 * cd[idx]) / 2))
                b = sigma * np.sqrt((1 - within) / 2)
                pair = np.logaddexp(b * z, -b * z)
                # The pair enters the numerator of the C odds for CCD and denominator for CDD.
                logits = -beta * 0.04 + a * z[:, None] + (2 * count - 3) * pair
                logw = lw[:, None] + lw
            for side, sign in enumerate((1, -1)):
                terms[side].append(mass + logsumexp(logw + log_expit(sign * logits)))
        result[:, idx] = [logsumexp(t) for t in terms]
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite log share. Check intensity and quadrature.")
    return result


def transition_rates(N, m, beta, sigma, drift, cc, dd, cd, order):
    """Centre near neutrality and integrate in log space near either probability boundary."""
    k = np.arange(1, N, dtype=float)
    x = k / N
    c, d = x + drift, 1 - x - drift
    # Recompute small tail probabilities directly when subtraction could lose precision.
    safe = (c > 1e-5 * x) & (d > 1e-5 * (1 - x))
    ratio = np.empty_like(x)
    ratio[safe] = np.log1p(-drift[safe] / (1 - x[safe])) - np.log1p(drift[safe] / x[safe])
    if not safe.all():
        tail = ~safe
        lc, ld = log_parent_shares(N, k[tail], m, beta, sigma, cc[tail], dd[tail], cd[tail], order)
        ratio[tail] = np.log(k[tail] / (N - k[tail])) + ld - lc
        c[tail], d[tail] = np.exp(lc), np.exp(ld)
    return ratio, (1 - x) * c, x * d


def fixation(N, m, beta, sigma, environment, order=41):
    """Solve the finite chain with cost 0.04 and C loading 0.3."""
    if environment not in ("mixed", "shared"):
        raise ValueError("Expected mixed or shared.")
    if (
        not isinstance(N, (int, np.integer))
        or m not in (2, 3)
        or m > N
        or not np.all(np.isfinite([beta, sigma]))
        or min(beta, sigma) < 0
    ):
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
    if not np.isfinite(phi).all() or np.any(np.diff(phi) < 0) or abs(phi[-1] - 1) > 1e-12:
        raise ArithmeticError("Invalid cumulative fixation probabilities.")
    phi[-1] = 1.0
    residual = up * (phi[2:] - phi[1:-1]) + down * (phi[:-2] - phi[1:-1])
    return phi, float(np.max(abs(residual)))


def integrate(n, m, beta, order):
    """Full m-dimensional Gaussian expectation, grouped by candidate composition."""
    z, w = roots_hermitenorm(order)
    grid = np.array(list(product(z, repeat=m)))
    mass = np.prod(list(product(w / w.sum(), repeat=m)), axis=1)
    p = np.zeros(n - 1)
    for i in range(1, n):
        x = i / n
        for k in range(max(0, i + m - n), min(m, i) + 1):
            c = np.arange(m) < k
            # One shared factor with relative loadings 0.3 and 1.
            loading = np.where(c, 0.3, 1.0)
            cov = x * np.outer(loading, loading)
            np.fill_diagonal(cov, 1.0)
            noise = grid @ np.linalg.cholesky(cov).T
            shares = softmax(np.sqrt(beta) * noise - 0.04 * beta * c, axis=1)
            prob = comb(i, k) * comb(n - i, m - k) / comb(n, m)
            p[i - 1] += prob * (mass @ shares[:, c].sum(axis=1))
    return p


def chain(p):
    n = len(p) + 1
    x = np.arange(1, n) / n
    up, down = p * (1 - x), (1 - p) * x
    matrix = np.diag(up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
    rhs = np.zeros(n - 1)
    rhs[-1] = up[-1]
    return matrix, np.r_[0.0, np.linalg.solve(matrix, rhs), 1.0]


def occupation(a, b):
    """Use scale products for fixation and a separate Poisson solve for its change."""
    with localcontext() as ctx:
        ctx.prec = 60
        n = len(a) + 1
        x = [Decimal(i) / n for i in range(1, n)]
        a, b = [[Decimal(float(p)) for p in arr] for arr in (a, b)]

        def scale(p):
            weights = [Decimal(1)]
            for y, q in zip(x, p):
                weights.append(weights[-1] * y * (1 - q) / ((1 - y) * q))
            return [sum(weights[:j]) / sum(weights) for j in range(n + 1)]

        fa, fb = scale(a), scale(b)
        # Thomas elimination with zero boundary values for the difference.
        upper, rhs = [Decimal(0)], [Decimal(0)]
        for i, (y, p, q) in enumerate(zip(x, a, b), 1):
            up, down = (1 - y) * p, y * (1 - p)
            weight = (1 - y) * (fb[i + 1] - fb[i]) + y * (fb[i] - fb[i - 1])
            pivot = up + down - down * upper[-1]
            upper.append(up / pivot)
            rhs.append(((p - q) * weight + down * rhs[-1]) / pivot)
        value = error = Decimal(0)
        for i in reversed(range(1, n)):
            value = rhs[i] + upper[i] * value
            error = max(error, abs(value - (fa[i] - fb[i])))
        if error > Decimal("1e-40"):
            raise ArithmeticError(error)
        return float(error)


def weak(n, m):
    return (m - 1) / m * (-0.04 / 2 + (m - 2) / m * 0.91 * (n + 1) / (12 * n))


def visit_contributions(p):
    """Attribute fixation relative to neutrality to each transient count."""
    matrix, phi = chain(p)
    n = len(p) + 1
    i = np.arange(1, n)
    up, down = (1 - i / n) * p, (i / n) * (1 - p)
    # Column k of the inverse counts visits to k, including self-loops.
    visits = np.linalg.solve(matrix, np.eye(n - 1))
    weights = np.r_[1.0, np.cumprod(down / up)]
    cumulative = np.r_[0.0, np.cumsum(weights)]
    left, right = cumulative[i], weights.sum() - cumulative[i]
    closed = np.minimum.outer(left, left) * np.minimum.outer(right, right)
    closed /= weights.sum() * up * weights[1:]
    np.testing.assert_allclose(visits, closed, rtol=1e-12, atol=1e-12)
    contributions = visits * ((p - i / n) / n)
    np.testing.assert_allclose(contributions.sum(axis=1), phi[1:-1] - i / n, rtol=0, atol=1e-13)
    return np.column_stack((i, p, p - i / n, visits[0], contributions[0]))


def main():
    rng = np.random.default_rng(1712)
    errors = [
        occupation(*rng.uniform(0.1, 0.9, size=(2, n - 1))) for n in (2, 3, 6, 12, 20) for _ in range(20)
    ]
    n, beta = 12, 0.1
    rows = []
    probs = []
    attribution = []
    for m in (2, 3):
        p = integrate(n, m, beta, 24)
        coarse = integrate(n, m, beta, 16)
        _, phi = chain(p)
        np.testing.assert_allclose(p, coarse, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            phi, fixation(n, m, beta, np.sqrt(beta), "mixed", 41)[0], atol=1e-12, rtol=0
        )
        slopes = []
        for h in (2e-5, 1e-5):
            q = fixation(n, m, h, np.sqrt(h), "mixed", 41)[0]
            slopes.append((q[1] - 1 / n) / h)
        slope = 2 * slopes[1] - slopes[0]
        np.testing.assert_allclose(slope, weak(n, m), atol=1e-8, rtol=0)
        rows.append([n, m, beta, np.sqrt(beta), 1 / n, weak(n, m), p[0] - 1 / n, phi[1], phi[1] - 1 / n])
        probs.append(p)
        counts = visit_contributions(p)
        np.testing.assert_allclose(counts, visit_contributions(coarse), rtol=0, atol=1e-11)
        expected_gain = (counts[:, 0] >= 3) & (m == 3)
        np.testing.assert_array_equal(np.sign(counts[:, -1]), np.where(expected_gain, 1, -1))
        attribution.append(np.c_[np.full(n - 1, n), np.full(n - 1, m), counts])
        print(
            "m, loss, gain, total",
            m,
            counts[~expected_gain, -1].sum(),
            counts[expected_gain, -1].sum(),
            counts[:, -1].sum(),
        )
        print("m, slope, initial bias, fixation, excess", m, *rows[-1][5:])
    errors.append(occupation(*probs))
    if not rows[0][-1] < 0 < rows[1][-1] or max(row[-3] for row in rows) >= 0:
        raise ArithmeticError("Unexpected founder comparison")
    print("Largest occupation error", max(errors))
    out = Path("founder.csv")

    np.savetxt(
        out.with_name("founder_visits.csv"),
        np.vstack(attribution),
        delimiter=",",
        fmt=["%d"] * 3 + ["%.16g"] * 4,
        comments="",
        header="N,m,count,recruitment,initial_bias_at_count,expected_visits,fixation_contribution",
    )
    np.savetxt(
        out,
        rows,
        delimiter=",",
        fmt="%.16g",
        comments="",
        header="N,m,beta,sigma,neutral,weak_slope,initial_bias,fixation,excess",
    )


# 1350 times the integrated weak gradient including a_m, ascending powers 1..3.
MIXED = (-36, 105, -49)
SHARED = (264, -345, 60)
DEGREE = 84
ERROR = F(3**15 * 15 ** (DEGREE + 1), factorial(DEGREE + 1))


def integral(coefficients, strength):
    """Integrate the Taylor polynomial exactly and bound the omitted integral."""
    a, b, c = coefficients
    bernstein = (0, F(a, 3), F(2 * a + b, 3), a + b + c)
    assert 0 < strength <= 218
    assert strength * max(map(abs, bernstein)) / 1350 < 15
    power = [1]
    total = F(1)
    factor = F(1)
    for k in range(1, DEGREE + 1):
        updated = [0] * (len(power) + 3)
        for j, value in enumerate(power):
            for index, coefficient in enumerate(coefficients, 1):
                updated[j + index] += coefficient * value
        power = updated
        factor *= -strength / (1350 * k)
        total += factor * sum(F(value, j + 1) for j, value in enumerate(power))
    assert total > ERROR
    return total


def check_boundary():
    assert ERROR < F(1, 10**21)
    print("Absolute integral error below 1e-21")
    for value, sign in [("217.68", -1), ("217.683037", -1), ("217.683038", 1), ("217.69", 1)]:
        strength = F(value)
        # M minus SS in founder slopes has the sign of I_SS minus I_M.
        diff = integral(SHARED, strength) - integral(MIXED, strength)
        assert sign * diff > 2 * ERROR
        if value == "217.683037":
            assert -F(4, 10**9) < diff - 2 * ERROR < diff + 2 * ERROR < -F(3, 10**9)
        if value == "217.683038":
            assert F(4, 10**9) < diff - 2 * ERROR < diff + 2 * ERROR < F(5, 10**9)
        print(value, "sign", sign, "I_SS - I_M (rounded)", float(diff))


if __name__ == "__main__":
    main()
    check_boundary()
