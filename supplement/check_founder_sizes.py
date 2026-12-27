"""Recalculate selected sizes via transformed quadrature and a dense absorbing chain."""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import roots_legendre
from scipy.stats import hypergeom


def verify(m, k, L=1.38, N=96, R=120):
    # t = [p/(1-p)]^3 / m maps the Laplace integral to the unit interval.
    z, w = hermgauss(42)
    z *= np.sqrt(2)
    w /= np.sqrt(np.pi)
    p, g = roots_legendre(192)
    p = (1 + p) / 2
    t = (p / (1 - p)) ** 3 / m
    dt = 1.5 * g * t / (p * (1 - p))
    A = np.eye(N - 1)
    rhs = np.zeros(N - 1)
    out = []
    for j in range(1, N):
        x = j / N

        def moments(n, rho, shift):
            W = np.exp(shift + np.sqrt(R / N) * (np.sqrt(rho) * z[:, None] + np.sqrt(1 - rho) * z))
            E = np.exp(-t[:, None, None] * W)
            H = E @ w
            J = (W * E) @ w
            return np.array([(H**s) @ w for s in n]), np.array([s * (J * H ** (s - 1)) @ w for s in n])

        n = np.arange(max(1, m - N + j), min(j, m - 1) + 1)
        C, ci = moments(n, k * k * x, -L / N)
        D, di = moments(m - n, x, 0.0)
        prob = hypergeom.pmf(n, N, j, m)
        assert np.max(abs((ci * D + C * di) @ dt - 1)) < 2e-10
        # The integral covers mixed contests. Add the chance of drawing only cooperators.
        pc = prob @ ((ci * D) @ dt) + hypergeom.pmf(m, N, j, m)
        u, d = pc * (1 - x), (1 - pc) * x
        A[j - 1, j - 1] = u + d
        if j > 1:
            A[j - 1, j - 2] = -d
        if j < N - 1:
            A[j - 1, j] = -u
        else:
            rhs[j - 1] = u
        out.append([j, m, pc, pc - x, u, d])
    # Use the same transient matrix for fixation and mean time to absorption.
    h, times = np.linalg.solve(A, np.column_stack([rhs, np.ones(N - 1)])).T
    for r, val in zip(out, h):
        r.append(val)
    return np.array([N * out[0][2] - 1, N * h[0], times[0]]), out


if __name__ == "__main__":
    curves = np.loadtxt("curves.csv", delimiter=",", skiprows=1)
    states = np.loadtxt("parent_states.csv", delimiter=",", skiprows=1)
    errors = []
    cases = []
    for k, m, p, f, _, reach, finish in curves:
        if k != 0.8 and m not in (2, 3, 4, 5, 6, 7, 8, 9, 18, 48, 49, 96):
            continue
        v, rows = verify(int(m), k)
        if k == 0.8:
            np.testing.assert_allclose(
                np.array(rows)[:, 2], states[states[:, 1] == m, 2], rtol=0, atol=2e-10
            )
        cases.append([k, m])
        h = rows[47][-1]
        errors.append(np.abs([v[0] - p, v[1] - f, v[1] / (2 * h) - reach, 2 * h - finish]))
    print("Independent quadrature and linear solve:", len(errors), "comparisons")
    print(
        "Maximum errors for reproduction, fixation, reaching half, fixing from half",
        np.max(errors, axis=0),
    )
    assert len(cases) == 131 and np.max(errors) < 2e-8
    np.savetxt(
        "quadrature_check.csv",
        np.column_stack((cases, errors)),
        delimiter=",",
        comments="",
        header="kappa,m,abs_err_NP1,abs_err_Nphi1,abs_err_reach_ratio,abs_err_finish_ratio",
    )

    # Reconstruct visits and fixations at all counts from the released parent shares.
    x = np.arange(1, 96) / 96

    def chain(m):
        p = states[states[:, 1] == m, 2]
        u = (1 - x) * p
        increments = np.r_[1.0, np.cumprod(x * (1 - p) / u)]
        f = np.r_[0.0, np.cumsum(increments)] / sum(increments)
        # Starting from one, use the flux across each outgoing edge
        visits = f[1] * (1 - f[1:-1]) / (u * np.diff(f)[1:])
        return p, f, visits

    for a, b in ((2, 5), (5, 18), (18, 96)):
        p, f, _ = chain(a)
        q, g, visits = chain(b)
        steps = np.diff(f)
        terms = 96 * visits * (q - p) * ((1 - x) * steps[1:] + x * steps[:-1])
        np.testing.assert_allclose(terms.sum(), 96 * (g[1] - f[1]), atol=1e-10, rtol=0)
        print(
            "Size change",
            a,
            b,
            "positive, negative and net contributions",
            terms[terms > 0].sum(),
            terms[terms < 0].sum(),
            terms.sum(),
        )
