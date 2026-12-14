"""Recompute finite-N fixation with Gaussian weights and sampling without replacement.

This script uses deterministic quadrature, not Monte Carlo. Empirical quadrature
refinement is a convergence check, not a certified error enclosure.
"""

from pathlib import Path
import json, hashlib, time
import numpy as np
from matched import transition_rates

HERE = Path(__file__).resolve().parent / "results" / "fixation"
HERE.mkdir(parents=True, exist_ok=True)
PARAM = dict(m=3, c=0.04, kappa=0.3, v=1.0, chi=1.0, eta=1.0, q0=0.0)


def conditional(x, beta, omega, order=17):
    """CDD/CCD shares, using two independent Gaussian contrast coordinates."""
    x = np.asarray(x, dtype=float)
    if not (np.isfinite(beta) and beta >= 0 and -1 <= omega <= 1
            and np.all((0 <= x) & (x <= 1))):
        raise ValueError("Invalid intensity, correlation or frequency.")
    t, w = np.polynomial.hermite.hermgauss(order)
    u = np.sqrt(2) * t[:, None]
    vv = np.sqrt(2) * t[None, :]
    weights = w[:, None] * w[None, :] / np.pi
    out = np.empty((2, len(x)))
    for start in range(0, len(x), 384):
        xx = x[start : start + 384, None, None]
        cd = omega * PARAM["kappa"] * xx
        for row, within in enumerate([xx, PARAM["kappa"] ** 2 * xx]):
            aa = np.sqrt(beta * (3 + within - 4 * cd) / 2)
            bb = np.sqrt(beta * (1 - within) / 2)
            if beta > 100:
                pair = np.logaddexp(bb * vv, -bb * vv)
                score = -beta * PARAM["c"] + aa * u + (2*row - 1) * pair
                share = np.exp(-np.logaddexp(0., -score))
            elif row == 0:
                share = 1 / (1 + 2 * np.exp(beta * PARAM["c"] + aa * u) * np.cosh(bb * vv))
            else:
                weight = 2 * np.exp(-beta * PARAM["c"] + aa * u) * np.cosh(bb * vv)
                share = weight / (1 + weight)
            out[row, start : start + len(xx)] = np.sum(weights * share, axis=(1, 2))
    return out


def hn(N, omega):
    k = np.arange(1, N, dtype=float)
    x = k / N
    A = 1 - omega * PARAM["kappa"]
    C = 1 + PARAM["kappa"] ** 2 - 2 * omega * PARAM["kappa"]
    D = 1 - PARAM["kappa"] ** 2
    return -PARAM["c"] + (PARAM["m"] - 2) / PARAM["m"] * x * (N * A - D - C * k) / (N - 2)


def from_logratios(logratio):
    logs = np.r_[np.longdouble(0), np.cumsum(logratio, dtype=np.longdouble)]
    weights = np.exp(logs - logs.max())
    sums = np.cumsum(weights, dtype=np.longdouble)
    return np.asarray(np.r_[0, sums / sums[-1]], dtype=float)


def approximations(N, beta, omega):
    # log(T-/T+) = beta*l_k + O(beta^2) at fixed N.
    l = -(PARAM["m"] - 1) / PARAM["m"] * N / (N - 1) * hn(N, omega)
    local = from_logratios(beta * l)
    L = np.r_[np.longdouble(0), np.cumsum(l, dtype=np.longdouble)]
    prefix = np.r_[np.longdouble(0), np.cumsum(L, dtype=np.longdouble)]
    x = np.arange(N + 1, dtype=np.longdouble) / N
    coefficient = prefix / N - x * prefix[-1] / N
    linear = np.asarray(x + beta * coefficient, dtype=float)
    return local, linear


def chain(N, beta, omega, order=17, return_rates=False):
    k = np.arange(1, N, dtype=float)
    x = k / N
    q1, q2 = conditional(x, beta, omega, order)
    denom = N * (N - 1) * (N - 2)
    p1 = 3 * k * (N - k) * (N - k - 1) / denom
    p2 = 3 * k * (k - 1) * (N - k) / denom
    drift = p1 * (q1 - 1 / 3) + p2 * (q2 - 2 / 3)
    # Subtract neutral shares first to avoid catastrophic cancellation near x=1.
    kappa = PARAM["kappa"]
    lr, up, down = transition_rates(N, 3, beta, np.sqrt(beta), drift,
                                     kappa**2*x, x, omega*kappa*x, order)
    phi = from_logratios(lr)
    if return_rates:
        return phi, up, down, lr
    return phi


def thomas_fixation(up, down):
    """Independent tridiagonal Dirichlet solve of the backward equation."""
    a = np.asarray(down, np.longdouble).copy()
    b = -np.asarray(up + down, np.longdouble).copy()
    c = np.asarray(up, np.longdouble).copy()
    rhs = np.zeros(len(a), np.longdouble)
    rhs[-1] = -c[-1]
    for i in range(1, len(a)):
        factor = a[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        rhs[i] -= factor * rhs[i - 1]
    sol = np.empty_like(rhs)
    sol[-1] = rhs[-1] / b[-1]
    for i in range(len(a) - 2, -1, -1):
        sol[i] = (rhs[i] - c[i] * sol[i + 1]) / b[i]
    return np.asarray(np.r_[0, sol, 1], float)


def save_csv(name, header, data):
    np.savetxt(
        HERE / name,
        np.asarray(data),
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.16g",
    )


def main():
    start = time.perf_counter()
    HERE.mkdir(parents=True, exist_ok=True)
    archive = {}
    records = []
    # Compare two cross-strategy correlations at fixed population size.
    N = 10000
    beta = 0.01
    for omega in [0.0, 0.5, 1.0]:
        phi = chain(N, beta, omega, 25)
        archive[f"base_phi_{omega:g}"] = phi
        local, linear = approximations(N, beta, omega)
        archive[f"base_cumulative_{omega:g}"] = local
        archive[f"base_linear_{omega:g}"] = linear
    archive["base_x"] = np.arange(N + 1) / N
    print("base curves complete", flush=True)
    # Full-kernel intensity response at fixed N; retain original range and x0.
    betas = np.geomspace(1e-5, 0.01, 61)
    intensity = []
    for beta in betas:
        vals = []
        for omega in [0.0, 1.0]:
            full = chain(N, beta, omega)
            cum, linear = approximations(N, beta, omega)
            vals.append(
                np.array([[a[int(0.15 * N)], a[int(0.60 * N)]] for a in [full, cum, linear]])
            )
        delta = vals[1] - vals[0]
        intensity.append([beta, *delta.ravel()])
    save_csv(
        "intensity_response.csv",
        [
            "beta",
            "full_015",
            "full_060",
            "cumulative_015",
            "cumulative_060",
            "linear_015",
            "linear_060",
        ],
        intensity,
    )
    print("intensity curves complete", flush=True)
    # All N values are multiples of 20: x0=.15 and .60 correspond to integer counts.
    ns = np.unique(
        np.r_[np.arange(200, 2001, 200), np.arange(2500, 10001, 500), np.arange(11000, 20001, 1000)]
    ).astype(int)
    nrows = []
    for N in ns:
        env = []
        for omega in [0.0, 1.0]:
            full = chain(N, 0.01, omega)
            cum, linear = approximations(N, 0.01, omega)
            env.append(
                [
                    *[full[int(f * N)] for f in [0.15, 0.6]],
                    full[10],
                    full[100],
                    full[150],
                    full[1],
                    *[cum[int(f * N)] for f in [0.15, 0.6]],
                    *[linear[int(f * N)] for f in [0.15, 0.6]],
                ]
            )
        delta = np.array(env[1]) - np.array(env[0])
        nrows.append([N, *delta])
        if N in [1000, 3000, 10000]:
            for fraction in [0.15, 0.6]:
                j = round(fraction * N)
                row = [N, 0.01, j, fraction]
                for o in [0.0, 1.0]:
                    full = chain(N, 0.01, o, 41)
                    cum, lin = approximations(N, 0.01, o)
                    row += [full[j], cum[j], lin[j]]
                records.append(row)
    save_csv(
        "population_size_response.csv",
        [
            "N",
            "full_015",
            "full_060",
            "full_j10",
            "full_j100",
            "full_j150",
            "full_j1",
            "cumulative_015",
            "cumulative_060",
            "linear_015",
            "linear_060",
        ],
        nrows,
    )
    save_csv(
        "representative_points.csv",
        [
            "N",
            "beta",
            "j",
            "x0",
            "phi_w0",
            "cumulative_w0",
            "linear_w0",
            "phi_w1",
            "cumulative_w1",
            "linear_w1",
        ],
        records,
    )
    print("population-size curves complete", flush=True)
    # SI coverage: several N for a range of beta. No assumed N*beta collapse.
    grid_ns = np.array([200, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000])
    grid_betas = np.unique(np.r_[np.geomspace(0.0001, 0.02, 17), 0.001, 0.005, 0.01])
    grid = []
    for beta in grid_betas:
        for N in grid_ns:
            vals = []
            for omega in [0.0, 1.0]:
                full = chain(int(N), beta, omega)
                vals.append(
                    [
                        full[round(0.15 * N)],
                        full[round(0.6 * N)],
                        full[10],
                        full[100],
                        full[150],
                        full[1],
                    ]
                )
            grid.append([N, beta, *(np.array(vals[1]) - vals[0])])
    save_csv(
        "population_intensity_grid.csv",
        [
            "N",
            "beta",
            "delta_015",
            "delta_060",
            "delta_j10",
            "delta_j100",
            "delta_j150",
            "delta_j1",
        ],
        grid,
    )
    print("N-beta coverage complete", flush=True)
    # Convergence and independent backward-equation solve, not audit-value matching.
    refinement = []
    recursion = []
    local_errors = []
    for N, beta in [(1000, 0.01), (3000, 0.01), (10000, 0.01), (20000, 0.02), (10000, 1e-5)]:
        for omega in [0.0, 1.0]:
            f17 = chain(N, beta, omega, 17)
            f25 = chain(N, beta, omega, 25)
            f41, up, down, lr = chain(N, beta, omega, 41, True)
            refinement.append(
                dict(
                    N=N,
                    beta=beta,
                    omega=omega,
                    max_17_25=float(np.max(abs(f17 - f25))),
                    max_25_41=float(np.max(abs(f25 - f41))),
                )
            )
            rec = thomas_fixation(up, down)
            residual = up * (f41[2:] - f41[1:-1]) + down * (f41[:-2] - f41[1:-1])
            recursion.append(
                dict(
                    N=N,
                    beta=beta,
                    omega=omega,
                    max_product_vs_tridiagonal=float(np.max(abs(f41 - rec))),
                    max_backward_residual=float(np.max(abs(residual))),
                )
            )
    # The first omitted local log-rate contribution is O(beta^2) at fixed N.
    for beta in [0.004, 0.002, 0.001, 0.0005]:
        for omega in [0.0, 1.0]:
            _, _, _, lr = chain(1000, beta, omega, 25, True)
            weak = -beta * (2 / 3) * 1000 / 999 * hn(1000, omega)
            local_errors.append(
                dict(
                    N=1000,
                    beta=beta,
                    omega=omega,
                    max_abs_error=float(np.max(abs(lr - weak))),
                    max_error_over_beta_squared=float(np.max(abs(lr - weak)) / beta**2),
                )
            )
    archive["intensity"] = np.array(intensity)
    archive["population"] = np.array(nrows)
    np.savez_compressed(HERE / "fixation_results.npz", **archive)
    delta = archive["base_phi_1"] - archive["base_phi_0"]
    crossover = []
    ix = np.flatnonzero(delta[:-1] * delta[1:] < 0)
    for i in ix:
        crossover.append(float((i - delta[i] / (delta[i + 1] - delta[i])) / 10000))
    npop = np.array(nrows)
    idx = np.flatnonzero(npop[:-1, 1] * npop[1:, 1] < 0)
    n_brackets = [[int(npop[i, 0]), int(npop[i + 1, 0])] for i in idx]
    files = [
        "fixation_results.npz",
        "intensity_response.csv",
        "population_size_response.csv",
        "representative_points.csv",
        "population_intensity_grid.csv",
    ]
    metadata = dict(
        parameters=PARAM,
        method="Complete Gaussian 2D quadrature + exact hypergeometric m=3 sampling + birth-death log products",
        intensity_ray="sigma^2=chi*beta=beta",
        fixed_frequency="j=0.15N or 0.60N, all displayed N allow integer j",
        fixed_counts=[1, 10, 100, 150],
        N_range=[int(ns.min()), int(ns.max())],
        beta_SI_range=[float(grid_betas.min()), float(grid_betas.max())],
        grid_shape=[len(grid_betas), len(grid_ns)],
        quadrature_refinement=refinement,
        backward_equation_checks=recursion,
        local_log_error_scaling=local_errors,
        quadrature_caveat="Empirical convergence differences; not certified interval bounds.",
        independent_check_scope="The tridiagonal solve independently checks first-passage evaluation, not the Gaussian-kernel integrator.",
        founding_frequency_crossover_at_N10000=crossover,
        N_sign_change_brackets_at_beta001_x015=n_brackets,
        Nbeta_collapse_claimed=False,
        file_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
        elapsed_seconds=time.perf_counter() - start,
    )
    (HERE / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        json.dumps(
            dict(
                elapsed=metadata["elapsed_seconds"],
                max_quadrature_difference=max(r["max_25_41"] for r in refinement),
                max_independent_difference=max(r["max_product_vs_tridiagonal"] for r in recursion),
                population_sign_brackets=n_brackets,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
