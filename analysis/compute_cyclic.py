"""Reintegrate the matched-cross-strategy cyclic covariance intervention.

All trajectories are weak deterministic replicator dynamics. No finite-noise
kernel or stochastic simulation is substituted for these dynamics.
"""

from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent / "results" / "cyclic"
HERE.mkdir(parents=True, exist_ok=True)
A, B, CHI, H = 0.13, 0.10, 1.0, 0.10
M = 3
X0 = np.array([0.65, 0.22, 0.13])
TEND = 800.0
GAME = np.array([[0.0, -A, B], [B, 0.0, -A], [-A, B, 0.0]])


def matrix(zeta, m=M):
    covariance = H * np.ones((3, 3)) + zeta * np.eye(3)
    return GAME - CHI * (m - 2) / m * covariance


def field(x, mat):
    payoff = mat @ x
    return x * (payoff - x @ payoff)


def integrate(zeta, dt, log_coordinates=False):
    """Fixed-step RK4, independently coded in simplex or log-ratio coordinates."""
    mat = matrix(zeta)
    count = round(TEND / dt)
    times = np.linspace(0, TEND, count + 1)
    result = np.empty((count + 1, 3))
    result[0] = X0
    if log_coordinates:
        state = np.log(X0[:2] / X0[2])

        def decode(y):
            logits = np.r_[y, 0.0]
            e = np.exp(logits - logits.max())
            return e / e.sum()

        def rhs(y):
            p = mat @ decode(y)
            return p[:2] - p[2]
    else:
        # Eliminate the third coordinate rather than evolving an unconstrained
        # radial mode, which can exponentially amplify floating-point drift.
        state = X0[:2].copy()
        decode = lambda y: np.r_[y, 1 - y.sum()]
        rhs = lambda y: field(decode(y), mat)[:2]
    for i in range(count):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        result[i + 1] = decode(state)
    return times, result


def entropy(x):
    return -np.mean(np.log(3 * x), axis=-1)


def tangent_jacobian_fd(zeta, m):
    mat = matrix(zeta, m)
    u0 = np.array([1 / 3, 1 / 3])
    eps = 1e-6

    def reduced(u):
        return field(np.r_[u, 1 - u.sum()], mat)[:2]

    jac = np.column_stack(
        [
            (reduced(u0 + eps * np.eye(2)[k]) - reduced(u0 - eps * np.eye(2)[k])) / (2 * eps)
            for k in range(2)
        ]
    )
    return np.linalg.eigvals(jac)


def main():
    checks = {}
    for zeta, tag in [(0.09, "stable"), (0.0, "unstable"), (0.045, "neutral")]:
        t, x = integrate(zeta, 0.05)
        coarse_t, coarse = integrate(zeta, 0.1)
        log_t, log_x = integrate(zeta, 0.05, log_coordinates=True)
        dt_error = float(np.max(abs(x[::2] - coarse)))
        independent_coordinate_error = float(np.max(abs(x - log_x)))
        values = entropy(x)
        mat = matrix(zeta)
        actual_vdot = np.array([-np.sum(field(xx, mat) / xx) / 3 for xx in x[::20]])
        d = CHI * (M - 2) / M * zeta
        expected_vdot = (A - B - 2 * d) / 2 * (np.sum(x[::20] ** 2, axis=1) - 1 / 3)
        sign_tol = 1e-13
        if tag == "stable":
            assert np.max(np.diff(values)) < sign_tol
        elif tag == "unstable":
            assert np.min(np.diff(values)) > -sign_tol
        else:
            assert np.max(abs(values - values[0])) < 1e-9
        assert dt_error < 1e-8
        assert independent_coordinate_error < 1e-8
        assert x.min() > 0
        assert np.max(abs(x.sum(axis=1) - 1)) < 1e-11
        assert np.max(abs(actual_vdot - expected_vdot)) < 1e-12
        checks[tag] = {
            "zeta": zeta,
            "same_strategy_covariance": H + zeta,
            "cross_strategy_covariance": H,
            "private_variance": 1 - H - zeta,
            "rk4_dt_0_1_vs_0_05_max_difference": dt_error,
            "simplex_vs_logratio_max_difference": independent_coordinate_error,
            "maximum_simplex_sum_error": float(np.max(abs(x.sum(axis=1) - 1))),
            "minimum_frequency": float(x.min()),
            "entropy_initial": float(values[0]),
            "entropy_final": float(values[-1]),
            "entropy_total_variation": float(np.max(abs(values - values[0]))),
            "entropy_identity_max_residual": float(np.max(abs(actual_vdot - expected_vdot))),
            "endpoint": x[-1].tolist(),
            "numerical_re_eigenvalue": float(tangent_jacobian_fd(zeta, M)[0].real),
            "analytic_re_eigenvalue": (A - B - 2 * d) / 6,
        }
        # Use every fifth verified sample in the drawing; retain all samples as NPZ.
        np.savez_compressed(HERE / f"cyclic_{tag}.npz", tau=t, x=x, entropy=values)
        np.savetxt(
            HERE / f"cyclic_{tag}.csv",
            np.column_stack([t[::5], x[::5], values[::5]]),
            delimiter=",",
            header="tau,x_R,x_P,x_S,relative_entropy",
            comments="",
            fmt="%.16g",
        )

    zeta = np.linspace(0, 0.09, 361)
    eigenvalues = np.column_stack(
        [zeta] + [(A - B - 2 * CHI * (m - 2) / m * zeta) / 6 for m in [2, 3, 6]]
    )
    np.savetxt(
        HERE / "cyclic_eigenvalues.csv",
        eigenvalues,
        delimiter=",",
        header="zeta,re_nu_m2,re_nu_m3,re_nu_m6",
        comments="",
        fmt="%.16g",
    )
    eig_errors = []
    for m in [2, 3, 6]:
        for zz in [0, 0.0225, 0.045, 0.09, 0.9]:
            numerical = tangent_jacobian_fd(zz, m)
            expected_real = (A - B - 2 * CHI * (m - 2) / m * zz) / 6
            expected_imag = (A + B) / (2 * np.sqrt(3))
            eig_errors.extend(abs(numerical.real - expected_real))
            eig_errors.extend(abs(abs(numerical.imag) - expected_imag))
    assert max(eig_errors) < 1e-9

    # Full individual covariance for several repeated strategy compositions.
    minimum_full_covariance_eigenvalue = np.inf
    factor_errors = []
    for labels in [[0, 0, 1], [0, 1, 1], [0, 1, 2], [0, 0, 1, 1, 2, 2]]:
        lab = np.array(labels)
        n = len(lab)
        block = (lab[:, None] == lab[None, :]).astype(float)
        for zz in [0.0, 0.045, 0.09, 1 - H]:
            cov = H * np.ones((n, n)) + zz * block + (1 - H - zz) * np.eye(n)
            factors = np.zeros((n, 1 + 3 + n))
            factors[:, 0] = np.sqrt(H)
            factors[np.arange(n), 1 + lab] = np.sqrt(zz)
            factors[np.arange(n), 4 + np.arange(n)] = np.sqrt(max(0.0, 1 - H - zz))
            factor_errors.append(np.max(abs(cov - factors @ factors.T)))
            minimum_full_covariance_eigenvalue = min(
                minimum_full_covariance_eigenvalue, np.linalg.eigvalsh(cov).min()
            )
            assert np.max(abs(np.diag(cov) - 1)) < 1e-14
            assert np.max(abs(cov[lab[:, None] != lab[None, :]] - H)) < 1e-14
    assert minimum_full_covariance_eigenvalue > -1e-12

    # The universal covariance cancels from the replicator field identically.
    samples = np.array([[0.65, 0.22, 0.13], [0.2, 0.3, 0.5], [0.8, 0.1, 0.1], [1 / 3] * 3])
    universal_residual = max(
        np.max(abs(field(x, matrix(0.09)) - field(x, GAME - CHI * (M - 2) / M * 0.09 * np.eye(3))))
        for x in samples
    )
    assert universal_residual < 1e-14

    metadata = {
        "intervention": "Fixed individual variance and all cross-strategy Gaussian pair laws; change within-strategy covariance only.",
        "parameters": {
            "a": A,
            "b": B,
            "chi": CHI,
            "h": H,
            "m_trajectories": M,
            "initial_composition": X0.tolist(),
            "tau_max": TEND,
            "individual_variance": 1,
            "zeta_domain": [0, 1 - H],
            "zeta_plotted": [0, 0.09],
        },
        "method": "Weak deterministic replicator ODE, newly integrated with RK4 in simplex coordinates; converged by step halving and checked independently in log-ratio coordinates. No renormalization or clipping.",
        "verification": {
            "trajectories": checks,
            "tangent_eigenvalue_finite_difference_max_error": float(max(eig_errors)),
            "full_individual_covariance_minimum_eigenvalue_sampled": float(
                minimum_full_covariance_eigenvalue
            ),
            "factor_covariance_max_error": float(max(factor_errors)),
            "universal_term_field_cancellation_max_error": float(universal_residual),
            "errors_are": "Observed numerical convergence and algebraic residuals, not rigorous error bounds.",
        },
        "theory": {
            "stability_threshold_zeta_m3": (A - B) / (2 * CHI * (M - 2) / M),
            "stability_threshold_zeta_m6": (A - B) / (2 * CHI * (6 - 2) / 6),
            "m2_correction": 0,
            "equality": "For a,b>0, nonstationary interior trajectories lie on neutral closed entropy contours; the symmetric state is stationary.",
        },
        "legacy_relation": "The new stable and unstable effective fields equal those of the old r=.09, omega=0 and 1 examples, respectively, but the controlled noise intervention now fixes cross-strategy covariance h=.10. Every trajectory here was freshly integrated.",
    }
    metadata["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.iterdir())
        if p.suffix in {".npz", ".csv"} or p.name == "compute_cyclic.py"
    }
    (HERE / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata["verification"], indent=2))


if __name__ == "__main__":
    main()
