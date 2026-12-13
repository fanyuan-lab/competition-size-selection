"""Exact Gaussian m=3 candidate-share integration for the matched control.

This is a deterministic numerical calculation, not a weak-noise expansion.
Run with numpy; output files are written under results/.
"""

from pathlib import Path
import csv
import hashlib
import json
import math
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent / "results" / "finite_strength"
HERE.mkdir(parents=True, exist_ok=True)
PARAMETERS = dict(x=0.6, m=3, c=0.04, kappa=0.2, omega=1.0, v=1.0, eta=1.0, q=0.6)
X = PARAMETERS["x"]
COST = PARAMETERS["c"]
CD = PARAMETERS["omega"] * PARAMETERS["kappa"] * PARAMETERS["q"]
P1 = 3 * X * (1 - X) ** 2
P2 = 3 * X**2 * (1 - X)


class ExactKernel:
    """Integrate two independent Gaussian sum/difference coordinates.

    For CDD, subtract the C noise from both D noises. For CCD, subtract
    the D noise from both C noises. The two differences have variance
    d=2(1-CD) and covariance o=1+within-2 CD. Their mean and half difference
    are independent with variances (d+o)/2 and (d-o)/2. A logaddexp version
    of log(2 cosh) makes all weights numerically stable.
    """

    def __init__(self, sigma, environment, order=121):
        nodes, weights = hermgauss(order)
        nodes = np.sqrt(2) * nodes
        weights = weights / np.sqrt(np.pi)
        self.weights = (weights[:, None] * weights[None, :]).ravel()
        self.fields = []
        within_dd = PARAMETERS["q"] if environment == "cp" else 1.0
        within_cc = PARAMETERS["kappa"] ** 2 * PARAMETERS["q"] if environment == "cp" else 1.0
        for within in [within_dd, within_cc]:
            diagonal = 2 * (1 - CD)
            offdiagonal = 1 + within - 2 * CD
            mean = nodes[:, None] * np.sqrt((diagonal + offdiagonal) / 2)
            contrast = nodes[None, :] * np.sqrt(max(0.0, (diagonal - offdiagonal) / 2))
            self.fields.append(
                (sigma * mean + np.logaddexp(sigma * contrast, -sigma * contrast)).ravel()
            )

    def drift(self, beta):
        betas = np.atleast_1d(beta)
        result = np.empty(len(betas))
        for i in range(0, len(betas), 24):
            shift = betas[i : i + 24, None] * COST
            q1 = np.exp(-np.logaddexp(0.0, shift + self.fields[0][None, :])) @ self.weights
            q2 = np.exp(-np.logaddexp(0.0, shift - self.fields[1][None, :])) @ self.weights
            result[i : i + 24] = X**3 + P1 * q1 + P2 * q2 - X
        return float(result[0]) if np.ndim(beta) == 0 else result


def calculate_grid(betas, sigmas, order):
    result = {env: np.empty((len(sigmas), len(betas))) for env in ["cp", "ss"]}
    for row, sigma in enumerate(sigmas):
        for env in result:
            result[env][row] = ExactKernel(sigma, env, order).drift(betas)
    return result


def boundary_at_sigma(sigma, order=141):
    if sigma == 0:
        return 0.0
    kernel = ExactKernel(sigma, "cp", order)
    lower, upper = 0.0, 8.0
    assert kernel.drift(lower) > 0 and kernel.drift(upper) < 0
    for _ in range(44):
        mid = (lower + upper) / 2
        if kernel.drift(mid) > 0:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2


def independent_original_coordinates(beta, sigma, environment, order=128, radius=9.0):
    """Independent 3-D Gauss--Legendre integration of original weights.

    Each composition uses its full 3-by-3 covariance matrix and an eigenfactor.
    No noise-difference reduction or 2 cosh formula is used. The independent
    standard-normal coordinates are integrated on [-9,9]^3. The missing
    Gaussian probability is at most 3 erfc(9/sqrt(2)) < 6.8e-19. Singular
    strategy-shared covariance is supported by zero eigenvalues.
    """
    nodes, weights = leggauss(order)
    nodes = radius * nodes
    weights = radius * weights * np.exp(-(nodes**2) / 2) / np.sqrt(2 * np.pi)
    ns = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1)
    ws = (weights[:, None, None] * weights[None, :, None] * weights[None, None, :]).ravel()
    qs = []
    for k in [1, 2]:
        is_c = np.arange(3) < k
        cov = np.full((3, 3), CD)
        cc = PARAMETERS["kappa"] ** 2 * PARAMETERS["q"] if environment == "cp" else 1.0
        dd = PARAMETERS["q"] if environment == "cp" else 1.0
        cov[np.ix_(is_c, is_c)] = cc
        cov[np.ix_(~is_c, ~is_c)] = dd
        np.fill_diagonal(cov, 1.0)
        eig, vec = np.linalg.eigh(cov)
        assert eig.min() > -1e-13
        noise = (vec * np.sqrt(np.maximum(0.0, eig))) @ ns
        logw = sigma * noise - beta * COST * is_c[:, None]
        logw -= np.max(logw, axis=0)
        weight = np.exp(logw)
        cshare = weight[is_c].sum(axis=0) / weight.sum(axis=0)
        qs.append(float(cshare @ ws))
    return X**3 + P1 * qs[0] + P2 * qs[1] - X


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    started = time.time()
    beta = np.linspace(0.0, 4.0, 161)
    sigma = np.linspace(0.0, 2.0, 121)
    print("Computing order 101 and order 141 on all grid nodes", flush=True)
    low = calculate_grid(beta, sigma, 101)
    high = calculate_grid(beta, sigma, 141)
    convergence = {env: float(np.max(np.abs(low[env] - high[env]))) for env in low}
    print("Grid convergence:", convergence, flush=True)
    # Classification never claims a rigorous error bound from quadrature order.
    # The empirical 1e-8 exclusion band is >100 times the observed grid error.
    tolerance = 1e-8
    cls = np.full(high["cp"].shape, -1, dtype=np.int8)
    cls[(high["cp"] > tolerance) & (high["ss"] < -tolerance)] = 1
    cls[(high["cp"] < -tolerance) & (high["ss"] < -tolerance)] = 0
    assert np.max(high["ss"]) < tolerance
    print("Computing numerical CP zero boundary", flush=True)
    boundary = np.array([boundary_at_sigma(s, 141) for s in sigma])
    bcheck_sigmas = np.linspace(0.0, 2.0, 21)
    bcheck141 = np.array([boundary_at_sigma(s, 141) for s in bcheck_sigmas])
    bcheck201 = np.array([boundary_at_sigma(s, 201) for s in bcheck_sigmas])
    boundary_error = float(np.max(np.abs(bcheck141 - bcheck201)))
    print("Boundary beta convergence:", boundary_error, flush=True)
    witness = [0.001, np.sqrt(0.001)]
    points = [witness, [1.0, 1.0], [1.0, 2.0], [2.0, 0.5], [0.0, 2.0], [4.0, 2.0], [3.0, 1.0]]
    records = []
    for beta_v, sigma_v in points:
        for env in ["cp", "ss"]:
            values = {
                str(n): ExactKernel(sigma_v, env, n).drift(beta_v) for n in [41, 81, 101, 141, 201]
            }
            independent96 = independent_original_coordinates(beta_v, sigma_v, env, 96)
            independent128 = independent_original_coordinates(beta_v, sigma_v, env, 128)
            records.append(
                dict(
                    beta=beta_v,
                    sigma=sigma_v,
                    environment=env,
                    drift=values["201"],
                    hermite_orders=values,
                    independent_legendre96=independent96,
                    independent_legendre128=independent128,
                    independent_discrepancy=abs(independent128 - values["201"]),
                    legendre_order_difference=abs(independent128 - independent96),
                )
            )
        print("Validated point:", beta_v, sigma_v, flush=True)
    independent_max = max(r["independent_discrepancy"] for r in records)
    assert independent_max < 1e-8, independent_max
    assert max(convergence.values()) < 1e-9, convergence
    assert boundary_error < 1e-7, boundary_error
    np.savez_compressed(
        HERE / "finite_strength_scan.npz",
        beta=beta,
        sigma=sigma,
        drift_cp=high["cp"],
        drift_ss=high["ss"],
        drift_cp_order101=low["cp"],
        drift_ss_order101=low["ss"],
        resolved_sign_class=cls,
        boundary_beta=boundary,
        boundary_sigma=sigma,
        sign_tolerance=tolerance,
    )
    write_csv(
        HERE / "finite_strength_scan.csv",
        ["beta", "sigma", "drift_cp", "drift_ss", "resolved_sign_class"],
        (
            [b, s, high["cp"][si, bi], high["ss"][si, bi], int(cls[si, bi])]
            for si, s in enumerate(sigma)
            for bi, b in enumerate(beta)
        ),
    )
    write_csv(HERE / "cp_zero_boundary.csv", ["sigma", "beta_at_cp_zero"], zip(sigma, boundary))
    write_csv(
        HERE / "representative_points.csv",
        ["beta", "sigma", "environment", "drift"],
        ([r["beta"], r["sigma"], r["environment"], r["drift"]] for r in records),
    )
    meta = dict(
        parameters=PARAMETERS,
        interpretation="Large-population binomial candidate composition; exact Gaussian normalized-weight expectation; no weak-noise approximation.",
        mean_payoffs="pi_C=-c, pi_D=0; the common payoff offset cancels.",
        drift="P_3(x)-x, without normalization by beta; well-defined at beta=0.",
        gaussian_covariances={
            "cp": {"CC": 0.024, "DD": 0.6, "CD": 0.12},
            "ss": {"CC": 1.0, "DD": 1.0, "CD": 0.12},
            "individual_variances": 1.0,
        },
        primary_integration="Two independent Gaussian mean/contrast coordinates; 141-node tensor Gauss-Hermite per dimension.",
        grid={"beta": [0.0, 4.0, 161], "sigma": [0.0, 2.0, 121]},
        grid_order101_vs141_max_abs_difference=convergence,
        boundary_root="Pointwise decreasing CP drift in beta; bisection bracket [0,8], 44 iterations; empirical quadrature boundary, not an exact analytic curve.",
        boundary_order141_vs201_max_abs_beta_difference=boundary_error,
        independent_check="Original three-noise covariance eigenfactor and normalized softmax; tensor Gauss-Legendre on [-9,9]^3 at 96 and 128 nodes per dimension.",
        independent_check_max_abs_discrepancy=independent_max,
        gaussian_tail_probability_bound=3 * math.erfc(9 / np.sqrt(2)),
        sign_class={
            "1": "CP drift >1e-8 and SS drift <-1e-8",
            "0": "both drifts <-1e-8",
            "-1": "within numerical exclusion band or unresolved",
        },
        scope="Numerical sign map only for listed parameters; it is not a proof that every m=3 comparison reverses selection. Quadrature convergence is empirical, not a rigorous certified bound.",
        boundary_checks={
            "sigma": bcheck_sigmas.tolist(),
            "beta_order141": bcheck141.tolist(),
            "beta_order201": bcheck201.tolist(),
        },
        representative_points=records,
        elapsed_seconds=time.time() - started,
    )
    for r in meta["representative_points"][:2]:
        r["normalized_G3_at_weak_witness"] = r["drift"] / ((2 / 3) * witness[0] * X * (1 - X))
    meta["file_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            HERE / "finite_strength_scan.npz",
            HERE / "finite_strength_scan.csv",
            HERE / "cp_zero_boundary.csv",
            HERE / "representative_points.csv",
        ]
    }
    (HERE / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete": True,
                "elapsed_seconds": meta["elapsed_seconds"],
                "convergence": convergence,
                "independent_check": independent_max,
                "boundary_error": boundary_error,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
