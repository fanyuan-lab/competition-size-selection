"""Recompute the numerical series for Figures 3 and 6."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from fixation import (
    exact_fixation,
    limit_curves,
    limit_potentials,
    sign_brackets,
    weak_cross,
    weak_discrete_residual,
    weak_polynomial,
)
from scipy.special import expit, logit
from pool import normal, full_pool, large_pool, mixed, small_pool


HERE = Path(__file__).resolve().parent
DATA = HERE / "results"


def csv(name, header, rows):
    np.savetxt(
        DATA / f"{name}.csv",
        np.asarray(rows),
        delimiter=",",
        header=header,
        comments="",
        fmt="%.17g" if name == "fig3e" else "%.12g",
    )


def coefficient_grid(x, sigmas, order):
    """Figure 3e. Evaluate both complementary shares without subtracting from one."""
    z, w = normal(order)
    x = np.asarray(x)[:, None]
    cc, dd, cd = mixed(x)
    rows = []
    for s in sigmas:
        score = logit(x) - .04 + .5*s**2*(dd-cc) + s*np.sqrt(cc+dd-2*cd)*z
        p, q = expit(score), expit(-score)
        contrast = q*np.exp(s*s*(1-dd))/(1-x) - p*np.exp(s*s*(1-cc))/x
        rows.append(np.sum(w*p*q*contrast, axis=1))
    return np.array(rows)


def pool_figure():
    """Check the finite-pool scan against direct integration and the large-pool limit."""
    x = 0.9
    cov = mixed(x)
    sizes = np.unique(
        np.r_[np.arange(2, 513), 1024, 2048, 4096, 10000, 30000, 100000, 300000, 1000000]
    )
    drift = full_pool(x, sizes, cov, order=180, step=0.04, extent=65)
    fine = full_pool(x, sizes, cov, order=260, step=0.025, extent=72)
    infinity = large_pool(x, cov, order=1000)[0]
    small = small_pool(x, cov, order=320)
    bracket = sign_brackets(sizes, fine)
    assert bracket == [[331.0, 332.0]]
    assert np.max(abs(drift - fine)) < 1e-7
    assert np.max(abs(small - fine[:2])) < 1e-8
    assert fine[1] < fine[0] < 0 < infinity
    csv("fig3b", "m,drift,lower_resolution_drift", np.column_stack([sizes, fine, drift]))

    sigmas = np.linspace(0, 8, 81)
    noise_curve = np.array(
        [
            [s, *small_pool(x, cov, sigma=s, order=700), large_pool(x, cov, sigma=s, order=700)[0]]
            for s in sigmas
        ]
    )
    noise_refinement = np.array(
        [
            [*small_pool(x, cov, sigma=s, order=1000), large_pool(x, cov, sigma=s, order=1000)[0]]
            for s in sigmas
        ]
    )
    noise_error = np.max(abs(noise_curve[:, 1:] - noise_refinement))
    assert noise_error < 1e-8
    noise_curve[:, 1:] = noise_refinement
    csv("fig3c", "sigma,drift_m2,drift_m3,drift_infinity", noise_curve)

    xd, sd = 0.65, 0.75
    ms = np.array([16, 24, 32, 48, 64, 96, 128, 256, 512])
    p_inf, a, c = large_pool(xd, mixed(xd), sigma=sd)
    scaled = ms * (full_pool(xd, ms, mixed(xd), sigma=sd, step=0.025) - p_inf)
    scaled_fine = ms * (
        full_pool(xd, ms, mixed(xd), sigma=sd, order=160, step=0.0125, extent=65) - p_inf
    )
    assert np.max(abs(scaled_fine - scaled)) < 1e-7
    assert np.all(abs(scaled_fine - a - c / ms) < abs(scaled_fine - a))
    csv(
        "fig3d",
        "m,scaled_full_kernel,A,second_order",
        zip_columns(ms, scaled_fine, np.full(len(ms), a), a + c / ms),
    )

    xe = np.linspace(0.02, 0.98, 180)
    se = np.linspace(0, 4, 160)
    coefficients = coefficient_grid(xe, se, 960)
    coarse = coefficient_grid(xe, se, 480)
    np.testing.assert_allclose(coefficients, coarse, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(np.sign(coefficients), np.sign(coarse))
    print("Fig 3e refinement", np.max(abs(coefficients-coarse)))
    p_x, p_s = np.meshgrid(xe, se)
    csv("fig3e", "x,sigma,A", zip_columns(p_x.ravel(), p_s.ravel(), coefficients.ravel()))

    return {
        "strong_noise": {
            "x": x,
            "beta": 1,
            "sigma": 4,
            "cost": 0.04,
            "eta": 1,
            "kappa": 0.6,
            "omega": 0,
            "v": 1,
            "integer_scan": [2, 512],
            "largest_pool": int(sizes[-1]),
            "minimizer_within_integer_scan": int(sizes[fine.argmin()]),
            "neutral_crossing_bracket": bracket[0],
            "drift_at_bracket": [float(fine[sizes == m][0]) for m in (331, 332)],
            "P2_minus_x": fine[0],
            "P3_minus_x": fine[1],
            "Pinf_minus_x": infinity,
            "m19_minus_x": fine[sizes == 19][0],
            "m1000000_minus_x": fine[-1],
            "max_refinement_difference": float(np.max(abs(drift - fine))),
            "m2_m3_direct_quadrature_difference": float(np.max(abs(small - fine[:2]))),
        },
        "noise_sweep_max_refinement_difference": float(noise_error),
        "asymptotic_validation": {
            "x": xd,
            "sigma": sd,
            "A": a,
            "C": c,
            "max_scaled_kernel_refinement_difference": float(np.max(abs(scaled_fine - scaled))),
        },
    }


def zip_columns(*cols):
    return np.column_stack(cols)


def fixation_figure():
    """Compare finite chains with the joint limit at three selection intensities."""
    strengths = (1, 10, 100)
    audits = {}
    for strength in strengths:
        x, fm, fs, derivative = limit_curves(strength)
        xf, fmf, fsf, df = limit_curves(strength, 20001)
        delta = fm - fs
        refined = fmf - fsf
        limit_diff = float(np.max(abs(delta - refined[::2])))
        assert limit_diff < 1e-8
        csv(f"fig6_limit_{strength}", "x,F_M,F_SS", zip_columns(xf, fmf, fsf))
        item = {
            "limit_founder_slope_difference": df,
            "limit_difference_x015_x060": list(np.interp([0.15, 0.6], xf, refined)),
            "limit_crossing_bracket": sign_brackets(xf[1:-1], refined[1:-1]),
            "limit_refinement_difference": limit_diff,
            "chains": {},
        }
        for n in (100, 1000):
            phi, residuals = exact_fixation(n, strength, 41)
            phif, residuals_fine = exact_fixation(n, strength, 61)
            error = max(float(np.max(abs(phi[k] - phif[k]))) for k in phi)
            assert error < 1e-9
            assert max(residuals_fine.values()) < 2e-15
            j = np.arange(n + 1)
            fdelta = phif["M"] - phif["SS"]
            assert fdelta[1] < 0 < fdelta[-2]
            csv(
                f"fig6_N{n}_lambda{strength}",
                "j,x,phi_M,phi_SS",
                zip_columns(j, j / n, phif["M"], phif["SS"]),
            )
            item["chains"][n] = {
                "beta": strength / n,
                "sigma": np.sqrt(strength / n),
                "N_times_founder_difference": n * fdelta[1],
                "difference_x015_x060": [fdelta[int(0.15 * n)], fdelta[int(0.6 * n)]],
                "crossing_brackets": sign_brackets(j[1:-1] / n, fdelta[1:-1]),
                "max_backward_residual": max(residuals_fine.values()),
                "max_refinement_difference": error,
            }
        audits[strength] = item

    x = np.linspace(0, 1, 501)
    local = -1 + 3 * x - 1.09 * x**2
    local_root = brentq(lambda y: -1 + 3 * y - 1.09 * y**2, 0, 1)
    weak = x * (1 - x) * weak_polynomial(x)
    pop = np.unique(np.geomspace(3, 1000, 65).astype(int))
    roots = np.array([weak_cross(n) for n in pop])
    csv("fig6a", "x,local_shape,fixation_shape", zip_columns(x, local, weak))
    csv("fig6b", "N,weak_polynomial_root", zip_columns(pop, roots))
    xx = np.arange(101) / 100
    weak_cases = [
        xx * (1 - xx) * weak_polynomial(xx, 100, kappa=kappa) for kappa in (0.3, 0.7, 1.0)
    ]
    assert np.all(weak_cases[-1][1:-1] <= 1e-14)
    csv("fig6e", "x,kappa_03,kappa_07,kappa_1", zip_columns(xx, *weak_cases))
    residuals = {n: weak_discrete_residual(n) for n in (3, 10, 100, 1000)}
    assert max(residuals.values()) < 1e-12

    # At x=0 both unnormalized densities equal one. Equality of their
    # normalizing integrals is therefore equality of the founder slopes.
    def normalizer_difference(strength):
        def integrand(x):
            pm, ps = limit_potentials(x)
            return np.exp(-strength * pm) - np.exp(-strength * ps)

        return quad(integrand, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    founder_cross = brentq(normalizer_difference, 200, 250)
    founder_cross_grid = brentq(lambda value: limit_curves(value, 20001)[3], 200, 250)
    assert abs(founder_cross - founder_cross_grid) < 1e-6
    assert limit_curves(200)[3] < 0 < limit_curves(250)[3]
    slope_strengths = np.geomspace(1, 300, 121)
    slope_difference = [limit_curves(value, 2001)[3] for value in slope_strengths]
    csv(
        "fig6_founder_limit",
        "lambda,boundary_slope_difference",
        zip_columns(slope_strengths, slope_difference),
    )
    return {
        "local_crossing": local_root,
        "large_N_weak_crossing": weak_cross(),
        "limit_founder_ordering": {
            "crossing_bracket_lambda": [200, 250],
            "crossing_lambda": founder_cross,
            "crossing_refinement_difference": abs(founder_cross - founder_cross_grid),
        },
        "discrete_polynomial_residuals": residuals,
        "strengths": audits,
    }


def main():
    DATA.mkdir(exist_ok=True)
    checks = {"Fig3": pool_figure(), "Fig6": fixation_figure()}
    (DATA / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
