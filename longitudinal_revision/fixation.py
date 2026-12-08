"""Full finite-N fixation and joint population-size/selection limits."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
ARCHIVED = (ROOT / 'figures/source/review_corrections_20260930'
            / 'build_matched_fixation.py')
spec = spec_from_file_location('archived_matched_fixation', ARCHIVED)
archived = module_from_spec(spec)
spec.loader.exec_module(archived)


def exact_fixation(n, strength, order):
    curves, residuals = {}, {}
    for name, law in [('M', 'mixed'), ('SS', 'shared')]:
        curves[name], residuals[name] = archived.fixation(
            n, 3, strength / n, np.sqrt(strength / n), law, order)
    return curves, residuals


def weak_polynomial(x, n=np.inf, eta=1., kappa=.3):
    a, b = eta * (1 - kappa**2), eta * (1 + kappa**2)
    aa = a * (1 - 2/n)
    return -2 + aa + b/n**2 + (4 + aa) * x - b * x**2


def weak_cross(n=np.inf):
    return brentq(weak_polynomial, 0, 1, args=(n,))


def weak_discrete_residual(n, eta=1., kappa=.3):
    """Check the explicit response against the linearized backward equation."""
    x = np.arange(n + 1) / n
    j = np.arange(1, n)
    a_times_alpha = 2 / 9
    u = (a_times_alpha * n**3 / (12 * (n - 1) * (n - 2)) *
         x * (1 - x) * weak_polynomial(x, n, eta, kappa))
    f = ((n - j - 1) * (eta * x[1:-1] - 1)
         - (j - 1) * (eta * kappa**2 * x[1:-1] - 1)) / (n - 2)
    return float(np.max(abs(np.diff(u, n=2) + a_times_alpha / (n - 1) * f)))


def limit_potentials(x):
    # Integrals of H_m, using m=3, g=-c, eta=omega=v=chi=1, kappa=.3.
    int_m = -.04 * x + (.7 * x**2 / 2 - .49 * x**3 / 3) / 3
    int_ss = -.04 * x + (x - 2.3 * x**2 / 2 + .6 * x**3 / 3) / 3

    return (2/3) * int_m, (2/3) * int_ss


def limit_curves(strength, points=10001):
    x = np.linspace(0, 1, points)

    def cumulative(potential):
        logs = -strength * potential
        shift = logs.max()
        density = np.exp(logs - shift)
        primitive = cumulative_simpson(density, x=x, initial=0)
        return primitive / primitive[-1], np.exp(-shift) / primitive[-1]

    potential_m, potential_ss = limit_potentials(x)
    fm, sm = cumulative(potential_m)
    fs, ss = cumulative(potential_ss)
    return x, fm, fs, sm - ss


def sign_brackets(x, difference):
    """Report actual grid brackets, including zero states inside a bracket."""
    nz = np.flatnonzero(difference)
    return [[float(x[i]), float(x[j])] for i, j in zip(nz[:-1], nz[1:])
            if np.sign(difference[i]) != np.sign(difference[j])]
