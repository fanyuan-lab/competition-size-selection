"""Reproduce numerical Results panels 3b–e and 6a–e and their source data."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from fixation import (exact_fixation, limit_curves, limit_potentials, sign_brackets,
                      weak_cross, weak_discrete_residual, weak_polynomial)
from pool import full_pool, large_pool, mixed, small_pool


HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
FIGURES = HERE / 'figures'
TEAL, PLUM, GOLD, INK, MUTED = '#087d76', '#713b79', '#c87621', '#18252d', '#60727c'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK,
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
    'legend.fontsize': 8, 'legend.frameon': False, 'axes.grid': False, 'svg.fonttype': 'none',
    'xtick.color': INK, 'ytick.color': INK, 'axes.titlelocation': 'left',
})


def csv(name, header, rows):
    np.savetxt(DATA / f'{name}.csv', np.asarray(rows), delimiter=',',
               header=header, comments='', fmt='%.12g')


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.png', dpi=210)
    plt.close(fig)


def neutral(ax):
    ax.axhline(0, ls=':', lw=1, color=MUTED, zorder=0)


def pool_figure():
    x = .9
    cov = mixed(x)
    sizes = np.unique(np.r_[np.arange(2, 513), 1024, 2048, 4096,
                            10000, 30000, 100000, 300000, 1000000])
    drift = full_pool(x, sizes, cov, order=180, step=.04, extent=65)
    fine = full_pool(x, sizes, cov, order=260, step=.025, extent=72)
    infinity = large_pool(x, cov, order=1000)[0]
    small = small_pool(x, cov, order=320)
    bracket = sign_brackets(sizes, fine)
    assert bracket == [[331., 332.]]
    assert np.max(abs(drift - fine)) < 1e-7
    assert np.max(abs(small - fine[:2])) < 1e-8
    assert fine[1] < fine[0] < 0 < infinity
    csv('fig3b', 'm,drift,lower_resolution_drift', np.column_stack([sizes, fine, drift]))

    sigmas = np.linspace(0, 8, 81)
    noise_curve = np.array([[s, *small_pool(x, cov, sigma=s, order=700),
                             large_pool(x, cov, sigma=s, order=700)[0]]
                            for s in sigmas])
    noise_refinement = np.array([[*small_pool(x, cov, sigma=s, order=1000),
                                  large_pool(x, cov, sigma=s, order=1000)[0]]
                                 for s in sigmas])
    noise_error = np.max(abs(noise_curve[:, 1:] - noise_refinement))
    assert noise_error < 1e-8
    noise_curve[:, 1:] = noise_refinement
    csv('fig3c', 'sigma,drift_m2,drift_m3,drift_infinity', noise_curve)

    xd, sd = .65, .75
    ms = np.array([16, 24, 32, 48, 64, 96, 128, 256, 512])
    p_inf, a, c = large_pool(xd, mixed(xd), sigma=sd)
    scaled = ms * (full_pool(xd, ms, mixed(xd), sigma=sd, step=.025) - p_inf)
    scaled_fine = ms * (full_pool(xd, ms, mixed(xd), sigma=sd, order=160,
                                  step=.0125, extent=65) - p_inf)
    assert np.max(abs(scaled_fine - scaled)) < 1e-7
    assert np.all(abs(scaled_fine - a - c / ms) < abs(scaled_fine - a))
    csv('fig3d', 'm,scaled_full_kernel,A,second_order',
        zip_columns(ms, scaled_fine, np.full(len(ms), a), a + c / ms))

    xe = np.linspace(.02, .98, 180)
    se = np.linspace(0, 4, 160)
    coefficients = np.array([[large_pool(xx, mixed(xx), sigma=s, order=120)[1]
                              for xx in xe] for s in se])
    p_x, p_s = np.meshgrid(xe, se)
    csv('fig3e', 'x,sigma,A', zip_columns(p_x.ravel(), p_s.ravel(), coefficients.ravel()))

    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.0), layout='constrained')
    ax = axs[0, 0]
    neutral(ax)
    shown = np.unique(np.r_[[2, 3, 4, 5, 8, 12, 16, 19, 24, 32, 48, 64, 96],
                            [128, 192, 256, 331, 332, 512], sizes[sizes > 512]])
    display = np.isin(sizes, shown)
    ax.plot(sizes[display], fine[display], 'o-', lw=1.25, ms=3, color=TEAL,
            label='Finite pools')
    ax.axhline(infinity, ls='--', color=PLUM, lw=1.2, label=r'$m\to\infty$')
    ax.annotate('331–332', (331.5, 0), xytext=(900, -.021),
                arrowprops={'arrowstyle': '-', 'color': MUTED}, fontsize=8)
    ax.set(xscale='log', xlabel='Pool size $m$', ylabel=r'$P_m-x$',
           title='b   Pool size reverses recruitment bias')
    ax.legend(loc='lower right')

    ax = axs[0, 1]
    neutral(ax)
    for k, color, label in [(1, GOLD, '$m=2$'), (2, TEAL, '$m=3$'),
                            (3, PLUM, r'$m\to\infty$')]:
        ax.plot(sigmas, noise_curve[:, k], color=color, lw=1.55, label=label)
    ax.set(xlabel=r'Noise amplitude $\sigma$', ylabel=r'$P_m-x$',
           title='c   Small pools and the large-pool limit')
    ax.legend(loc='upper left')

    ax = axs[1, 0]
    inv = np.linspace(0, 1/ms.min(), 100)
    ax.axhline(a, color=PLUM, ls='--', lw=1.2, label=r'$\mathcal{A}$')
    ax.plot(inv, a + c * inv, color=GOLD, lw=1.25,
            label=r'$\mathcal{A}+\mathcal{C}/m$')
    ax.scatter(1/ms, scaled_fine, color=TEAL, s=15, zorder=3, label='Full kernel')
    ax.set(xlabel='$1/m$', ylabel=r'$m(P_m-P_\infty)$',
           title='d   Second-order correction')
    ax.legend(loc='lower right')

    ax = axs[1, 1]
    ax.contourf(xe, se, coefficients, levels=[-np.inf, 0, np.inf],
                colors=['#b8ded7', '#e3cce6'])
    ax.contour(xe, se, coefficients, levels=[0], colors=[INK], linewidths=.9)
    ax.text(.24, 2.35, 'Increasing', color='#00594f', fontweight='bold')
    ax.text(.85, .39, 'Decreasing', color='#60256a', fontweight='bold', ha='center')
    ax.set(xlabel='Cooperator frequency $x$', ylabel=r'Noise amplitude $\sigma$',
           title='e   Eventual direction as pools grow')
    save(fig, 'Fig3b-e')

    return {
        'strong_noise': {
            'x': x, 'beta': 1, 'sigma': 4, 'cost': .04, 'eta': 1, 'kappa': .6,
            'omega': 0, 'v': 1, 'integer_scan': [2, 512], 'largest_pool': int(sizes[-1]),
            'minimizer_within_integer_scan': int(sizes[fine.argmin()]),
            'neutral_crossing_bracket': bracket[0],
            'drift_at_bracket': [float(fine[sizes == m][0]) for m in (331, 332)],
            'P2_minus_x': fine[0], 'P3_minus_x': fine[1],
            'Pinf_minus_x': infinity, 'm19_minus_x': fine[sizes == 19][0],
            'm1000000_minus_x': fine[-1],
            'max_refinement_difference': float(np.max(abs(drift - fine))),
            'm2_m3_direct_quadrature_difference': float(np.max(abs(small - fine[:2]))),
        },
        'noise_sweep_max_refinement_difference': float(noise_error),
        'asymptotic_validation': {
            'x': xd, 'sigma': sd, 'A': a, 'C': c,
            'max_scaled_kernel_refinement_difference': float(np.max(abs(scaled_fine - scaled))),
        },
    }


def zip_columns(*cols):
    return np.column_stack(cols)


def fixation_figure():
    strengths = (1, 10, 100)
    limits, curves, audits = {}, {}, {}
    for strength in strengths:
        x, fm, fs, derivative = limit_curves(strength)
        xf, fmf, fsf, df = limit_curves(strength, 20001)
        delta = fm - fs
        refined = fmf - fsf
        limit_diff = float(np.max(abs(delta - refined[::2])))
        assert limit_diff < 1e-8
        limits[strength] = (xf, refined, df)
        csv(f'fig6_limit_{strength}', 'x,F_M,F_SS', zip_columns(xf, fmf, fsf))
        item = {'limit_founder_slope_difference': df,
                'limit_difference_x015_x060': list(np.interp([.15, .6], xf, refined)),
                'limit_crossing_bracket': sign_brackets(xf[1:-1], refined[1:-1]),
                'limit_refinement_difference': limit_diff, 'chains': {}}
        for n in (100, 1000):
            phi, residuals = exact_fixation(n, strength, 41)
            phif, residuals_fine = exact_fixation(n, strength, 61)
            error = max(float(np.max(abs(phi[k] - phif[k]))) for k in phi)
            assert error < 1e-9
            assert max(residuals_fine.values()) < 2e-15
            j = np.arange(n + 1)
            fdelta = phif['M'] - phif['SS']
            assert fdelta[1] < 0 < fdelta[-2]
            curves[n, strength] = (j / n, fdelta)
            csv(f'fig6_N{n}_lambda{strength}', 'j,x,phi_M,phi_SS',
                zip_columns(j, j / n, phif['M'], phif['SS']))
            item['chains'][n] = {
                'beta': strength / n, 'sigma': np.sqrt(strength / n),
                'N_times_founder_difference': n * fdelta[1],
                'difference_x015_x060': [fdelta[int(.15 * n)], fdelta[int(.6 * n)]],
                'crossing_brackets': sign_brackets(j[1:-1] / n, fdelta[1:-1]),
                'max_backward_residual': max(residuals_fine.values()),
                'max_refinement_difference': error,
            }
        audits[strength] = item

    x = np.linspace(0, 1, 501)
    local = -1 + 3*x - 1.09*x**2
    local_root = brentq(lambda y: -1 + 3*y - 1.09*y**2, 0, 1)
    weak = x * (1 - x) * weak_polynomial(x)
    pop = np.unique(np.geomspace(3, 1000, 65).astype(int))
    roots = np.array([weak_cross(n) for n in pop])
    csv('fig6a', 'x,local_shape,fixation_shape', zip_columns(x, local, weak))
    csv('fig6b', 'N,weak_polynomial_root', zip_columns(pop, roots))
    xx = np.arange(101) / 100
    weak_cases = [xx * (1 - xx) * weak_polynomial(xx, 100, kappa=kappa)
                  for kappa in (.3, .7, 1.)]
    assert np.all(weak_cases[-1][1:-1] <= 1e-14)
    csv('fig6e', 'x,kappa_03,kappa_07,kappa_1', zip_columns(xx, *weak_cases))
    residuals = {n: weak_discrete_residual(n) for n in (3, 10, 100, 1000)}
    assert max(residuals.values()) < 1e-12

    fig = plt.figure(figsize=(9.1, 8.0), layout='constrained')
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.08])
    a, b, c = [fig.add_subplot(gs[0, i:i+2]) for i in (0, 2, 4)]
    d_axes = [fig.add_subplot(gs[1, i:i+2]) for i in (0, 2, 4)]
    founder, e = fig.add_subplot(gs[2, :3]), fig.add_subplot(gs[2, 3:])
    neutral(a)
    a.axvspan(weak_cross(), local_root, color='#eee5d7', zorder=0)
    a.plot(x, local / np.max(abs(local)), color=TEAL, lw=1.5, label='Local selection')
    a.plot(x, weak / np.max(abs(weak)), color=PLUM, lw=1.5, label='Fixation response')
    a.set(xlabel='Initial frequency $x$', ylabel='Scaled response', ylim=(-1.05, 1.35),
          title='a   Different crossings')
    a.legend(loc='upper left')

    b.plot(pop, roots, color=PLUM, lw=1.5, label='Fixation')
    b.axhline(local_root, color=TEAL, ls='--', label='Local, large $N$')
    b.axhline(weak_cross(), color=MUTED, ls=':', label=r'Fixation, $N\to\infty$')
    b.set(xscale='log', xlabel='Population size $N$', ylabel='Interpolated crossing',
          title='b   Finite-population shift', ylim=(.22, .47))
    b.legend(loc='upper right')

    neutral(c)
    for i, (offset, label, color) in enumerate([(-.17, '$x=0.15$', GOLD),
                                                (.17, '$x=0.60$', TEAL)]):
        heights = [audits[s]['limit_difference_x015_x060'][i] for s in strengths]
        c.bar(np.arange(3) + offset, heights, width=.32, label=label, color=color)
    c.set_yscale('symlog', linthresh=.001)
    c.set_yticks([-.01, -.001, 0, .001, .01, .1],
                 ['−0.01', '−0.001', '0', '0.001', '0.01', '0.1'])
    c.set(xticks=np.arange(3), xticklabels=[str(s) for s in strengths],
          xlabel=r'$\lambda=N\beta$', ylabel=r'$F^M-F^{SS}$', title='c   Joint limit')
    c.legend(loc='upper left', ncol=2, columnspacing=.9)

    for i, (ax, strength) in enumerate(zip(d_axes, strengths)):
        neutral(ax)
        xf, fd, _ = limits[strength]
        ax.plot(xf, fd, color=INK, lw=1.3, ls='--', label='Joint limit')
        for n, color in [(100, GOLD), (1000, TEAL)]:
            grid, delta = curves[n, strength]
            ax.plot(grid, delta, color=color, lw=1.05, label=f'$N={n}$')
        prefix = 'd   ' if i == 0 else ''
        ax.set(xlabel='Initial frequency $x$', ylabel=r'$\phi_N^M-\phi_N^{SS}$',
               title=prefix + rf'$\lambda={strength}$')
    d_axes[-1].legend(loc='upper left')

    neutral(e)
    for k, y, color in zip((.3, .7, 1.), weak_cases, (TEAL, GOLD, PLUM)):
        e.plot(xx, y, color=color, label=rf'$\kappa={k:g}$')
    e.set(xlabel='Initial frequency $x$', ylabel='Weak-response shape',
          title=r'e   Weak response at $N=100$')
    e.legend(loc='upper left')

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
    neutral(founder)
    for n, color, mark in [(100, GOLD, 's'), (1000, TEAL, 'o')]:
        founder.semilogx(strengths, [audits[s]['chains'][n]['N_times_founder_difference']
                                    for s in strengths], marker=mark, ms=4, lw=1,
                         color=color, label=f'$N={n}$')
    slope_strengths = np.geomspace(1, 300, 121)
    slope_difference = [limit_curves(value, 2001)[3] for value in slope_strengths]
    founder.semilogx(slope_strengths, slope_difference, color=INK, ls='--',
                     lw=1.15, label='Joint-limit slope')
    founder.plot(founder_cross, 0, 'o', mfc='white', mec=INK, ms=4, zorder=4)
    founder.annotate(r'$\lambda\approx217.68$', (founder_cross, 0), xytext=(62, .52),
                     arrowprops={'arrowstyle': '-', 'color': MUTED}, fontsize=8)
    founder.set(xticks=[1, 10, 100, 300], xticklabels=['1', '10', '100', '300'],
                xlabel=r'$\lambda=N\beta$', ylabel=r'$N[\phi_N^M(1)-\phi_N^{SS}(1)]$',
                title='Single-founder detail')
    founder.legend(loc='lower left')
    csv('fig6_founder_limit', 'lambda,boundary_slope_difference',
        zip_columns(slope_strengths, slope_difference))
    save(fig, 'Fig6a-e')

    return {'local_crossing': local_root, 'large_N_weak_crossing': weak_cross(),
            'limit_founder_ordering': {
                'crossing_bracket_lambda': [200, 250],
                'crossing_lambda': founder_cross,
                'crossing_refinement_difference': abs(founder_cross - founder_cross_grid),
            },
            'discrete_polynomial_residuals': residuals, 'strengths': audits}


def main():
    for directory in (DATA, FIGURES):
        directory.mkdir(exist_ok=True)
    checks = {'Fig3': pool_figure(), 'Fig6': fixation_figure()}
    (DATA / 'checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
