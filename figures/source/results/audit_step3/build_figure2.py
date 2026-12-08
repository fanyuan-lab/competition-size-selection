"""Preview Figure 2 with a finite-strength matched-law comparison.

Run only after finite_strength_scan.npz has been generated and validated.
Archived weak-limit and phase-map inputs are read without modification.
All marks remain vector in PDF/SVG; this script never overwrites Figure2.*.
"""
from pathlib import Path
import hashlib
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import fitz

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
ROOT = HERE.parents[3]
BLUE = '#2F6BCE'
RED = '#D64A4A'
INK = '#28313B'
GRAY = '#858585'
FILLS = ['#EEEEEE', '#DCEAF7', '#F6DCDD', '#F3E8C9', '#DFE4ED']
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8,
    'axes.linewidth': .6, 'lines.linewidth': 1.1,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'mathtext.fontset': 'dejavusans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.facecolor': 'white',
})


def read(name):
    return np.genfromtxt(DATA / name, delimiter=',', names=True)


def panel(ax, letter):
    ax.text(-.17, 1.035, letter, transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom', color=INK)


def zero(ax):
    ax.axhline(0, color='#ABB2B9', lw=.7, zorder=0)


def legend(ax, **kw):
    return ax.legend(frameon=False, handlelength=2.3, borderpad=.15, **kw)


def kernel_panel(ax, kernel, m, inset=False):
    ax.plot(kernel['x'], kernel[f'm{m}_strategy_shared'], color=RED,
            label='Strategy-shared')
    ax.plot(kernel['x'], kernel[f'm{m}_common_private'], color=BLUE, ls='--',
            label='Common/private')
    zero(ax)
    ax.set(xlim=(0, 1), xticks=[0, .5, 1], xlabel='$x$',
           ylabel=fr'$G_{m}$', ylim=(-.32, .32), yticks=[-.3, 0, .3])
    if not inset:
        ax.text(.97, .92, fr'$m={m}$', transform=ax.transAxes,
                ha='right', fontsize=8)
        legend(ax, loc='lower left', fontsize=7)
    else:
        ax.set(xticks=[0, 1], yticks=[0], xlabel='', ylabel='$G_2$')
        ax.tick_params(labelsize=6.5, length=2, pad=1)
        ax.set_ylabel('$G_2$', fontsize=7, labelpad=2)
        ax.text(.54, .88, '$m=2$', transform=ax.transAxes, fontsize=7,
                ha='center', va='top')
        ax.text(.51, -.19, '$x$', transform=ax.transAxes, fontsize=7,
                ha='center', va='top')


def mechanism_panel(ax, mech):
    x = mech['x']
    ax.plot(x, mech['total'], color=INK, lw=1.2)
    ax.plot(x, mech['allocation'], color=BLUE)
    ax.plot(x, mech['shared_term'], color=RED, ls='--')
    ax.plot(x, mech['mean'], color=GRAY, ls=':')
    zero(ax)
    ax.set(xlim=(0, 1), xticks=[0, .5, 1], xlabel='$x$',
           ylabel=r'$H_\chi$', ylim=(-.13, .19), yticks=[-.1, 0, .1])
    for xx, yy, label, col in [
        (.07, .155, 'Allocation', BLUE), (.53, .065, 'Total', INK),
        (.06, -.064, '$g$', GRAY), (.08, -.116, 'Shared contrast', RED),
    ]:
        ax.text(xx, yy, label, color=col, fontsize=7)


def phase_panel(ax, phase):
    ms, eta, reg = phase['m'], phase['eta'], phase['regime']
    strength = eta[:, None] * (ms[None, :] - 2) / ms[None, :]
    expected = np.where(strength > .25, 3, np.where(strength > .16, 4, 0))
    assert np.array_equal(ms, np.arange(2, 13))
    assert np.array_equal(reg, expected)
    ax.pcolormesh(ms, eta, reg, cmap=ListedColormap(FILLS), vmin=0,
                  vmax=4, shading='nearest', rasterized=False)
    ax.axhline(.6, color=GRAY, lw=.65, ls='--', zorder=3)
    ax.plot([2, 3, 4], [.6, .6, .6], ls='none', marker='o',
            markersize=3, color=INK, zorder=4)
    ax.text(12.1, .63, r'$\eta=0.6$', ha='right', va='bottom',
            fontsize=7, color=INK)
    labels = []
    for xx, yy, label in [(8, .84, 'D + C'), (8.6, .267, 'D + I'), (8, .095, 'D')]:
        labels.append(ax.text(xx, yy, label, ha='center', va='center', fontsize=8))
    ax.set(xlabel='$m$', ylabel=r'$\eta$', xlim=(1.5, 12.5), ylim=(0, 1),
           xticks=ms, yticks=[0, .5, 1])
    return labels


def finite_panel(ax, scan):
    beta, sigma = scan['beta'], scan['sigma']
    assert scan['drift_cp'].shape == (len(sigma), len(beta))
    assert scan['drift_ss'].shape == (len(sigma), len(beta))
    b, s = scan['boundary_beta'], scan['boundary_sigma']
    assert np.all(np.diff(b) >= -1e-10)
    ax.set_facecolor(FILLS[0])
    ax.fill_betweenx(s, beta[0], np.clip(b, beta[0], beta[-1]),
                     color=FILLS[1], lw=0, zorder=1)
    ax.plot(b, s, color=INK, lw=1.05, zorder=2)
    ax.text(.82, 1.65, r'CP $+$ / SS $-$', ha='center', fontsize=7.5, color=INK)
    ax.text(2.75, .52, r'CP $-$ / SS $-$', ha='center', fontsize=7.5, color=INK)
    ax.plot([1], [1], marker='o', markersize=3.2, color=INK, zorder=3)
    ax.set(xlabel=r'$\beta$', ylabel=r'$\sigma$',
           xlim=(beta[0], beta[-1]), ylim=(sigma[0], sigma[-1]),
           xticks=[0, 2, 4], yticks=[0, 1, 2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', choices=['inset', 'five'], default='five')
    args = parser.parse_args()
    scan_path = HERE / 'finite_strength_scan.npz'
    if not scan_path.exists():
        raise FileNotFoundError('Await verified scan: ' + str(scan_path))
    scan = np.load(scan_path)
    kernel = read('figure1_full_kernels.csv')
    mech = read('figure2_mechanism.csv')
    phase_path = ROOT / 'supplement_figures/data/competition_regimes.npz'
    phase = np.load(phase_path)

    if args.layout == 'inset':
        fig, axs = plt.subplots(2, 2, figsize=(17.8 / 2.54, 10.3 / 2.54))
        fig.subplots_adjust(left=.08, right=.965, bottom=.105, top=.93,
                            wspace=.40, hspace=.43)
        a, b, c, d = axs.flat
        kernel_panel(a, kernel, 3)
        # The inset shares the exact G normalization and the same vertical range.
        # Its x scale remains [0,1]; no magnification creates apparent differences.
        inset = a.inset_axes([.61, .66, .35, .30])
        kernel_panel(inset, kernel, 2, inset=True)
        # Separate the m=3 label from the m=2 inset.
        a.texts[0].set_position((.08, .92))
        a.texts[0].set_ha('left')
        finite_panel(b, scan)
        mechanism_panel(c, mech)
        region_labels = phase_panel(d, phase)
        for ax, letter in zip([a, b, c, d], 'ABCD'):
            panel(ax, letter)
    else:
        fig = plt.figure(figsize=(17.8 / 2.54, 10.8 / 2.54))
        gs = fig.add_gridspec(2, 6, left=.08, right=.965, bottom=.105, top=.93,
                              wspace=1.30, hspace=.47)
        a, b = fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])
        c, d, e = [fig.add_subplot(gs[1, i:i + 2]) for i in [0, 2, 4]]
        kernel_panel(a, kernel, 2)
        kernel_panel(b, kernel, 3)
        mechanism_panel(c, mech)
        region_labels = phase_panel(d, phase)
        d.set_xticks([2, 4, 6, 8, 10, 12])
        d.set_xticks([3, 5, 7, 9, 11], minor=True)
        finite_panel(e, scan)
        e.texts[0].set_fontsize(7)
        e.texts[0].set_position((.95, 1.65))
        e.texts[1].set_fontsize(7)
        e.texts[1].set_position((2.70, .45))
        for ax, letter in zip([a, b, c, d, e], 'ABCDE'):
            panel(ax, letter)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    annotation_bounds = {}
    for name, axis in [('C', c), ('D', d)] + ([('E', e)] if args.layout == 'five' else []):
        annotation_bounds[name] = []
        label_boxes = []
        for txt in axis.texts:
            if txt.get_text() == name:
                continue  # Panel letters intentionally sit above/outside the axes.
            bb = txt.get_window_extent(renderer).transformed(axis.transAxes.inverted())
            assert 0 < bb.x0 < bb.x1 < 1 and 0 < bb.y0 < bb.y1 < 1, (name, txt.get_text(), bb)
            for previous in label_boxes:
                assert not bb.overlaps(previous), (name, 'Annotation overlap')
            label_boxes.append(bb)
            annotation_bounds[name].append({'label': txt.get_text(), 'axes_bbox': list(bb.extents)})
    label_bounds = []
    for txt in region_labels:
        bb = txt.get_window_extent(renderer).transformed(d.transData.inverted())
        assert 1.5 < bb.x0 < bb.x1 < 12.5 and 0 < bb.y0 < bb.y1 < 1
        mi = np.arange(max(2, int(np.floor(bb.x0 + .5))),
                       min(12, int(np.floor(bb.x1 + .5))) + 1)
        desired = {'D': 0, 'D + I': 4, 'D + C': 3}[txt.get_text()]
        for y in [bb.y0, bb.y1]:
            value = y * (mi - 2) / mi
            actual = np.where(value > .25, 3, np.where(value > .16, 4, 0))
            assert np.all(actual == desired), 'Phase label touches a boundary'
        label_bounds.append({'label': txt.get_text(), 'bbox_data': list(bb.extents)})

    prefix = HERE / ('Figure2_step3_preview_inset' if args.layout == 'inset'
                     else 'Figure2_step3_preview')
    for extension in ['pdf', 'svg', 'png']:
        fig.savefig(prefix.with_suffix('.' + extension), dpi=600)
    fig.savefig(HERE / (prefix.name + '_view.png'), dpi=180)
    plt.close(fig)
    with fitz.open(prefix.with_suffix('.pdf')) as doc:
        page = doc[0]
        assert not page.get_images(), 'Figure must remain all vector'
        page.get_pixmap(matrix=fitz.Matrix(2, 2)).save(HERE / (prefix.name + '_render.png'))
        metadata = {
            'layout': args.layout, 'all_vector': True,
            'size_cm': [round(v * 2.54 / 72, 3) for v in [page.rect.width, page.rect.height]],
            'phase_source_sha256': hashlib.sha256(phase_path.read_bytes()).hexdigest(),
            'scan_source_sha256': hashlib.sha256(scan_path.read_bytes()).hexdigest(),
            'phase_label_bounds': label_bounds,
            'annotation_bounds': annotation_bounds,
            'minimum_base_text_size_pt': min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()),
            'official_figure_overwritten': False,
        }
    (HERE / (prefix.name + '_checks.json')).write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
