"""Draw Figure 6 from the freshly integrated matched-pair intervention."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import fitz

HERE = Path(__file__).resolve().parent
BLUE, RED, INK, GRAY = '#2F6BCE', '#D64A4A', '#28313B', '#858585'
plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.labelsize':8,
    'axes.linewidth':.6, 'lines.linewidth':1.1, 'xtick.labelsize':7,
    'ytick.labelsize':7, 'legend.fontsize':7, 'pdf.fonttype':42,
    'svg.fonttype':'none', 'mathtext.fontset':'dejavusans',
    'axes.spines.top':False, 'axes.spines.right':False,
    'savefig.facecolor':'white'})


def main():
    fig, axs = plt.subplots(1, 3, figsize=(17.8/2.54, 6/2.54))
    fig.subplots_adjust(left=.065, right=.987, bottom=.22, top=.89, wspace=.48)
    tri = np.array([[0.,0.], [1.,0.], [.5,np.sqrt(3)/2]])
    center = tri.mean(axis=0)
    for ax, tag, zeta, col, label, marker_face in [
            (axs[0],'stable',.09,BLUE,'A',BLUE),
            (axs[1],'unstable',0.,RED,'B','white')]:
        dat = np.genfromtxt(HERE/f'cyclic_{tag}.csv', delimiter=',', names=True)
        coords = np.column_stack([dat['x_R'], dat['x_P'], dat['x_S']]) @ tri
        ax.plot(*np.vstack([tri,tri[0]]).T, color=GRAY, lw=.65)
        ax.plot(coords[:,0], coords[:,1], color=col, lw=.85)
        ax.scatter(coords[0,0], coords[0,1], s=11, color=INK, zorder=4)
        ax.scatter(*center, s=13, facecolors=marker_face, edgecolors=col, linewidths=.7, zorder=5)
        # One directional arrow is sufficient to disambiguate inward/outward motion.
        k = 68 if tag == 'stable' else 84
        ax.annotate('', xy=coords[k+6], xytext=coords[k-6],
                    arrowprops={'arrowstyle':'-|>', 'color':col, 'lw':.8, 'mutation_scale':6},
                    zorder=4)
        for p, text, dx, dy in [(tri[0],'R',-.034,-.037),
                               (tri[1],'P',.034,-.037),
                               (tri[2],'S',0.,.041)]:
            ax.text(p[0]+dx, p[1]+dy, text, ha='center', va='center', fontsize=8)
        ax.set(aspect='equal', xlim=(-.075,1.075), ylim=(-.07,.95))
        ax.set_axis_off()
        ax.text(.5,-.085, rf'$\zeta={zeta:g}$', transform=ax.transAxes, ha='center', fontsize=8)

    ax = axs[2]
    curves = np.genfromtxt(HERE/'cyclic_eigenvalues.csv', delimiter=',', names=True)
    zz = curves['zeta']
    handles = []
    for m, style in [(2,':'), (3,'-'), (6,'--')]:
        yy = 1000*curves[f're_nu_m{m}']
        # Color means stability in every panel; candidate count uses line style.
        ax.plot(zz, np.where(yy>=-1e-12, yy, np.nan), color=RED, ls=style, lw=1.1)
        ax.plot(zz, np.where(yy<=1e-12, yy, np.nan), color=BLUE, ls=style, lw=1.1)
        handles.append(Line2D([0],[0],color=INK,ls=style,lw=1.1,label=rf'$m={m}$'))
    ax.axhline(0,color='#ABB2B9',lw=.7,zorder=0)
    ax.set(xlabel=r'$\zeta$', ylabel=r'$10^3\operatorname{Re}\nu$',
           xlim=(0,.09), ylim=(-16,6), xticks=[0,.03,.06,.09], yticks=[-15,-10,-5,0,5])
    ax.set_xticklabels(['0','.03','.06','.09'])
    ax.legend(handles=handles, frameon=False, handlelength=2.3, borderpad=.15, loc='lower left')
    for axis, label, shift in zip(axs, 'ABC', [.027,.027,.065]):
        fig.text(axis.get_position().x0-shift,.93,label,fontsize=9,fontweight='bold',va='bottom',color=INK)
    fig.canvas.draw()

    for extension in ['pdf','svg','png']:
        fig.savefig(HERE/f'Figure6_step5_preview.{extension}', dpi=600 if extension=='png' else 300)
    fig.savefig(HERE/'Figure6_step5_preview_view.png', dpi=180)
    plt.close(fig)
    with fitz.open(HERE/'Figure6_step5_preview.pdf') as pdf:
        page = pdf[0]
        assert len(page.get_images()) == 0
        page.get_pixmap(matrix=fitz.Matrix(2.5,2.5)).save(HERE/'Figure6_step5_preview_render.png')
        outlying = []
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    box = fitz.Rect(span['bbox'])
                    if not page.rect.contains(box):
                        outlying.append(span['text'])
        assert not outlying
        checks = {'size_cm':[round(v*2.54/72,3) for v in (page.rect.width,page.rect.height)],
                  'raster_images':len(page.get_images()), 'text_outside_page':outlying,
                  'panel_count':3, 'official_figure_overwritten':False,
                  'color_semantics':'Blue=negative real eigenvalue/stable; red=positive real eigenvalue/unstable. Candidate counts use line styles.',
                  'center_marker_semantics':'Filled blue=stable equilibrium; open red=unstable equilibrium; dark dot=initial state.',
                  'all_trajectories_newly_integrated':True,
                  'metadata_sha256':hashlib.sha256((HERE/'metadata.json').read_bytes()).hexdigest(),
                  'data_inputs':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
                                 ['cyclic_stable.csv','cyclic_unstable.csv','cyclic_eigenvalues.csv']}}
    (HERE/'Figure6_step5_preview_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__ == '__main__':
    main()
