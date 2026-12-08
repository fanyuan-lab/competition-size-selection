"""Rebuild the current supplementary figures from bundled source arrays.

S1, S2, S3, S4, S5, S6 and S7 are drawn from archived arrays. S9 uses the new
population-size calculations. S8 retains its approved vector assets.
No integration or simulation is repeated by this figure-only entry point.
"""
from pathlib import Path
import argparse, shutil, subprocess, sys
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--figures',type=int,nargs='+',default=list(range(1,10)),choices=list(range(1,10)))
selected=set(parser.parse_args().figures)
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'supplement_figures'; Q=ROOT/'figures/source/results'
if 1 in selected:
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
        'axes.linewidth':.6,'lines.linewidth':1.1,'xtick.labelsize':7,'ytick.labelsize':7,
        'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.5/2.54,5.2/2.54))
    fig.subplots_adjust(left=.18,right=.965,bottom=.23,top=.95)
    for m,col,ls in [(2,'#858585',':'),(3,'#2F6BCE','-'),(4,'#D64A4A','--')]:
        d=np.genfromtxt(F/f'data/competition_m{m}.csv',delimiter=',',names=True)
        ax.plot(d['x'],d['H'],color=col,ls=ls,label=f'$m={m}$')
    ax.axhline(0,color='.7',lw=.6,zorder=0)
    ax.set(xlabel='$x$',ylabel=r'$H_\chi$',xlim=(0,1),ylim=(-.045,.06),xticks=[0,.5,1],yticks=[-.04,0,.04])
    ax.legend(frameon=False,handlelength=1.6,borderpad=.1,loc='upper left',ncol=3,columnspacing=.8)
    for ext in ['pdf','svg','png']:
        fig.savefig(F/f'FigureS1.{ext}',dpi=600 if ext=='png' else 300)
    fig.savefig(F/'FigureS1_preview.png',dpi=170)
    plt.close(fig)
if selected & {2,3,4,5,6}:
    folder=Q/'audit_step6'
    subprocess.run([sys.executable,str(folder/'redraw_supplement_labels.py')],check=True)
    for n in sorted(selected & {2,3,4,5,6}):
        stem=f'FigureS{n}_step6_preview'
        for ext in ['pdf','svg','png']:
            shutil.copy2(folder/f'{stem}.{ext}',F/f'FigureS{n}.{ext}')
        shutil.copy2(folder/f'{stem}_view.png',F/f'FigureS{n}_preview.png')
if selected & {7,9}:
    folder=ROOT/'source/supplement_unified'
    subprocess.run([sys.executable,str(folder/'build_si_figures.py')],check=True)
    for n in sorted(selected & {7,9}):
        for ext in ['pdf','svg','png']:
            shutil.copy2(folder/f'assets/FigureS{n}.{ext}',F/f'FigureS{n}.{ext}')
        preview=folder/f'assets/FigureS{n}_preview.png'
        if n==9:preview=Q/'audit_step4/Population_range_SI_preview_view.png'
        shutil.copy2(preview,F/f'FigureS{n}_preview.png')
for n in selected:
    assert all((F/f'FigureS{n}.{ext}').exists() for ext in ['pdf','svg','png'])
print('Current supplementary assets ready:',','.join(map(str,sorted(selected))))

