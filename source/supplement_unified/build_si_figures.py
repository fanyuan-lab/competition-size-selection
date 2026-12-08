"""Recompose S7 from unchanged arrays; package the independently computed S9.

Outputs stay beside the unified editable source. No scientific arrays are altered.
"""
from pathlib import Path
import shutil, json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'assets';OUT.mkdir(exist_ok=True)
DATA=ROOT/'supplement_figures/data'
BLUE='#2F6BCE';RED='#D64A4A';GRAY='#777777'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
 'axes.linewidth':.6,'lines.linewidth':1.1,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
 'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(17.8/2.54,11.4/2.54))
fig.subplots_adjust(left=.085,right=.90,bottom=.115,top=.94,wspace=.49,hspace=.57)
local=np.genfromtxt(DATA/'local_reversal.csv',delimiter=',',skip_header=1)
signed=LinearSegmentedColormap.from_list('signed',[RED,'#FFFFFF',BLUE])
for ax,j in zip(axs[0],[2,3]):
 im=ax.pcolormesh(np.linspace(.28,.32,7),np.linspace(.038,.042,7),
  local[:,j].reshape(7,7),cmap=signed,norm=TwoSlopeNorm(0,vmin=-.075,vmax=.075),shading='nearest')
 ax.set(xlabel=r'$\kappa$',ylabel='$c$',xticks=[.28,.30,.32],yticks=[.038,.040,.042])
 ax.text(.05,.88,f'$x_0={.15 if j==2 else .60:g}$',transform=ax.transAxes,fontsize=8)
 cb=fig.colorbar(im,ax=ax,fraction=.048,pad=.04,ticks=[-.075,0,.075])
 cb.set_label(r'$\Delta\phi$',labelpad=1);cb.outline.set_visible(False)
 cb.solids.set_rasterized(False)
ax=axs[1,0];d=np.genfromtxt(DATA/'intensity_response.csv',delimiter=',',names=True)
ax.semilogx(d['beta'],d['delta_phi_060'],color=BLUE,label='Full chain')
ax.semilogx(d['beta'],d['linear_060'],color=RED,ls='--',label='Linear')
ax.axhline(0,color='.7',lw=.6,zorder=0)
ax.set(xlabel=r'$\beta=\sigma^2$',ylabel=r'$\Delta\phi$',xticks=[1e-5,1e-3,1e-2])
ax.text(.05,.9,'$x_0=0.6$',transform=ax.transAxes)
ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(.00,.87))
ax=axs[1,1];o=np.genfromtxt(ROOT/'figures/source/results/data/figure4_optima.csv',delimiter=',',names=True)
ax.plot(o['omega'],o['kappa_max_RC'],color=BLUE,label=r'Max. $R_C$')
ax.plot(o['omega'],o['kappa_min_RD'],color=RED,ls='--',label=r'Min. $R_D$')
ax.plot(o['omega'],o['kappa_max_cost'],color=GRAY,ls=':',label='Max. stability ceiling')
ax.set(xlabel=r'$\omega$',ylabel=r'$\kappa^*$',xlim=(0,1),ylim=(-.025,.53),xticks=[0,.5,1],yticks=[0,.25,.5])
ax.legend(frameon=False,loc='upper left',handlelength=2)
for ax,letter in zip(axs.flat,'ABCD'):
 ax.text(-.2,1.035,letter,transform=ax.transAxes,fontweight='bold',fontsize=9,va='bottom')
for ext in ['pdf','svg','png']:
 fig.savefig(OUT/f'FigureS7.{ext}',dpi=450 if ext=='png' else 300)
fig.savefig(OUT/'FigureS7_preview.png',dpi=160)
plt.close(fig)
for ext in ['pdf','svg','png']:
 shutil.copy2(ROOT/f'figures/source/results/audit_step4/Population_range_SI_preview.{ext}',OUT/f'FigureS9.{ext}')
print(json.dumps({'S7':'Four retained panels; original arrays unchanged','S9':'New population-size scope from audit_step4'}))
