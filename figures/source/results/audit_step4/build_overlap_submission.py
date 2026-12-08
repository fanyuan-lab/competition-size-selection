"""Render the recomputed fixation figure and its population-size supplement."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.collections import PolyCollection
from matplotlib.cm import ScalarMappable
import fitz

HERE=Path(__file__).resolve().parent; DATA=HERE.parent/'data'
BLUE='#2F6BCE';RED='#D64A4A';GRAY='#858585';INK='#28313B'
DEST=LinearSegmentedColormap.from_list('destination',['#DCEAF3',BLUE])
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
 'axes.linewidth':.6,'lines.linewidth':1.1,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
 'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,
 'savefig.facecolor':'white'})

def data(name,archived=False):return np.genfromtxt((DATA if archived else HERE)/name,delimiter=',',names=True)
def panel(ax,label):ax.text(-.17,1.035,label.lower(),transform=ax.transAxes,fontsize=8,fontweight='bold',va='bottom',color=INK)
def zero(ax):ax.axhline(0,color='#ABB2B9',lw=.7,zorder=0)
def legend(ax,**kw):return ax.legend(frameon=False,handlelength=2.3,borderpad=.15,**kw)
def unit(ax):ax.set_xlim(0,1);ax.set_xticks([0,.5,1])

def save(fig,prefix):
    fig.canvas.draw(); renderer=fig.canvas.get_renderer();outside=[]
    axes=list(fig.axes)
    for ax in axes:
        axes.extend(child for child in ax.child_axes if child not in axes)
    for ax in axes:
        for text in [*ax.texts,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
            if not text.get_visible() or not text.get_text():continue
            bb=text.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width+1 or bb.y1 > fig.bbox.height+1: outside.append(text.get_text())
    for ext in ['pdf','svg','png']:fig.savefig(HERE/f'{prefix}.{ext}',dpi=600 if ext=='png' else 300)
    fig.savefig(HERE/f'{prefix}_view.png',dpi=180);plt.close(fig)
    doc=fitz.open(HERE/f'{prefix}.pdf');page=doc[0]
    page.get_pixmap(matrix=fitz.Matrix(2,2)).save(HERE/f'{prefix}_render.png')
    check={'size_cm':[round(v*2.54/72,3) for v in [page.rect.width,page.rect.height]],
        'raster_images':len(page.get_images()),'outside_page_labels':outside,
        'pdf_text_spans':sum(len(l['spans']) for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'])}
    assert not outside and not check['raster_images'],check
    (HERE/f'{prefix}_checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    return check

def main():
    results=np.load(HERE/'fixation_results.npz'); intensity=data('intensity_response.csv'); pop=data('population_size_response.csv')
    fig,axs=plt.subplots(2,2,figsize=(17.8/2.54,10.7/2.54))
    fig.subplots_adjust(left=.08,right=.965,bottom=.123,top=.90,wspace=.40,hspace=.43)
    a,b,c,d=axs.flat
    basins=data('figure4_basins.csv',True);oo=basins['omega'];norm=Normalize(.75,1)
    # Native vector shading linearly joins the archived destination samples.
    # Unlike adjacent flat polygons, it has no PDF viewer seams or raster image.
    a.pcolormesh(oo,[0,1],np.tile(basins['destination'],(2,1)),
        shading='gouraud',cmap=DEST,norm=norm,rasterized=False)
    a.fill_between(oo,0,basins['threshold'],color='#EEEEEE',linewidth=0)
    a.plot(oo,basins['threshold'],color=INK,lw=1)
    a.text(.70,.065,'D',ha='center',fontsize=7.5);a.text(.77,.245,r'$x_-$',fontsize=8)
    a.set(ylabel='$x_0$',xlabel=r'$\omega$',ylim=(0,1),yticks=[0,.5,1]);unit(a);panel(a,'A')
    # A separate header keeps the scale away from the basin map and its y ticks.
    cax=a.inset_axes([.48,1.085,.48,.055])
    cax.pcolormesh([.75,1],[0,1],np.array([[.75,1],[.75,1]]),
        shading='gouraud',cmap=DEST,norm=norm,rasterized=False)
    cax.set(xlim=(.75,1),ylim=(0,1),xticks=[.75,1],yticks=[])
    cax.set_xticklabels(['0.75','1'])
    cax.xaxis.set_ticks_position('top')
    cax.tick_params(labelsize=7,length=2,pad=2,width=.6)
    for spine in cax.spines.values():spine.set_visible(False)
    a.text(.425,1.1125,r'$x_{\rm dest}$',transform=a.transAxes,
        fontsize=8,ha='right',va='center')
    for o,col,ls in [(.5,RED,'--'),(1,BLUE,'-')]:
        b.plot(results['base_x'],results[f'base_phi_{o:g}']-results['base_phi_0'],color=col,ls=ls,label=fr'$\omega={o:g}$')
    zero(b);unit(b);b.set(xlabel='$x_0$',ylabel=r'$\Delta\phi$',ylim=(-.015,.082),yticks=[0,.04,.08]);legend(b,loc='upper left');panel(b,'B')
    for field,col,ls,label in [('full_015',BLUE,'-','Full chain'),('cumulative_015',INK,'-.','Cumulative bias'),('linear_015',RED,'--','Linear response')]:
        c.semilogx(intensity['beta'],1000*intensity[field],color=col,ls=ls,label=label)
    zero(c);c.set(xlabel=r'$\beta=\sigma^2$',ylabel=r'$10^3\Delta\phi$',xlim=(1e-5,.01),xticks=[1e-5,1e-4,1e-3,.01],ylim=(-10.8,4),yticks=[-10,-5,0])
    c.text(.04,.84,r'$x_0=0.15$',transform=c.transAxes,fontsize=8);legend(c,loc='lower left');panel(c,'C')
    sel=pop['N']<=10000
    d.plot(pop['N'][sel],1000*pop['full_015'][sel],color=BLUE)
    zero(d);d.set(xlabel='$N$',ylabel=r'$10^3\Delta\phi$',xlim=(0,10000),ylim=(-10.5,1.5),xticks=[0,5000,10000],yticks=[-10,-5,0]);panel(d,'D')
    d.text(.04,.72,r'$x_0=0.15$',transform=d.transAxes,fontsize=8)
    # The positive small-N response is resolved instead of hidden on the full-N axis.
    zoom=d.inset_axes([.54,.50,.43,.42]); sel=pop['N']<=3500
    zoom.plot(pop['N'][sel],1000*pop['full_015'][sel],color=BLUE,lw=.9)
    zero(zoom);zoom.set(xlim=(0,3500),ylim=(-.37,.30),xticks=[1000,3000],yticks=[-.2,0,.2])
    zoom.tick_params(labelsize=7,length=2,pad=1);zoom.set_ylabel('',fontsize=7)
    check=save(fig,'Figure5_step4_preview')
    # Additional coverage keeps fixed proportions distinct from fixed counts.
    grid=data('population_intensity_grid.csv');Ns=np.unique(grid['N']);Bs=np.unique(grid['beta'])
    Z=grid['delta_015'].reshape(len(Bs),len(Ns))
    fig,axs=plt.subplots(1,3,figsize=(17.8/2.54,6.1/2.54));fig.subplots_adjust(left=.105,right=.985,bottom=.245,top=.91,wspace=.49)
    a,b,c=axs
    a.contourf(Ns,Bs,Z,levels=[-1,0,1],colors=['#F6DCDD','#DCEAF7'],antialiased=False)
    a.contour(Ns,Bs,Z,levels=[0],colors=[INK],linewidths=.7)
    a.set(xscale='log',yscale='log',xlabel='$N$',ylabel=r'$\beta=\sigma^2$',xlim=(200,20000),ylim=(.0001,.02),xticks=[1000,10000],yticks=[.0001,.001,.01])
    a.text(.10,.68,r'$\Delta\phi>0$',transform=a.transAxes,fontsize=8);a.text(.67,.91,r'$\Delta\phi<0$',transform=a.transAxes,fontsize=8)
    a.text(.10,.10,r'$x_0=0.15$',transform=a.transAxes,fontsize=8);panel(a,'A')
    colors=[GRAY,BLUE,RED];indices=[int(np.flatnonzero(np.isclose(Bs,beta,rtol=0,atol=1e-12))[0]) for beta in [.001,.01,.02]]
    for idx,col,ls in zip(indices,colors,[':','-','--']):
        block=grid[idx*len(Ns):(idx+1)*len(Ns)]
        b.plot(Ns/1000,block['delta_060'],color=col,ls=ls,label=fr'$\beta={Bs[idx]:.3g}$')
    zero(b);b.set(xlabel=r'$N/10^3$',ylabel=r'$\Delta\phi$',xlim=(0,20),ylim=(-.002,.105),xticks=[0,10,20],yticks=[0,.03,.06,.09])
    b.text(.04,.88,r'$x_0=0.60$',transform=b.transAxes,fontsize=8);legend(b,loc='upper right',fontsize=7);panel(b,'B')
    for count,col,ls in [(10,BLUE,'-'),(100,RED,'--')]:
        c.plot(pop['N']/1000,1000*pop[f'full_j{count}'],color=col,ls=ls,label=f'$j={count}$')
    zero(c);c.set(xlabel=r'$N/10^3$',ylabel=r'$10^3\Delta\phi$',xlim=(0,20),xticks=[0,10,20],yticks=[-1,0,1])
    legend(c,loc='upper right');panel(c,'C')
    check_si=save(fig,'Population_range_SI_preview')
    print(json.dumps({'main':check,'SI':check_si},indent=2))

if __name__=='__main__':main()
