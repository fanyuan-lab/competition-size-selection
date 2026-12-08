"""Rebuild S2--S6 from unchanged archived arrays.

Only notation is updated: nonlinear exponent h -> p, full normalized kernel
H_s -> G_3, and the reference intensity s -> beta=sigma^2. No simulations,
quadrature, continuation, or source-array edits are performed.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT/'supplement_figures/data'
BLUE, RED, GRAY, INK = '#2F6BCE', '#D64A4A', '#858585', '#384352'
SEQ = LinearSegmentedColormap.from_list('blue', ['#EFF4FA', BLUE])
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
    'axes.linewidth':.6,'lines.linewidth':1.1,'xtick.labelsize':7,
    'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'savefig.facecolor':'white'})
INPUTS, CHECKS = {}, {}


def register(name):
    path = DATA/name
    INPUTS[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def load(name):
    return np.genfromtxt(register(name), delimiter=',', names=True)


def panel(ax, text, offset=-.16):
    ax.text(offset,1.035,text,transform=ax.transAxes,weight='bold',fontsize=9,va='bottom')


def legend(ax, **kwargs):
    ax.legend(frameon=False,handlelength=2,borderpad=.1,**kwargs)


def zero(ax):
    ax.axhline(0,color='.7',lw=.6,zorder=0)


def subplots(rows=1, cols=2, height_inches=None):
    fig, axs = plt.subplots(rows,cols,figsize=(17.8/2.54,height_inches or 2.35*rows),squeeze=False)
    fig.subplots_adjust(left=.08,right=.975,bottom=.19 if rows==1 else .11,
                        top=.90,wspace=.38,hspace=.42)
    return fig,axs


def save(fig, number, details):
    fig.canvas.draw()
    stem = HERE/f'FigureS{number}_step6_preview'
    for ext in ['pdf','svg','png']:
        fig.savefig(stem.with_suffix('.'+ext),dpi=600 if ext=='png' else 300)
    fig.savefig(HERE/f'FigureS{number}_step6_preview_view.png',dpi=180)
    plt.close(fig)
    with fitz.open(stem.with_suffix('.pdf')) as doc:
        page=doc[0]
        page.get_pixmap(matrix=fitz.Matrix(2,2)).save(HERE/f'FigureS{number}_step6_preview_render.png')
        assert not page.get_images()
        outside=[]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    if not page.rect.contains(fitz.Rect(span['bbox'])):
                        outside.append(span['text'])
        assert not outside, (number,outside)
        CHECKS[f'FigureS{number}'] = dict(size_cm=[round(x*2.54/72,3) for x in
            [page.rect.width,page.rect.height]],raster_images=0,text_outside_page=outside,
            official_file_overwritten=False,**details)


def edges(values):
    return np.r_[values[0]-(values[1]-values[0])/2,
                 (values[:-1]+values[1:])/2,
                 values[-1]+(values[-1]-values[-2])/2]


def main():
    # S2: original four panels; archived field/file names retain h provenance.
    fig,axs=subplots(2,2,4.6)
    basin=np.load(register('nonlinear_basin.npz'))
    pp,initial,dest=basin['h'],basin['x0'],basin['destination']
    ex,ey=edges(pp),edges(initial)
    norm=Normalize(.5,1)
    ax=axs[0,0]
    ax.set_facecolor('#EEEEEE')
    polygons=[];colors=[];represented=0
    for col in range(len(pp)):
        row=0
        while row<len(initial):
            if np.isnan(dest[row,col]):
                row+=1
                continue
            value=dest[row,col];stop=row+1
            while stop<len(initial) and dest[stop,col]==value:
                stop+=1
            polygons.append([(ex[col],ey[row]),(ex[col+1],ey[row]),
                             (ex[col+1],ey[stop]),(ex[col],ey[stop])])
            colors.append(SEQ(norm(value)));represented+=stop-row
            row=stop
    assert represented==np.isfinite(dest).sum()
    ax.add_collection(PolyCollection(polygons,facecolors=colors,edgecolors=colors,
                                     linewidths=.3,antialiased=False))
    ax.set(xlabel='$p$',ylabel='$x_0$',xlim=(ex[0],ex[-1]),ylim=(ey[0],ey[-1]))
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=SEQ),ax=ax,fraction=.04,pad=.03,ticks=[.5,1])
    cb.set_label(r'$x_{\rm dest}$');cb.outline.set_visible(False);cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    ax.text(2.3,.5,'D');panel(ax,'A')
    ax=axs[0,1]
    for exponent,col in [(.5,GRAY),(1,BLUE),(2,RED)]:
        dat=load(f'nonlinear_h{exponent:g}.csv')
        ax.plot(dat['x'],dat['weak'],color=col,ls='--',label=f'$p={exponent:g}$')
        ax.plot(dat['x'],dat['full'],color=col)
    zero(ax);ax.set(xlabel='$x$',ylabel=r'$H_\chi$',xlim=(0,1))
    legend(ax,loc='lower right');panel(ax,'B')
    for ax,eta,label in zip(axs[1],[.6,1],['C','D']):
        for delta,col in [(-.1,GRAY),(0,BLUE),(.1,RED)]:
            dat=load(f'variance_eta{eta:g}_delta{delta:g}.csv')
            ax.plot(dat['x'],dat['weak'],color=col,ls='--',label=fr'$\delta={delta:g}$')
            ax.plot(dat['x'],dat['full'],color=col)
        zero(ax);ax.set(xlabel='$x$',ylabel=r'$H_\chi$',xlim=(0,1))
        legend(ax,loc='lower center');ax.text(.05,.9,fr'$\eta={eta:g}$',transform=ax.transAxes);panel(ax,label)
    save(fig,2,dict(notation_changes=['nonlinear exponent h -> p','weak reference H -> H_chi'],
                   numeric_data_changed=False,basin_source_shape=list(dest.shape),
                   basin_nonmissing_cells=int(represented),vector_color_runs=len(polygons)))

    # S3: identical means and uncertainty bands; only normalized-kernel notation changes.
    dat=load('mapping_noise.csv');xx=dat['x']
    # Exact original weak reference at m=3, kappa=.2, omega=eta=v=chi=1, c=.04.
    weak=-.04+xx/3*((1-.2)-(1+.2**2-2*.2)*xx)
    fig,axs=subplots()
    specs=[(axs[0,0],['exp','softplus','bounded'],['Exp.','Softplus','Bounded'],'A'),
           (axs[0,1],['exp','student','mixture'],['Gaussian',r'$t_7$','Mixture'],'B')]
    for ax,keys,names,label in specs:
        for key,col,ls,name in zip(keys,[BLUE,RED,GRAY],['-','--','-.'],names):
            avg,se=dat[key],dat[key+'_se']
            ax.plot(xx,avg,color=col,ls=ls,label=name)
            ax.fill_between(xx,avg-1.96*se,avg+1.96*se,color=col,alpha=.12,lw=0)
        ax.plot(xx,weak,color=INK,ls=':',label='Weak');zero(ax)
        ax.set(xlabel='$x$',ylabel='$G_3$',xlim=(0,1));legend(ax,loc='lower center',ncol=2);panel(ax,label)
    save(fig,3,dict(notation_changes=['H_s -> G_3'],numeric_data_changed=False,
                   weak_reference='Same analytical formula and parameter values as compute_and_draw.py',
                   reference_ray='beta=sigma^2=0.01'))

    # S4: retain the six source-data panels while naming the actual environments.
    traj=load('cross_game_trajectories.csv')
    fig,axs=subplots(2,3,4.45)
    counts=[]
    for row,tend in [(0,700),(1,900)]:
        for col,title in enumerate(['Independent','Strategy-shared','Common/private']):
            ax=axs[row,col]
            for initial in [.05,.5,.95]:
                sub=traj[(traj['game']==row)&(traj['environment']==col)&
                         np.isclose(traj['x0'],initial,rtol=0,atol=1e-12)]
                assert len(sub)==601
                assert np.all(np.diff(sub['tau'])>0)
                assert sub['tau'][0]==0 and sub['tau'][-1]==tend
                assert abs(sub['x'][0]-initial)<1e-12
                ax.plot(sub['tau'],sub['x'],color=BLUE,lw=.9)
                counts.append(len(sub))
            ax.set(xlabel=r'$\tau$',ylabel='$x$',ylim=(0,1),yticks=[0,.5,1],
                   xticks=[0,tend/2,tend])
            panel(ax,'ABCDEF'[row*3+col])
            if row==0:
                ax.set_title(title,fontsize=8,pad=15)
    save(fig,4,dict(notation_changes=['Full synchrony -> Strategy-shared',
                                    'Partial synchrony -> Common/private'],
                   numeric_data_changed=False,source_trajectory_count=len(counts),
                   samples_per_trajectory=601))

    # S5: retain the current three-panel editorial selection (not old four-panel S5).
    fig,axes=plt.subplots(1,3,figsize=(17.8/2.54,2.5))
    fig.subplots_adjust(left=.075,right=.985,bottom=.20,top=.89,wspace=.43)
    for ax,name,label,letter in zip(axes[:2],['omega_witness.csv','eta_witness.csv'],
                                  [r'$\omega$',r'$\eta$'],['A','B']):
        dat=load(name);xx=dat[dat.dtype.names[0]]
        ax.plot(xx,dat['unstable'],color=RED,ls='--',label='Unstable')
        ax.plot(xx,dat['stable'],color=BLUE,label='Stable')
        for state,stable in [(0,dat['H0']<0),(1,dat['H1']>0)]:
            ax.plot(xx,np.where(stable,state,np.nan),color=BLUE)
            ax.plot(xx,np.where(~stable,state,np.nan),color=RED,ls='--')
        ax.set(xlim=(0,1),ylim=(-.03,1.03),xlabel=label,ylabel='$x^*$',xticks=[0,.5,1])
        legend(ax,loc='lower left',bbox_to_anchor=(.02,.09));panel(ax,letter,-.21)
    ax=axes[2];dat=load('branches_0.01.csv');xx=dat['kappa']
    ax.plot(xx,dat['unstable'],color=RED,ls='--',label='Unstable')
    ax.plot(xx,dat['stable'],color=BLUE,label='Stable')
    ax.plot(xx,np.zeros_like(xx),color=BLUE)
    ax.plot(xx,np.where(dat['H1']>0,1,np.nan),color=BLUE)
    ax.plot(xx,np.where(dat['H1']<0,1,np.nan),color=RED,ls='--')
    ax.set(xlim=(0,.65),ylim=(-.03,1.03),xlabel=r'$\kappa$',ylabel='$x^*$',xticks=[0,.3,.6])
    ax.text(.06,.50,r'$\beta=\sigma^2=0.01$',transform=ax.transAxes)
    legend(ax,loc='lower left',bbox_to_anchor=(.02,.09));panel(ax,'C',-.21)
    save(fig,5,dict(notation_changes=['s=0.01 -> beta=sigma^2=0.01'],numeric_data_changed=False,
                   editorial_layout='Retained current three panels'))

    # S6: the original curves and first-passage factorization, exponent p only.
    fig,axs=subplots(1,3,2.5);ax=axs[0,0]
    for n,col,ls in [(20,GRAY,':'),(100,BLUE,'-'),(400,RED,'--')]:
        dat=load(f'nonlinear_response_N{n}.csv')
        ax.plot(dat['h'],dat['domega_RC']*1000,color=col,ls=ls,label=f'$N={n}$')
    zero(ax);ax.set(xlabel='$p$',ylabel=r'$10^3\partial_\omega R_C$');legend(ax,loc='lower right');panel(ax,'A')
    fp=load('first_passage.csv')
    for target,col,ls in [(1500,GRAY,':'),(3000,BLUE,'-'),(6000,RED,'--')]:
        sub=fp[fp['K']==target]
        axs[0,1].plot(sub['omega'],1e4*sub['p_est'],color=col,ls=ls,label=f'$K={target}$')
        axs[0,2].plot(sub['omega'],sub['phi_K'],color=col,ls=ls,label=f'$K={target}$')
    for ax,ylabel,label in [(axs[0,1],r'$10^4p_{\rm est}$','B'),(axs[0,2],r'$\phi_K$','C')]:
        ax.set(xlabel=r'$\omega$',ylabel=ylabel,xlim=(0,1))
        legend(ax,loc='center right',**({'bbox_to_anchor':(1,.67)} if label=='C' else {}))
        panel(ax,label)
    residual=float(np.max(abs(fp['p_est']*fp['phi_K']-fp['rho_C'])))
    save(fig,6,dict(notation_changes=['nonlinear exponent h -> p'],numeric_data_changed=False,
                   first_passage_factorization_max_residual=residual))

    assert all(hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest for name,digest in INPUTS.items())
    CHECKS['inputs_sha256']=INPUTS
    CHECKS['all_inputs_unchanged']=True
    CHECKS['plot_builder_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE/'redraw_checks.json').write_text(json.dumps(CHECKS,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in CHECKS.items() if k!='inputs_sha256'},indent=2))


if __name__=='__main__':
    main()
