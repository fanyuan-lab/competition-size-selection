"""Recompose retained deterministic figures from supplied numerical results.

Only Figures 2--6 are authored here. No simulation or quadrature is run.
The 5/6 options preserve legacy asset numbering. Use reproduce_current.py for
the current five-main-figure manuscript and its supplemental asset mapping.
All PDF and SVG marks are vector; PNG is only the viewing copy.
"""
from pathlib import Path
import json, hashlib, argparse, subprocess, sys, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.collections import PolyCollection
from matplotlib.cm import ScalarMappable
import fitz

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--figures',type=int,nargs='+',default=[2,3,4],choices=[2,3,4,5,6])
SELECTED=set(parser.parse_args().figures)

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'; FIG=HERE.parents[1]; ROOT=FIG.parent
VALID=ROOT/'validation/figures'; VALID.mkdir(parents=True,exist_ok=True)
BLUE='#2F6BCE'; RED='#D64A4A'; INK='#28313B'; GRAY='#858585'
FILLS=['#EEEEEE','#DCEAF7','#F6DCDD','#F3E8C9','#DFE4ED']
CATEGORY=ListedColormap(FILLS)
DEST=LinearSegmentedColormap.from_list('destination',['#DCEAF3',BLUE])
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
 'axes.linewidth':.6,'lines.linewidth':1.1,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
 'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,
 'savefig.facecolor':'white'})
CHECK=json.loads((VALID/'checks.json').read_text(encoding='utf-8')) if (VALID/'checks.json').exists() else {}

def data(name):return np.genfromtxt(DATA/name,delimiter=',',names=True)
def panel(ax,label):ax.text(-.17,1.035,label,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom',color=INK)
def zero(ax):ax.axhline(0,color='#ABB2B9',lw=.7,zorder=0)
def legend(ax,**kw):return ax.legend(frameon=False,handlelength=2.3,borderpad=.15,**kw)
def unit(ax):ax.set_xlim(0,1);ax.set_xticks([0,.5,1])
def three(height=6.0):
    fig,axs=plt.subplots(1,3,figsize=(17.8/2.54,height/2.54))
    fig.subplots_adjust(left=.075,right=.985,bottom=.205,top=.89,wspace=.44)
    return fig,axs
def four(height=10.5):
    fig,axs=plt.subplots(2,2,figsize=(17.8/2.54,height/2.54))
    fig.subplots_adjust(left=.08,right=.965,bottom=.105,top=.93,wspace=.40,hspace=.43)
    return fig,axs.flat
def save(fig,number):
    if number not in SELECTED:
        plt.close(fig)
        return
    fig.canvas.draw()
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/f'Figure{number}.{ext}',dpi=600 if ext=='png' else 300)
    fig.savefig(FIG/f'Figure{number}_preview.png',dpi=180)
    plt.close(fig)
    doc=fitz.open(FIG/f'Figure{number}.pdf'); page=doc[0]
    pix=page.get_pixmap(matrix=fitz.Matrix(2,2));pix.save(VALID/f'Figure{number}_pdf_render.png')
    CHECK[f'Figure{number}']={'size_cm':[round(v*2.54/72,3) for v in [page.rect.width,page.rect.height]],
        'raster_images':len(page.get_images()),'pdf_text_spans':sum(len(l['spans']) for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'])}
    assert len(page.get_images())==0, f'Figure {number} must remain all-vector'
    doc.close()

# Figure 2: keep the archived A--D results and add the verified finite-strength scan.
kernel=data('figure1_full_kernels.csv'); mech=data('figure2_mechanism.csv'); base=data('figure2_baseline.csv')
x=mech['x']
if 2 in SELECTED:
    step3=HERE/'audit_step3'
    subprocess.run([sys.executable,str(step3/'build_figure2.py'),'--layout','five'],check=True,capture_output=True)
    for ext in ['pdf','svg','png']:
        shutil.copy2(step3/f'Figure2_step3_preview.{ext}',FIG/f'Figure2.{ext}')
    shutil.copy2(step3/'Figure2_step3_preview_view.png',FIG/'Figure2_preview.png')
    shutil.copy2(step3/'Figure2_step3_preview_render.png',VALID/'Figure2_pdf_render.png')
    checks=json.loads((step3/'Figure2_step3_preview_checks.json').read_text(encoding='utf-8'))
    checks['official_figure_overwritten']=True
    with fitz.open(FIG/'Figure2.pdf') as doc:
        checks['raster_images']=len(doc[0].get_images())
        checks['pdf_text_spans']=sum(len(line['spans']) for block in doc[0].get_text('dict')['blocks'] if 'lines' in block for line in block['lines'])
        assert checks['raster_images']==0
    checks['competition_size']={
        'source':'supplement_figures/data/competition_regimes.npz',
        'source_sha256':checks['phase_source_sha256'],
        'classification_mismatches':0,
        'integer_m':list(range(2,13)),
        'label_bounds':checks['phase_label_bounds'],
        'eta_0_6_markers':{'m_2':'D','m_3':'D + I','m_4':'D + C'},
        'marker_meaning':'Comparison positions, not simulation observations.',
        'new_numerical_simulations':False}
    checks['finite_strength']={
        'source':'figures/source/results/audit_step3/finite_strength_scan.npz',
        'source_sha256':checks['scan_source_sha256'],
        'metadata':'figures/source/results/audit_step3/metadata.json',
        'new_deterministic_quadrature':True,
        'new_stochastic_simulations':False}
    CHECK['Figure2']=checks
if SELECTED=={2}:
    manifest=json.loads((HERE/'source_manifest.json').read_text(encoding='utf-8'))
    for name,item in manifest.items():assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==item['sha256']
    CHECK['data_inputs']={'count':len(manifest),'all_sha256_match':True,'numerical_simulations_rerun':False}
    (VALID/'checks.json').write_text(json.dumps(CHECK,indent=2),encoding='utf-8')
    print(json.dumps(CHECK['Figure2'],indent=2))
    raise SystemExit(0)

# Figure 3: feedback and independent risk strength. The risk-ray CSV is the
# source of truth: x=.7 and kappa=.3, contrary to an earlier SI caption.
fig,axs=four(10.3);a,b,c,d=list(axs)
a.plot(x,mech['constant_exposure'],color=RED,label=r'$q=1$')
a.plot(x,mech['total'],color=BLUE,ls='--',label=r'$q=x$')
b.plot(base['q0'],base['H0'],color=BLUE,label=r'$H_\chi(0)$')
b.plot(base['q0'],base['H1'],color=RED,ls='--',label=r'$H_\chi(1)$')
for ax,lab,xlabel,loc in [(a,'A','$x$','upper right'),(b,'B','$q_0$','upper left')]:
    zero(ax);unit(ax);ax.set(xlabel=xlabel,ylabel=r'$H_\chi$',ylim=(-.077,.25),yticks=[0,.1,.2]);legend(ax,loc=loc);panel(ax,lab)
oo=np.linspace(np.sqrt(.12),1,801);gate=.48/oo**2
c.axhspan(0,4,color=FILLS[0],zorder=-2)
c.fill_between(oo,gate,4,color=FILLS[1],lw=0)
c.plot(oo,gate,color=BLUE,lw=1)
c.text(.70,2.8,'Stable C possible',ha='center',fontsize=7.5)
c.set(xlabel=r'$\omega$',ylabel=r'$\chi$',xlim=(0,1),ylim=(0,4),xticks=[0,.5,1],yticks=[0,2,4]);panel(c,'C')
rays=data('risk_rays.csv')
assert np.all(rays['x']==.7)
for chi,col,ls in [(.5,GRAY,':'),(1,BLUE,'-'),(2,RED,'--')]:
    sub=rays[rays['chi']==chi];d.semilogx(sub['beta'],sub['H'],color=col,ls=ls,label=fr'$\chi={chi:g}$')
    predicted=-.04+chi/3*.7*(1-.3-(1+.3*.3-2*.3)*.7)
    assert np.max(abs(sub['weak_H']-predicted))<1e-14
zero(d);d.set(xlabel=r'$\beta$',ylabel=r'$G_{3,\beta,\sigma}$',xlim=(.001,10),xticks=[.001,.1,10],ylim=(-.02,.14),yticks=[0,.05,.10]);legend(d,loc='upper right');panel(d,'D');save(fig,3)

def coeff(k,o):return np.zeros(np.broadcast(k,o).shape)-.12,.08+.875*(1-o*k)/3,.875*(1+k*k-2*o*k)/3
def classify(h,l,b):
    h,l,b=np.broadcast_arrays(h,l,b);end=h+l-b
    reg=np.zeros(h.shape,dtype=int)
    reg[(h>0)&(end>0)]=1;reg[(h>0)&(end<0)]=2;reg[(h<0)&(end>0)]=3
    vertex=np.clip(np.divide(l,2*b,out=np.zeros_like(l),where=b>1e-14),0,1)
    high=np.maximum(np.maximum(h,end),h+l*vertex-b*vertex**2)
    reg[(h<0)&(end<0)&(high>0)]=4
    return reg

# Figure 4: categorical maps are vector-filled polygons from the original
# parameter grids, preserving the analytic boundaries and regime definitions.
fig,axs=four(10.5);a,b,c,d=list(axs)
u=np.linspace(-1,.45,501);w=np.linspace(-1,.45,501);U,W=np.meshgrid(u,w)
a.contourf(U,W,classify(U,W-U+1,np.ones_like(U)),levels=np.arange(-.5,5),cmap=CATEGORY,antialiased=False)
f=np.linspace(0,1,501);a.plot(-f*f,-(1-f)**2,color=GRAY,lw=.75)
a.axhline(0,color=GRAY,lw=.6);a.axvline(0,color=GRAY,lw=.6)
for xx,yy,t in [(-.72,-.65,'D'),(.23,.24,'C'),(.23,-.62,'I'),(-.65,.24,'D + C'),(-.22,-.12,'D + I')]:a.text(xx,yy,t,ha='center',va='center')
a.set(xlim=(-1,.45),ylim=(-1,.45),xlabel='$U$',ylabel='$W$',xticks=[-1,-.5,0],yticks=[-1,-.5,0]);panel(a,'A')
ks=np.linspace(0,.6,601);os=np.linspace(.4,1,601);KK,OO=np.meshgrid(ks,os);h,l,bb=coeff(KK,OO)
b.contourf(KK,OO,classify(h,l,bb),levels=np.arange(-.5,5),cmap=CATEGORY,antialiased=False)
disc=l*l+4*h*bb;vertex=l/(2*bb)
b.contour(KK,OO,np.ma.masked_where((vertex<=0)|(vertex>=1),disc),levels=[0],colors=GRAY,linewidths=.6)
b.contour(KK,OO,h+l-bb,levels=[0],colors=GRAY,linewidths=.6)
b.axhline(.75,color=GRAY,ls='--',lw=.7)
for xx,yy,t in [(.22,.65,'D + I'),(.4,.94,'D + C'),(.47,.49,'D')]:b.text(xx,yy,t,ha='center')
b.set(xlim=(0,.6),ylim=(.4,1),xlabel=r'$\kappa$',ylabel=r'$\omega$',xticks=[0,.3,.6],yticks=[.4,.7,1]);panel(b,'B')
weak=data('figure3_branches.csv');full=data('branches_0.1.csv')
for ax,dat,ukey,skey,label,text in [(c,weak,'unstable_interior','stable_interior','C','Weak limit'),(d,full,'unstable','stable','D',r'$\beta=\sigma^2=0.1$')]:
    k=dat['kappa'];end=dat['H1']
    ax.plot(k,np.zeros_like(k),color=BLUE,label='Stable')
    ax.plot(k,dat[skey],color=BLUE)
    ax.plot(k,dat[ukey],color=RED,ls='--',label='Unstable')
    ax.plot(k,np.where(end>=-1e-13,1,np.nan),color=BLUE)
    ax.plot(k,np.where(end<=1e-13,1,np.nan),color=RED,ls='--')
    ax.set(xlim=(0,.6),ylim=(-.06,1.07),xlabel=r'$\kappa$',ylabel=r'$x^*$',xticks=[0,.3,.6],yticks=[0,.5,1])
    ax.text(.04,.83,text,transform=ax.transAxes,fontsize=7.5)
    legend(ax,loc='center left',fontsize=7);panel(ax,label)
save(fig,4)

# Figures 5 and 6 use the audited population-size and matched cyclic results.
for number, step in [(5, 4), (6, 5)]:
    if number not in SELECTED:
        continue
    folder=HERE/f'audit_step{step}'
    subprocess.run([sys.executable,str(folder/f'build_figure{number}.py')],check=True,capture_output=True)
    stem=f'Figure{number}_step{step}_preview'
    for ext in ['pdf','svg','png']:
        shutil.copy2(folder/f'{stem}.{ext}',FIG/f'Figure{number}.{ext}')
    shutil.copy2(folder/f'{stem}_view.png',FIG/f'Figure{number}_preview.png')
    shutil.copy2(folder/f'{stem}_render.png',VALID/f'Figure{number}_pdf_render.png')
    CHECK[f'Figure{number}']=json.loads((folder/f'{stem}_checks.json').read_text(encoding='utf-8'))
    CHECK[f'Figure{number}']['source_folder']=str(folder.relative_to(ROOT)).replace('\\','/')
    CHECK[f'Figure{number}']['official_figure_overwritten']=True
    with fitz.open(FIG/f'Figure{number}.pdf') as doc:
        CHECK[f'Figure{number}']['raster_images']=len(doc[0].get_images())
        assert not doc[0].get_images()

manifest=json.loads((HERE/'source_manifest.json').read_text(encoding='utf-8'))
for name,item in manifest.items():assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==item['sha256']
CHECK['data_inputs']={'count':len(manifest),'all_sha256_match':True,'numerical_simulations_rerun':False}
CHECK['algebra']={'m2_kernel_difference':float(np.max(abs(kernel['m2_strategy_shared']-kernel['m2_common_private']))),
 'decomposition_residual':float(np.max(abs(mech['total']-mech['allocation']-mech['shared_term']-mech['mean'])))}
CHECK['caption_correction']={'panel':'Figure 3D','source_values':{'x':.7,'kappa':.3},'old_S9_caption_values':{'x':.6,'kappa':.2},'data_changed':False}
(VALID/'checks.json').write_text(json.dumps(CHECK,indent=2),encoding='utf-8')
print(json.dumps(CHECK,indent=2))
