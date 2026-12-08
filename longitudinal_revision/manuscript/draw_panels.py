"""Render the revised main figures in the submitted manuscript's style."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data'
OUT = ROOT / 'figures'
BLUE, RED, INK, GRAY = '#2F6BCE', '#D64A4A', '#28313B', '#858585'
FILLS = ['#EEEEEE', '#DCEAF7', '#F6DCDD', '#F3E8C9', '#DFE4ED']
WIDTH = 17.8 / 2.54
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8,
    'axes.labelsize': 8, 'axes.linewidth': .6, 'lines.linewidth': 1.1,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans',
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})


def read(name):
    return np.genfromtxt(DATA / f'{name}.csv', delimiter=',', names=True)


def panel(ax, label, name=None):
    ax.text(-.12, 1.035, label, transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='bottom', color=INK)
    if name:
        ax.text(.02, 1.04, name, transform=ax.transAxes, fontsize=8, va='bottom')


def zero(ax):
    ax.axhline(0, color='#ABB2B9', lw=.7, zorder=0)


def legend(ax, **kwargs):
    ax.legend(frameon=False, handlelength=2.2, borderpad=.16, **kwargs)


def unit(ax):
    ax.set(xlim=(0, 1), xticks=[0, .5, 1])


def grid(height, rows=2, cols=2):
    return plt.subplots(rows, cols, figsize=(WIDTH, height), layout='constrained')


def save(fig, number):
    for extension in ('pdf', 'svg', 'png'):
        fig.savefig(OUT / f'Figure{number}.{extension}', dpi=220)
    plt.close(fig)


def fig1():
    fig, (c, d) = grid(2.02, 1, 2)
    p = read('fig1c')
    for key, color, ls in [('m2', GRAY, ':'), ('m3', BLUE, '--'), ('m5', RED, '-')]:
        c.plot(p['x'], p[key], color=color, ls=ls, label=f'$m={key[1:]}$')
    zero(c); unit(c); panel(c, 'C')
    c.set(xlabel='$x$', ylabel=r'$P_m^M-P_m^{SS}$')
    legend(c, loc='lower right')
    m = np.arange(2, 31)
    d.plot(m, (m-2)/m, color=BLUE, label=r'$\alpha_m$')
    d.plot(m, (m-1)*(m-2)/m**2, color=RED, ls='--', label=r'$a_m\alpha_m$')
    d.set(xlabel='$m$', ylabel='Pool-size factor', xticks=[2, 5, 10, 20, 30], ylim=(0, 1))
    panel(d, 'D'); legend(d, loc='lower right')
    save(fig, '1CD')


def fig2():
    fig = plt.figure(figsize=(WIDTH,4.03),layout='constrained')
    gs = fig.add_gridspec(2,2)
    a,b,c = fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])
    a.set(xlim=(0,1), ylim=(0,1)); a.set_axis_off()
    for y, label, color, symbol in [(.71,'C',BLUE,r'$\Gamma_{CC}\downarrow$'),
                                     (.36,'D',RED,r'$\Gamma_{DD}\uparrow$')]:
        a.plot([.14,.31],[y,y],color=GRAY,ls='--',zorder=0)
        for at in [.14,.31]:
            a.add_patch(Circle((at,y),.048,facecolor=color,edgecolor='none'))
            a.text(at,y,label,ha='center',va='center',color='white')
        a.text(.43,y,symbol,va='center',fontsize=10)
        a.text(.68,y,r'$\Longrightarrow\ P_m\uparrow$',va='center',fontsize=9)
    panel(a,'A','Matched covariance changes')

    u = np.linspace(.09, 1., 501)
    b.fill_between(u, np.maximum(.09/u,u), 1, color=FILLS[1])
    b.plot(u,np.maximum(.09/u,u),color=INK,lw=1)
    b.plot([.32,.27,.09],[.50,.75,1],marker='o',linestyle='None',color=BLUE,ms=3)
    for text, xy, off in [('M1',(.32,.5),(4,0)),('M2',(.27,.75),(4,0)),
                           ('Optimum',(.09,1),(8,-13))]:
        b.annotate(text,xy,xytext=off,textcoords='offset points',va='center',fontsize=7)
    b.set(xlabel=r'$u=\eta\kappa^2$',ylabel=r'$w=\eta$',xlim=(0,1),ylim=(0,1.06),
          xticks=[0,.5,1],yticks=[0,.5,1])
    panel(b,'B',r'Feasible set at $h=0.3$')

    t=read('fig2c')
    for name,color in [('M1',GRAY),('M2',RED),('opt',BLUE)]:
        c.plot(t['x'],t[f'{name}_s1'],color=color,label='Optimum' if name=='opt' else name)
        c.plot(t['x'],t[f'{name}_s2'],color=color,ls='--')
    zero(c); unit(c); c.set(xlabel='$x$',ylabel=r'$P_3-x$',ylim=(-.005,.013))
    panel(c,'C',r'Full kernel at $\sigma=1$ (solid), $2$ (dashed)')
    legend(c,loc='upper left',ncol=3,columnspacing=.65)

    save(fig,2)


def fig3():
    fig = plt.figure(figsize=(WIDTH,5.85),layout='constrained')
    gs = fig.add_gridspec(3,2,height_ratios=[.48,1,1])
    a=fig.add_subplot(gs[0,:])
    b,c,d,e=[fig.add_subplot(gs[i,j]) for i,j in [(1,0),(1,1),(2,0),(2,1)]]
    a.set(xlim=(0,1),ylim=(0,1)); a.set_axis_off()
    a.text(.002,.82,'A',fontweight='bold',fontsize=9)
    for x,title,formula,caption in [(.12,'Finite pool',r'$\sum_{a\in C} F_a\,/\,\sum_a F_a$',
                    'Random denominators'),
                 (.60,'Large pool',r'$x\,\mu_C\,/\,[x\,\mu_C+(1-x)\,\mu_D]$',
                    'Conditional mean weights')]:
        a.text(x,.8,title,fontweight='bold')
        a.text(x,.41,formula,fontsize=10)
        a.text(x,.05,caption,color=GRAY)
    a.annotate('',(.53,.44),(.43,.44),arrowprops={'arrowstyle':'->','color':GRAY})

    p=read('fig3b'); n=p['m']; ids=np.isin(n,[2,3,4,6,8,12,19,32,64,128,256,331,332,512]) | (n>512)
    b.semilogx(n[ids],p['drift'][ids],'.-',color=BLUE,ms=3,label='Finite pools')
    zero(b); b.axhline(.0216114327615,color=RED,ls='--',lw=.9,label=r'$m\to\infty$')
    b.annotate('331–332',(331.5,0),(400,-.02),arrowprops={'arrowstyle':'-','color':GRAY},fontsize=7)
    b.set(xlabel='$m$',ylabel=r'$P_m-x$'); panel(b,'B'); legend(b,loc='lower right')

    p=read('fig3c'); zero(c)
    for key,color,ls,label in [('drift_m2',GRAY,':','$m=2$'),('drift_m3',BLUE,'-','$m=3$'),
        ('drift_infinity',RED,'--',r'$m\to\infty$')]:
        c.plot(p['sigma'],p[key],color=color,ls=ls,label=label)
    c.set(xlabel=r'$\sigma$',ylabel=r'$P_m-x$'); panel(c,'C'); legend(c,loc='upper left')

    p=read('fig3d'); a0=p['A'][0]
    d.axhline(a0,color=GRAY,ls=':',label=r'$\mathcal{A}$')
    d.plot(np.r_[0,1/p['m']],np.r_[a0,p['second_order']],color=RED,ls='--',
           label=r'$\mathcal{A}+\mathcal{C}/m$')
    d.plot(1/p['m'],p['scaled_full_kernel'],'o',ms=2.7,color=BLUE,label='Full kernel')
    d.set(xlabel='$1/m$',ylabel=r'$m(P_m-P_\infty)$'); panel(d,'D'); legend(d,loc='lower right')

    p=read('fig3e'); xx=np.unique(p['x']); ss=np.unique(p['sigma']); z=p['A'].reshape(len(ss),len(xx))
    e.contourf(xx,ss,z,levels=[-np.inf,0,np.inf],colors=[FILLS[1],FILLS[2]])
    e.contour(xx,ss,z,levels=[0],colors=[INK],linewidths=.8)
    e.text(.25,2.2,'Increasing',color=BLUE); e.text(.86,.35,'Decreasing',color=RED,ha='center')
    e.set(xlabel='$x$',ylabel=r'$\sigma$',xticks=[.02,.5,.98]); panel(e,'E')
    save(fig,3)


def fig4():
    fig, ((a,b),(c,d))=grid(4.18)
    p=read('fig4a'); a.plot(p['x'],p['exact'],color=BLUE,label='Full kernel')
    a.plot(p['x'],p['weak'],color=RED,ls='--',label='Weak selection')
    a.axhline(.03,color=GRAY,ls=':'); a.plot([.1753211,.8408574],[.03,.03],'o',ms=3,color=INK)
    a.set(xlabel='$x$',ylabel=r'$c_3^*(x)$'); unit(a); panel(a,'A'); legend(a,loc='upper right')
    k=np.linspace(0,1,201)
    b.fill_between(k,0,k,color=FILLS[2]); b.fill_between(k,k,1,color=FILLS[1]); b.plot(k,k,color=INK)
    b.text(.22,.72,r'$c_m^*(1)>0$',color=BLUE); b.text(.53,.22,r'$c_m^*(1)<0$',color=RED)
    b.set(xlabel=r'$\kappa$',ylabel=r'$\omega$',ylim=(0,1),yticks=[0,.5,1]); unit(b); panel(b,'B')

    p=read('fig4c'); en=np.unique(p['eta']); co=np.unique(p['c']); z=p['regime'].reshape(len(en),len(co))
    colors=[FILLS[0],FILLS[1],FILLS[3],FILLS[2]]
    c.contourf(co,en,z,levels=np.arange(-.5,4),colors=colors)
    c.text(.011,.76,'D + C',ha='center'); c.text(.040,.84,'D + I',ha='center')
    c.text(.060,.35,'D',ha='center')
    c.set(xlabel='$c$',ylabel=r'$\eta$',ylim=(0,1),xlim=(0,.0815)); panel(c,'C')

    h = np.linspace(-1,1,301)
    for m,color,ls in [(2,GRAY,':'),(3,BLUE,'-'),(5,RED,'--'),(10,INK,'-.')]:
        d.plot(h,(m-2)/m*np.where(h<=.5,.25,h*(1-h)),color=color,ls=ls,label=f'$m={m}$')
    d.set(xlabel='$h$',ylabel=r'$c^*_{\max}$ (leading order)',xticks=[-1,0,.5,1])
    panel(d,'D','Weak-selection cost ceiling'); legend(d,loc='lower left',ncol=2)
    save(fig,4)
    fig,d=plt.subplots(figsize=(WIDTH*.6,2.4),layout="constrained")
    p=read('fig4d')
    for m,color,ls in [(3,BLUE,'-'),(5,RED,'--'),(10,INK,'-.'),(20,GRAY,':')]:
        d.plot(p['sigma'],p[f'm{m}'],color=color,ls=ls,label=f'$m={m}$')
    d.set(xlabel=r'$\sigma$',ylabel=r'$\mathcal{R}_m(\sigma)$'); panel(d,'A')
    legend(d,loc='upper right',ncol=2)
    save(fig,'S6')


def fig5():
    fig, ((a,b),(c,d))=grid(4.41)
    a.set_axis_off(); panel(a,'A','Stability on the simplex')
    a.text(.50,.70,r'$M_s-\chi\alpha_m\Gamma$',ha='center',fontsize=15,color=INK)
    a.text(.50,.48,r'$\delta^{\mathsf{T}}(M_s-\chi\alpha_m\Gamma)\delta<0$',ha='center',fontsize=9)
    a.text(.50,.24,'Global attraction of an interior equilibrium',ha='center',color=BLUE)
    r=np.linspace(0,.93,801)
    b.step(r,np.floor(2/(1-r))+1,color=BLUE,where='post')
    b.plot(.5,5,'o',ms=3,color=INK)
    b.set(xlabel=r'$R_*/\chi$',ylabel='Minimum pool size',xlim=(0,.94),ylim=(2,31),yticks=[3,5,10,20,30])
    panel(b,'B')
    v=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    for ax,tag,m,color in [(c,'C',3,RED),(d,'D',6,BLUE)]:
        p=read(f'fig5_m{m}'); tr=np.column_stack([p['R'],p['P'],p['S']])@v
        ax.plot(*v[[0,1,2,0]].T,color=GRAY,lw=.8)
        ax.plot(*tr.T,color=color)
        ax.plot(*tr[0],'o',color=INK,ms=3)
        ax.plot(*v.mean(axis=0),'o',mfc=color if m==6 else 'white',mec=color,ms=3)
        ax.annotate('',tr[48],tr[33],arrowprops={'arrowstyle':'->','color':color,'lw':1})
        ax.text(-.06,-.02,'R'); ax.text(1.025,-.02,'P'); ax.text(.5,.905,'S',ha='center')
        ax.set(xlim=(-.12,1.12),ylim=(-.05,.96),aspect='equal'); ax.set_axis_off()
        panel(ax,tag,rf'$m={m}$')
    save(fig,5)


def fig6():
    fig=plt.figure(figsize=(WIDTH,6.83),layout='constrained')
    gs=fig.add_gridspec(3,6)
    a,b,c,dl,dm,dr=[fig.add_subplot(gs[j,i:i+2]) for j in (0,1) for i in (0,2,4)]
    df=fig.add_subplot(gs[2,:3]); e=fig.add_subplot(gs[2,3:])
    p=read('fig6a'); zero(a); a.axvspan(.234169,.388043,color=FILLS[3])
    for key,color,ls,label in [('local_shape',BLUE,'-','Local'),('fixation_shape',RED,'--','Fixation')]:
        a.plot(p['x'],p[key]/max(abs(p[key])),color=color,ls=ls,label=label)
    a.set(xlabel='$x$',ylabel='Scaled response',ylim=(-1.05,1.42)); unit(a); panel(a,'A'); legend(a,loc='upper left',ncol=2,columnspacing=.6)
    p=read('fig6b'); b.semilogx(p['N'],p['weak_polynomial_root'],color=RED,label='Fixation')
    b.axhline(.388043,color=BLUE,lw=.9,label='Local')
    b.axhline(.234169,color=GRAY,ls=':',lw=.9,label='Fixation limit')
    b.set(xlabel='$N$',ylabel='Crossing frequency',ylim=(.218,.48)); panel(b,'B'); legend(b,loc='upper right')

    levels=[1,10,100]
    for i,(x,col,label) in enumerate([(.15,RED,'$x=0.15$'),(.6,BLUE,'$x=0.60$')]):
        vals=[]
        for l in levels:
            p=read(f'fig6_limit_{l}'); vals.append(np.interp(x,p['x'],p['F_M']-p['F_SS']))
        c.bar(np.arange(3)+(i-.5)*.34,vals,width=.32,color=col,label=label)
    zero(c); c.set_yscale('symlog',linthresh=.001)
    c.set_yticks([-.01,-.001,0,.001,.01,.1],['−.01','−.001','0','.001','.01','.1'])
    c.set(xlabel=r'$\lambda$',ylabel=r'$F^M-F^{SS}$',xticks=np.arange(3),xticklabels=levels)
    panel(c,'C'); legend(c,loc='upper left')
    founder = {100: [], 1000: []}
    for ax,l in zip([dl,dm,dr],levels):
        p=read(f'fig6_limit_{l}'); zero(ax)
        for n,color in [(100,RED),(1000,BLUE)]:
            q=read(f'fig6_N{n}_lambda{l}'); delta=q['phi_M']-q['phi_SS']
            ax.plot(q['x'],delta,color=color,label=f'$N={n}$')
            founder[n].append(n*delta[1])
        ax.plot(p['x'],p['F_M']-p['F_SS'],color=INK,ls='--',lw=.85,label='Limit')
        ax.set(xlabel='$x$',ylabel=r'$\Delta\phi$' if l==1 else '')
        unit(ax); panel(ax,'D' if l==1 else '',rf'$\lambda={l}$')
    legend(dr,loc='upper left')

    p=read('fig6_founder_limit'); zero(df)
    df.semilogx(p['lambda'],p['boundary_slope_difference'],color=INK,ls='--',label='Limit')
    for n,color in [(100,RED),(1000,BLUE)]:
        df.plot(levels,founder[n],'.',color=color,label=f'$N={n}$')
    df.plot(217.683,0,'o',mfc='white',mec=INK,ms=3)
    df.annotate('217.68',(217.683,0),(72,.35),fontsize=7,arrowprops={'arrowstyle':'-','color':GRAY})
    df.set(xlabel=r'$\lambda$',ylabel=r'$N\,\Delta\phi(1)$',xticks=[1,10,100,300],
           xticklabels=[1,10,100,300]); panel(df,'','Single founder')
    legend(df,loc='lower left')
    p=read('fig6e'); zero(e)
    for key,col,ls,lbl in [('kappa_03',BLUE,'-','.3'),('kappa_07',RED,'--','.7'),('kappa_1',INK,':','1')]:
        e.plot(p['x'],p[key],color=col,ls=ls,label=rf'$\kappa={lbl}$')
    e.set(xlabel='$x$',ylabel='Weak-response shape'); unit(e); panel(e,'E'); legend(e,loc='upper left')
    save(fig,6)


if __name__ == '__main__':
    for make in (fig1,fig2,fig3,fig4,fig5,fig6):
        make()
