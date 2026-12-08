"""Matched finite-population kernels and partial-sharing reversal control."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parents[2]
FIGURES=PACKAGE/'figures'
VALIDATION=PACKAGE/'validation'/'review_corrections_20260930'

def conditional(x,beta,sigma,cc,dd,cd,order=41):
    x,cc,dd,cd=np.broadcast_arrays(np.atleast_1d(x),cc,dd,cd)
    t,w=np.polynomial.hermite.hermgauss(order)
    u=np.sqrt(2)*t[:,None];v=np.sqrt(2)*t[None,:]
    quadrature=w[:,None]*w[None,:]/np.pi
    out=np.empty((2,len(x)))
    for start in range(0,len(x),256):
        sl=slice(start,start+256)
        for row,within in enumerate([dd,cc]):
            aa=sigma*np.sqrt(np.maximum(0,(3+within[sl]-4*cd[sl])/2))[:,None,None]
            bb=sigma*np.sqrt(np.maximum(0,(1-within[sl])/2))[:,None,None]
            loggroup=np.log(2)+np.logaddexp(bb*v,-bb*v)-np.log(2)
            score=-beta*.04+aa*u+((-1 if row==0 else 1)*loggroup)
            share=np.exp(-np.logaddexp(0,-score))
            out[row,sl]=np.sum(quadrature*share,axis=(1,2))
    return out

def fixation(N,m,beta,sigma,environment,order=41):
    k=np.arange(1,N,dtype=float);x=k/N
    cd=.3*x
    if m==2:
        nodes,w=np.polynomial.hermite.hermgauss(order)
        score=-beta*.04+sigma*np.sqrt(2*(1-cd))[:,None]*np.sqrt(2)*nodes
        mixed=np.sum(np.exp(-np.logaddexp(0,-score))*w/np.sqrt(np.pi),axis=1)
        drift=2*k*(N-k)/(N*(N-1))*(mixed-.5)
    elif m==3:
        cc,dd=(.3**2*x,x) if environment=='mixed' else (np.ones_like(x),np.ones_like(x))
        q1,q2=conditional(x,beta,sigma,cc,dd,cd,order)
        den=N*(N-1)*(N-2)
        p1=3*k*(N-k)*(N-k-1)/den
        p2=3*k*(k-1)*(N-k)/den
        drift=p1*(q1-1/3)+p2*(q2-2/3)
    else:raise ValueError('m must be 2 or 3')
    logratio=np.log1p(-drift/(1-x))-np.log1p(drift/x)
    logs=np.r_[np.longdouble(0),np.cumsum(logratio,dtype=np.longdouble)]
    weights=np.exp(logs-logs.max())
    phi=np.asarray(np.r_[0,np.cumsum(weights,dtype=np.longdouble)/weights.sum()],float)
    up=(1-x)*(x+drift);down=x*(1-x-drift)
    residual=up*(phi[2:]-phi[1:-1])+down*(phi[:-2]-phi[1:-1])
    return phi,float(np.max(abs(residual)))

def main():
    HERE.mkdir(parents=True,exist_ok=True);VALIDATION.mkdir(parents=True,exist_ok=True)
    N=10000;beta=.01;sigma=.1;x=np.arange(N+1)/N
    checks={'parameters':{'N':N,'beta':beta,'sigma':sigma,'c':.04,'kappa':.3,'omega':1.,'v':1.,'eta':1.,'q':'x'},'curves':{}}
    curves={}
    for m in [2,3]:
        for env in ['mixed','shared']:
            phi,res=fixation(N,m,beta,sigma,env,41)
            refined,_=fixation(N,m,beta,sigma,env,61)
            curves[(m,env)]=phi
            checks['curves'][f'm{m}_{env}']={'backward_residual':res,'quadrature_41_61_max':float(np.max(abs(phi-refined))),'rho_C':float(phi[1]),'rho_D':float(1-phi[-2]),'phi_015':float(phi[1500]),'phi_060':float(phi[6000])}
    checks['m2_invariance_max']=float(np.max(abs(curves[2,'mixed']-curves[2,'shared'])))
    np.savetxt(HERE/'matched_fixation.csv',np.column_stack([x,curves[2,'mixed'],curves[2,'shared'],curves[3,'mixed'],curves[3,'shared']]),delimiter=',',header='x,m2_mixed,m2_shared,m3_mixed,m3_shared',comments='',fmt='%.17g')
    partial=[]
    for order in [101,141]:
        q1,q2=conditional(np.array([.6]),1.,1.,.4,.4,.12,order)
        p=.6**3+3*.6*.4**2*q1[0]+3*.6**2*.4*q2[0]
        partial.append(float(p-.6))
    checks['partial_control']={'individual_variance':1.,'cc':.4,'dd':.4,'cd':.12,'common_eigenvalues':[.52,.28],'private_variance':.6,'drift_orders_101_141':partial}
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(7.0,5.1),layout='constrained')
    for ax,m,label in [(axes[0,0],2,'A'),(axes[0,1],3,'B')]:
        ax.plot(x,curves[m,'mixed'],color='#2864c8',lw=1.8,label='Mixed')
        ax.plot(x,curves[m,'shared'],color='#d84a4a',ls='--',lw=1.6,label='Strategy-shared')
        ax.plot(x,x,color='.65',ls=':',lw=1,label='Neutral')
        ax.set(xlabel=r'$x_0$',ylabel=r'$\phi$',xlim=(0,1),ylim=(0,1),title=f'{m} candidates')
        ax.text(-.16,1.06,label,transform=ax.transAxes,fontweight='bold',fontsize=12)
        ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax=axes[1,0]
    delta=curves[3,'mixed']-curves[3,'shared']
    ax.plot(x,delta,color='#2864c8',lw=1.7)
    ax.axhline(0,color='.6',lw=.7)
    ax.set(xlabel=r'$x_0$',ylabel=r'$\phi_{\mathrm{M}}-\phi_{\mathrm{SS}}$',xlim=(0,1))
    ax.text(-.16,1.06,'C',transform=ax.transAxes,fontweight='bold',fontsize=12)
    inset=ax.inset_axes([.46,.20,.38,.34])
    inset.bar([0,1],[curves[3,'mixed'][1]*1e4,curves[3,'shared'][1]*1e4],color=['#2864c8','#d84a4a'],width=.6)
    inset.set_xticks([0,1],['M','SS']);inset.set_ylabel(r'$10^4\rho_C$',fontsize=7);inset.tick_params(labelsize=7)
    data=np.genfromtxt(FIGURES/'source'/'results'/'audit_step4'/'intensity_response.csv',delimiter=',',names=True)
    ax=axes[1,1]
    for field,color,style,label in [('full_015','#2864c8','-','Full chain'),('cumulative_015','.2','-.','Cumulative bias'),('linear_015','#d84a4a','--','Linear response')]:
        ax.plot(data['beta'],data[field]*1e3,color=color,ls=style,lw=1.6,label=label)
    ax.axhline(0,color='.6',lw=.7);ax.set_xscale('log')
    ax.set(xlabel=r'$\beta=\sigma^2$',ylabel=r'$10^3\Delta\phi_{\mathrm{overlap}}$')
    ax.text(.03,.90,r'$x_0=0.15$',transform=ax.transAxes)
    ax.text(-.16,1.06,'D',transform=ax.transAxes,fontweight='bold',fontsize=12)
    ax.legend(frameon=False,fontsize=8,loc='lower left')
    for suffix in ['pdf','svg','png']:fig.savefig(FIGURES/f'Figure5.{suffix}',dpi=220)
    plt.close(fig)
    (VALIDATION/'matched_fixation_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__':main()
