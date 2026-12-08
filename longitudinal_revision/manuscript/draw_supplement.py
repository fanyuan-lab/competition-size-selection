"""Supplementary result figures for ordering, pool asymptotics, and feedback."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit, logit

from compute_panels import critical, drift3, save as save_data, three_pool
from draw_panels import BLUE, RED, GRAY, INK, grid, legend, panel, read, save, unit, zero
from pool import full_pool, large_pool, mixed, normal


def covariances(x):
    return [mixed(x, eta=.5, kappa=.8, omega=.75),
            mixed(x, eta=.75, kappa=.6, omega=2/3),
            mixed(x, eta=1., kappa=.3, omega=1.)]


def ordering():
    fig, axs = grid(2.18, 1, 2)
    x = .6
    betas = [.25, 1., 4.]
    sigmas = np.linspace(.05, 2.5, 31)
    rows = []
    for ax, size, label in zip(axs, [3, 5], ['A', 'B']):
        for beta, color, ls in zip(betas, [BLUE, RED, INK], ['-', '--', ':']):
            delta = []
            for sigma in sigmas:
                if size == 3:
                    kernels = np.array([drift3(x, cov, beta=beta, sigma=sigma, order=64)
                                        for cov in covariances(x)])
                else:
                    kernels = np.array([full_pool(x, [size], cov, beta=beta, sigma=sigma,
                                                  order=100, step=.06)[0]
                                        for cov in covariances(x)])
                assert np.all(np.diff(kernels) >= -1e-9)
                delta.append(kernels[-1] - kernels[0])
                rows.append((size, beta, sigma, *kernels))
            ax.plot(sigmas, delta, color=color, ls=ls, label=rf'$\beta={beta:g}$')
        zero(ax); panel(ax, label, f'$m={size}$')
        ax.set(xlabel=r'$\sigma$', ylabel=r'$P_m^*-P_m^{M1}$')
        legend(ax, loc='upper left')
    save_data('figS1', 'm,beta,sigma,M1_drift,M2_drift,opt_drift', *np.array(rows).T)
    save(fig, 'S1')


def optimum():
    fig, (a,b) = grid(2.18, 1, 2)
    x = np.linspace(0, 1, 121)
    params = [(.5,.8,.75), (.75,.6,2/3), (1,.3,1)]
    costs = [critical(x, *case, order=44) for case in params]
    n, beta = 100, .1
    j = np.arange(1,n)
    u = j/n
    p1 = 3*j*(n-j)*(n-j-1)/(n*(n-1)*(n-2))
    p2 = 3*j*(j-1)*(n-j)/(n*(n-1)*(n-2))
    fixation = []
    for cov in covariances(u):
        q1,q2 = three_pool(u,cov,beta=beta,sigma=np.sqrt(beta),order=54)
        bias = p1*(q1-1/3)+p2*(q2-2/3)
        lr = np.log1p(-bias/(1-u)) - np.log1p(bias/u)
        logs = np.r_[0,np.cumsum(lr)]
        weights = np.exp(logs-np.max(logs))
        fixation.append(np.r_[0,np.cumsum(weights)/weights.sum()])
    assert np.min(np.diff(costs,axis=0)) >= -1e-9
    assert np.min(np.diff(fixation,axis=0)) >= -1e-12
    for i,(name,col,ls) in enumerate([('M1',GRAY,':'),('M2',RED,'--'),('Optimum',BLUE,'-')]):
        a.plot(x,costs[i],color=col,ls=ls,label=name)
        b.plot(np.arange(n+1)/n,fixation[i]-fixation[0],color=col,ls=ls,label=name)
    for ax,lab,y in [(a,'A',r'$c_3^*(x)$'),(b,'B',r'$\phi_N-\phi_N^{M1}$')]:
        zero(ax); unit(ax); panel(ax,lab); ax.set(xlabel='$x$',ylabel=y)
        legend(ax,loc='upper left')
    save_data('figS2_cost','x,M1,M2,opt',x,*costs)
    save_data('figS2_fixation','x,M1,M2,opt',np.arange(n+1)/n,*fixation)
    save(fig, 'S2')


def remainders():
    fig, ax = grid(2.35, 1, 1)
    x, sigma = .65, .75
    m = np.array([16,24,32,48,64,96,128,192,256,384,512])
    cov = mixed(x)
    limit, a, c = large_pool(x,cov,sigma=sigma)
    p = full_pool(x,m,cov,sigma=sigma,order=180,step=.0125)
    e1 = abs(p-limit-a/m)
    e2 = abs(p-limit-a/m-c/m**2)
    ax.loglog(m,e1,'.-',color=BLUE,label=r'After $\mathcal{A}/m$')
    ax.loglog(m,e2,'o--',ms=2.4,color=RED,label=r'After $\mathcal{C}/m^2$')
    for err,power in [(e1,2),(e2,3)]:
        ax.loglog(m,err[-1]*(m[-1]/m)**power,':',color=GRAY,lw=.85,label=f'$m^{{-{power}}}$')
    ax.set(xlabel='$m$',ylabel='Absolute residual')
    legend(ax,loc='upper right',ncol=2)
    save_data('figS3','m,first_residual,second_residual',m,e1,e2)
    save(fig,'S3')


def finite_sampling():
    fig, ax = grid(2.35,1,1)
    x, v, sigma = .65, 1., .75
    cc,dd,cd = mixed(x)
    z,w = normal(200)
    dc,dd_private = v-cc,v-dd
    p = expit(logit(x)-.04 + .5*sigma**2*(dc-dd_private)+sigma*np.sqrt(cc+dd-2*cd)*z)
    cmean, dmean = p/x, (1-p)/(1-x)
    # Each conditional weight is normalized by the unconditional-label mean.
    priv = -w @ (x*(1-p)*cmean**2*np.expm1(sigma**2*dc)
                 -(1-x)*p*dmean**2*np.expm1(sigma**2*dd_private))
    label = -w @ (x*(1-x)*((1-p)*cmean+p*dmean)*(cmean-dmean))
    r = np.linspace(0,1,201)
    ax.plot(r,np.full_like(r,priv),color=BLUE,ls='--',label='Private weights')
    ax.plot(r,(1-r)*label,color=RED,ls=':',label='Label sampling')
    ax.plot(r,priv+(1-r)*label,color=INK,label='Total')
    unit(ax); zero(ax)
    ax.set(xlabel=r'Sampling fraction $m/N$',ylabel='First-order coefficient')
    legend(ax,loc='lower left')
    save_data('figS4','fraction,private,label,total',r,np.full_like(r,priv),(1-r)*label,priv+(1-r)*label)
    save(fig,'S4')


def feedback():
    fig, ax = grid(2.35,1,1)
    x = np.linspace(0,1,161)
    exposures = [x, x**2, np.sqrt(x), np.full_like(x,.6)]
    out = []
    for q,col,ls,name in zip(exposures,[BLUE,RED,INK,GRAY],['-','--','-.',':'],
                                 ['$q=x$','$q=x^2$','$q=\\sqrt{x}$','$q=0.6$']):
        cov = (.09*q,q,.3*q)
        shared = (1.,1.,.3*q)
        y = drift3(x,cov,order=60)-drift3(x,shared,order=60)
        out.append(y)
        ax.plot(x,y,color=col,ls=ls,label=name)
    zero(ax); unit(ax)
    ax.set(xlabel='$x$',ylabel=r'$P_3^M-P_3^{SS}$')
    legend(ax,loc='lower right')
    save_data('figS5','x,q_x,q_square,q_root,q_constant',x,*out)
    save(fig,'S5')


if __name__ == '__main__':
    ordering()
    optimum()
    remainders()
    finite_sampling()
    feedback()
