"""Re-evaluate supplementary data at the archived abscissae, including endpoint limits."""
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, ndtri
from scipy.optimize import brentq, root
from independent import triple
from panels import three_pool
from compute_fixation import from_logratios
from panels import save, DATA
from pool import normal

ROOT = Path(__file__).resolve().parents[1]


def table(archive, figure, stem):
    text = archive.read(f"Supplementary_Figure_{figure}.txt").decode()
    block = text.split("/" + stem + ".csv\n", 1)[1]
    rows = [row for row in block.split("\n\n")[0].splitlines() if row and not row.startswith("#")]
    return np.loadtxt(StringIO("\n".join(rows)), delimiter=",", skiprows=1, unpack=True)


def gradient(x, q, beta, k=.2, delta=0., shared=False, chi=1., gap=-.04, order=25):
    """Use independent pair mean and half-difference contrasts for unequal variances."""
    vc, vd = 1 + delta, 1 - delta
    cc, dd = (vc, vd) if shared else (vc*k*k*q, vd*q)
    cd = np.sqrt(vc*vd)*k*q
    weak = gap + chi*(delta + (1-x)*dd - x*cc + (2*x-1)*cd)/3
    z, w = normal(order)
    terms = []
    for sign, v, other, within in [(-1,vd,vc,dd), (1,vc,vd,cc)]:
        a = np.sqrt(chi*beta*(other + (v+within)/2 - 2*cd))
        b = np.sqrt(chi*beta*(v-within)/2)
        t = b[...,None]*z
        score = (beta*gap)[...,None,None] + a[...,None,None]*z[:,None]
        terms.append((expit(score + sign*np.logaddexp(t,-t)[...,None,:]) @ w) @ w)
    bias = (1-x)*(terms[0]-1/3) + x*(terms[1]-2/3)
    return weak, 4.5*bias/beta


def chain(k, cost, omega):
    """Rebuild the m=3 chain at N=10,000 without parameters shared across runs."""
    n = 10000
    x = np.arange(1,n)/n
    # The neutral composition factors use j-1 and N-j-1 for sampling without replacement.
    first, second = three_pool(x, (k*k*x,x,omega*k*x), cost, .01, .1, order=11)
    d = 3*x*(1-x)*n**2/((n-1)*(n-2))
    bias = d*((1-x-1/n)*(first-1/3) + (x-1/n)*(second-2/3))
    return from_logratios(np.log1p(-bias/(1-x)) - np.log1p(bias/x))


def trajectory(game, env, initial, times):
    u, w, k, omega, eta = [(-.04,.01,.8,.4,.8), (.04,-.04,.3,1.,1.)][int(game)]

    def rhs(t, x):
        q = eta*x
        b = [0, (1-2*x)*(1-omega*k*q), q*(1-omega*k-(1+k*k-2*omega*k)*x)][int(env)]
        return x*(1-x)*(u*(1-x)+w*x+b/3)

    sol = solve_ivp(rhs,(0,times[-1]),[initial],t_eval=times,rtol=1e-9,atol=1e-11)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y[0]


def branches(z):
    """Classify interior roots by slope and locate folds independently of the plot grid."""
    for name in ("omega", "eta", "kappa"):
        stem = "figure3_branches" if name=="kappa" else name+"_witness"
        t = table(z,17 if name=="kappa" else 5,stem)[0]
        u,w,k,o,e = {"omega":(-.06,-.01,.75,t,.875), "eta":(-.06,.01,.75,.625,t),
                     "kappa":(-.12,-.04,t,.75,.875)}[name]
        linear = w-u+e*(1-o*k)/3
        quad = e*(1+k*k-2*o*k)/3
        disc = linear**2+4*quad*u
        with np.errstate(invalid="ignore",divide="ignore"):
            lo = -2*u/(linear+np.sqrt(disc))
            hi = (linear+np.sqrt(disc))/(2*quad)
        limit = 1+1e-10 if name=="kappa" else 1-1e-10
        lo,hi = [np.where((a>0)&(a<limit),a,np.nan) for a in (lo,hi)]
        extra = [] if name=="kappa" else [u+0*t]
        save(stem,name+",unstable,stable,"+("H0," if extra else "")+"H1",
             t,lo,hi,*extra,u+linear-quad)

    def field(x,k,s):
        q = .875*x
        if s==0:
            return -.12+.08*x+q*(1-.75*k-(1+k*k-1.5*k)*x)/3
        a,b = three_pool(x,(k*k*q,q,.75*k*q),.12-.08*x,s,np.sqrt(s),order=21)
        return 4.5*((1-x)*(a-1/3)+x*(b-2/3))/s

    for s in (.01,.1):
        stem = f"branches_{s}"
        ks = table(z,5 if s==.01 else 17,stem)[0]
        grid = np.linspace(0.,1.,301)
        values = []
        for k in ks:
            y = field(grid,k,s)
            pair = [np.nan,np.nan]
            for i in np.flatnonzero(y[:-1]*y[1:]<0):
                pair[int(y[i]>0)] = brentq(field,grid[i],grid[i+1],args=(k,s))
            for i in np.flatnonzero(y[1:-1]==0)+1:
                pair[int(y[i-1]>y[i+1])] = grid[i]
            values.append((k,*pair,y[-1]))
        save(stem,"kappa,unstable,stable,H1",*np.asarray(values).T)

    def equations(args,s=None):
        x,k = args[:2]
        if s is None:
            s = args[2]
        # Complex steps avoid subtracting nearly equal gradients at weak intensity.
        def smooth(x, k):
            if s == 0:
                return field(x, k, s)
            z, w = normal(41)
            q = .875*x
            def share(within, sign):
                a = s*(.08*x-.12) + np.sqrt(s*(1.5+.5*within-1.5*k*q))*z[:, None]
                b = np.sqrt(s*(1-within)/2)*z
                return w @ (1/(1+np.exp(-a)*(2*np.cosh(b))**sign)) @ w
            return 4.5*((1-x)*(share(q,1)-1/3)+x*(share(k*k*q,-1)-2/3))/s
        h = 1e-16
        fx = smooth(x+1j*h, k)
        return [fx.real, fx.imag/h, smooth(x, k+1j*h).imag/h]

    transitions, closures = [], []
    for s in (0,.001,.01,.1):
        folds = []
        for guess in ([.7,.08],[.85,.46]):
            sol = root(lambda v: equations(v,s)[:2],guess,tol=1e-11)
            assert np.max(abs(sol.fun))<1e-9 and 0<sol.x[0]<1
            folds.append(sol.x[1])
        endpoints = [np.nan, np.nan]
        if s < .1:
            endpoints = [brentq(lambda k:field(1.,k,s),a,b)
                         for a,b in ((.2,.375),(.375,.55))]
        elif np.max(field(1.,np.linspace(0.,1.,501),s)) >= 0:
            raise ArithmeticError("Unexpected endpoint window.")
        transitions.append([s, folds[0], *endpoints, folds[1], 4 if s < .1 else 2])
    # A grid check of the two empty rows is not a proof of absence of other roots.
    for s in (.3, 1.):
        for k in np.linspace(0., 1., 101):
            if np.max(field(np.linspace(0.,1.,201),k,s)) >= 0:
                raise ArithmeticError("Unexpected positive region.")
        transitions.append([s, *([np.nan]*4), 0])
    save("transition_locations_source",
         "s_zero_means_weak,first_fold,first_C,second_C,second_fold,count",
         *np.array(transitions).T)
    for fn,guess in [(lambda v:np.array(equations([1.,*v]))[[0,2]],[.38,.05]),
                     (equations,[.85,.31,.21])]:
        sol = root(fn,guess,tol=1e-11)
        assert np.max(abs(sol.fun))<1e-9
        closures.append([1., *sol.x] if len(sol.x)==2 else sol.x)
    save("closure_coordinates_source", "x,kappa,s", *np.array(closures).T)


def three_body(z):
    """Sum all sign assignments. Pair recruitment is independent of theta."""
    sigmas = table(z,8,"three_body")[0]
    cols = np.array([triple(46,s,0.,True) for s in sigmas])
    check = np.array([triple(64,s,0.,True) for s in sigmas])
    print("Triple refinement",abs(cols-check).max())
    assert abs(cols-check).max()<1e-12
    a = ndtri(.75)
    leading = -16*a*np.exp(-a*a/2)/(81*np.pi*np.sqrt(2*np.pi))
    save("three_body","sigma,response,asymptote,exchangeable_parity,base_share",
         sigmas,cols[:,0],leading*sigmas**4,cols[:,1],cols[:,2])
    block = z.read("Supplementary_Figure_8.txt").decode().split("x,theta,m,drift\n")[1].split("\n\n")[0]
    x,theta,m,_ = np.genfromtxt(StringIO(block),delimiter=",",unpack=True)
    nodes,w = normal(101)
    pair = 2*x*(1-x)*((expit(-.001+np.sqrt(2)*nodes)@w)-.5)
    first,second = three_pool(.5,(0.,0.,0.),.001,1.,1.,order=81)
    drift = 3*x*(1-x)*((1-x)*(first-1/3+theta*triple(46))+x*(second-2/3))
    with (DATA/"three_body_drift.csv").open("w") as f:
        f.write("x,theta,m,drift\n")
        for u,t,n,v in zip(x,theta,m,np.where(m==2,pair,drift)):
            label = "all" if n==2 else str(int(t))
            f.write(f"{u},{label},{int(n)},{v}\n")


def run(z):
    DATA.mkdir(exist_ok=True)
    branches(z)
    three_body(z)
    for m in (2,3,4):
        stem = f"competition_m{m}"
        x = table(z,1,stem)[0]
        save(stem,"x,H",x,-.04+(m-2)/m*.6*x*(.8-.64*x))
    for p in (.5,1,2):
        stem = f"nonlinear_h{p}"
        x = table(z,2,stem)[0]
        save(stem,"x,weak,full",x,*gradient(x,.6*x**p,np.array(.001)))
    for eta in (.6,1):
        for delta in (-.1,0,.1):
            stem = f"variance_eta{eta}_delta{delta}"
            x = table(z,2,stem)[0]
            save(stem,"x,weak,full",x,*gradient(x,eta*x,np.array(.1),delta=delta))
    game,env,x0,t,_ = table(z,4,"cross_game_trajectories")
    series = np.empty_like(t)
    for g,e,x in np.unique(np.stack([game,env,x0],axis=1),axis=0):
        select = (game==g)&(env==e)&(x0==x)
        series[select] = trajectory(g,e,x,t[select])
    save("cross_game_trajectories","game,environment,x0,tau,x",game,env,x0,t,series)
    for n in (20,100,400):
        stem = f"nonlinear_response_N{n}"
        p = table(z,6,stem)[0]
        j = np.arange(1,n)
        sums = ((j/n)**p[:,None]) @ ((n-j)*(2*j-n))
        save(stem,"h,domega_RC",p,(2/9)*.3*sums/(n*(n-1)*(n-2)))
    omega,counts = table(z,6,"first_passage")[:2]
    curves = {o:chain(.3,.04,o) for o in np.unique(omega)}
    phi = np.array([curves[o][int(j)] for o,j in zip(omega,counts)])
    rho = np.array([curves[o][1] for o in omega])
    save("first_passage","omega,K,p_est,phi_K,rho_C",omega,counts,rho/phi,phi,rho)
    cost,k = table(z,7,"local_reversal")[:2]
    diff = [(chain(b,a,1)-chain(b,a,0))[[1500,6000]] for a,b in zip(cost,k)]
    save("local_reversal","c,kappa,delta_015,delta_060",cost,k,*np.array(diff).T)
    o = table(z,7,"figure4_optima")[0]
    save("figure4_optima","omega,kappa_max_RC,kappa_min_RD,kappa_max_cost",o,0*o,10000*o/29999,o/2)
    x = table(z,16,"figure1_full_kernels")[0]
    z0,w = normal(31)
    pair = 4*(expit(-.00004+np.sqrt(.002*(1-.2*x))[:,None]*z0)@w-.5)/.001
    save("figure1_full_kernels","x,m2_strategy_shared,m2_common_private,m3_strategy_shared,m3_common_private",
         x,pair,pair,*[gradient(x,x,np.array(.001),shared=s)[1] for s in (True,False)])
    x = table(z,18,"figure2_mechanism")[0]
    a,b = .16*x,(.5-x)*.64*x/3
    save("figure2_mechanism","x,mean,allocation,shared_term,total,constant_exposure",
         x,0*x-.04,a,b,a+b-.04,-.04+(.8-.64*x)/3)
    q = table(z,18,"figure2_baseline")[0]
    save("figure2_baseline","q0,H0,H1",q,-.04+.8*q/3,0*q-.04+.16/3)
    beta,chi,_,x = table(z,18,"risk_rays")[:4]
    weak,full = gradient(x,x,beta,k=.3,chi=chi,order=145)
    fine = gradient(x,x,beta,k=.3,chi=chi,order=225)[1]
    print("Ray refinement", np.max(abs(fine-full)))
    assert np.max(abs(fine-full)) < 6.26e-7
    save("risk_rays","beta,chi,sigma,x,H,weak_H",beta,chi,np.sqrt(chi*beta),x,full,weak)
    o = table(z,20,"figure4_basins")[0]
    b = 1-.3*o
    a = 1.09-.6*o
    gap = np.sqrt(b**2-.48*a)
    save("figure4_basins","omega,threshold,destination",o,(b-gap)/(2*a),np.minimum(1,(b+gap)/(2*a)))


if __name__ == "__main__":
    folders = [ROOT,ROOT.parent,ROOT.parent/"Upload"]
    with ZipFile(next(folder/"Source_Data.zip" for folder in folders if (folder/"Source_Data.zip").is_file())) as archive:
        run(archive)
