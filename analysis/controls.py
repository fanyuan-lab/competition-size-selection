"""Supplementary checks of classification, covariance and cyclic stability."""
from itertools import combinations_with_replacement
from math import factorial
import numpy as np
from multistrategy import gh_nodes, pool_shares, solve


def cyclic(omega, order):
    """Half the tangent trace at the centre, in weak time, with iid candidate labels."""
    a, b, beta = .13, .1, .001
    game = np.array([[0,-a,b],[b,0,-a],[-a,b,0]])
    nodes, weights = gh_nodes(order)

    def field(x):
        drift = np.zeros(3)
        for labels in combinations_with_replacement(range(3),3):
            n = np.bincount(labels,minlength=3)
            prob = 6*np.prod([p**k/factorial(k) for p,k in zip(x,n)])
            share = pool_shares(labels,game@x,beta,np.sqrt(beta),1.,.09*omega,
                                .09*(1-omega),nodes,weights)
            drift += prob*(share-n/3)
        return drift/(beta*2/3)

    centre = np.ones(3)/3
    step = 1e-4
    trace = 0.
    for j in range(2):
        d = step*(np.eye(3)[j]-np.eye(3)[2])
        trace += (field(centre+d)[j]-field(centre-d)[j])/(2*step)
    return trace/2


def algebra():
    rng = np.random.default_rng(31009)
    x,vc,vd,u,w = rng.random((5,200))
    cc,dd = vc*u,vd*w
    cd = rng.uniform(-1,1,200)*np.sqrt(cc*dd)
    direct = (1-x)*dd-x*cc+(2*x-1)*cd
    private = (vc-cc)-(vd-dd)
    split = (private-(vc-vd))/2+(.5-x)*(cc+dd-2*cd)
    print("Covariance identity",max(abs(split-direct)))
    np.testing.assert_allclose(direct,split,rtol=0,atol=1e-14)
    x,a,b = rng.uniform(-1,1,(3,1000))
    x = abs(x)
    c = rng.uniform(.05,1,len(x))
    difference = (a+b*x-c*x*x)/c - (a/c*(1-x)+(a+b-c)/c*x+x*(1-x))
    print("Quadratic normalization",max(abs(difference)))
    assert max(abs(difference)) < 3e-14
    for a,b,c in rng.uniform(-1,1,(1500,3)):
        c = abs(c)
        roots = np.roots([-c,b,a])
        # A concave quadratic has at most one interior maximum.
        maximum = a+b*b/(4*c) if 0<b<2*c else max(a,a+b-c)
        count = int(a<0 and maximum>0)+int(a+b-c<0 and maximum>0)
        assert count == sum(np.isreal(t) and 0<t.real<1 for t in roots)


def affine_checks():
    """Compare the weighted state sum with the affine-feedback closed form."""
    from itertools import product

    errors = []
    for n, m, k, omega, q0, eta in product(
        (9, 17, 100), (2, 3, 6), (0., .3, 1.), (-.5, 0., .8), (0., .5), (.6, 1.)
    ):
        j = np.arange(1, n)
        a, scale = (m - 1) / m, (m - 2) / m
        q = q0 + (eta - q0) * j / n
        h = -.04 + scale*q*((n-j-1) - (j-1)*k*k + (2*j-n)*omega*k)/(n-2)
        direct = a * ((n-j) @ h) / (n * (n-1))
        closed = a * (-.02 + scale * (q0*(2-k*k-omega*k)/6
                      + (eta-q0)*(1-k*k)*(n+1)/(12*n)))
        errors.append(abs(direct-closed))
    print("Affine comparisons", len(errors), max(errors))
    assert len(errors) == 324 and max(errors) < 1e-14


def nonlinear_checks():
    """Extrapolate founder response differences at three small positive intensities."""
    from compute_fixation import from_logratios
    from panels import three_pool

    errors = []
    for n in (20, 100):
        j = np.arange(1, n)
        x = j / n
        for power in (.5, 1., 2.):
            q = x**power
            slope = (2/9)*.3*(((n-j)*(2*j-n)) @ q)/(n*(n-1)*(n-2))
            estimates = []
            for beta in (2e-4, 1e-4, 5e-5):
                founders = []
                for o in (.2, .8):
                    a,b = three_pool(x,(.09*q,q,.3*o*q),.04,beta,np.sqrt(beta),order=17)
                    bias = 3*j*(n-j)*((n-j-1)*(a-1/3)+(j-1)*(b-2/3))/(n*(n-1)*(n-2))
                    lr = np.log1p(-bias/(1-x)) - np.log1p(bias/x)
                    founders.append(from_logratios(lr)[1])
                estimates.append((founders[1]-founders[0])/(.6*beta))
            errors.append(abs(2*estimates[-1]-estimates[-2]-slope))
    print("Nonlinear founder extrapolation", max(errors))
    assert max(errors) < 1e-8


def main():
    algebra()
    affine_checks()
    nonlinear_checks()
    o = np.linspace(0,1,9)
    coarse = np.array([cyclic(h,13) for h in o])
    fine = np.array([cyclic(h,19) for h in o[::4]])
    print("Overlap slope discrepancy",max(abs(coarse-(.01*o-.005))))
    print("Overlap refinement",max(abs(fine-coarse[::4])))
    assert max(abs(coarse-(.01*o-.005)))<1e-5
    assert max(abs(fine-coarse[::4]))<1e-8
    game = np.array([[0,-.13,.1],[.1,0,-.13],[-.13,.1,0]])
    for m in (2,3):
        for zeta in (0.,.4):
            vals = []
            for order in (13,19):
                p,t = solve(9,m,.2,np.sqrt(.2),1.,.1,zeta,game,*gh_nodes(order))
                vals.append([p[(1,4,4)][0],t[(3,3,3)]])
            print("Table 5",m,zeta,vals[1])
            np.testing.assert_allclose(*vals,rtol=0,atol=1e-9)


if __name__=="__main__":
    main()
