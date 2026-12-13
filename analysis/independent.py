"""Independent regressions for recruitment, absorption and three-way dependence."""
from itertools import combinations, product
from math import comb
import numpy as np
from scipy.special import expit, ndtri, roots_legendre
from matched import fixation
from pool import mixed, full_pool, small_pool
from fixation import weak_polynomial


def enumerate_chain(n, m, law):
    """Integrate a full covariance factor over labelled subsets and solve the absorbing chain."""
    nodes, weights = np.polynomial.hermite.hermgauss(18)
    grid = np.array(list(product(nodes * np.sqrt(2), repeat=m)))
    mass = np.prod(list(product(weights / np.sqrt(np.pi), repeat=m)), axis=1)
    matrix = np.zeros((n+1,n+1))
    matrix[0,0] = matrix[n,n] = 1
    for j in range(1,n):
        x = j/n
        recruitment = 0.
        for subset in combinations(range(n),m):
            c = np.array(subset) < j
            cc,dd = (.09*x,x) if law=="mixed" else (1.,1.)
            covariance = np.where(c[:,None] == c, np.where(c,cc,dd), .3*x)
            np.fill_diagonal(covariance,1.)
            vals, vecs = np.linalg.eigh(covariance)
            assert vals.min() > -1e-12
            noise = (grid * np.sqrt(np.maximum(vals,0))) @ vecs.T
            w = np.exp(.35*noise - .04*.4*c)
            recruitment += mass @ (w[:,c].sum(axis=1)/w.sum(axis=1)) / comb(n,m)
        up, down = (1-x)*recruitment, x*(1-recruitment)
        matrix[j,j-1:j+2] = [-down, up+down, -up]
    return np.linalg.solve(matrix,np.eye(n+1)[-1])


def triple(order, sigma=1., cost=.001, details=False):
    """Split the C magnitude at its median and sum the eight sign patterns."""
    t,w = roots_legendre(order)
    a = ndtri(.75)
    def rule(left,right):
        z = left+(right-left)*(t+1)/2
        return z,w*(right-left)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    d,p = rule(0,9)
    result = parity = base = 0.
    for lo,hi,h in [(0,a,-1),(a,9,1)]:
        c,q = rule(lo,hi)
        for i,j,k in product([-1,1],repeat=3):
            logs = np.logaddexp(sigma*j*d[:,None],sigma*k*d)
            share = expit(sigma*i*c[:,None,None]-cost-logs)
            mass = (q @ ((share @ p) @ p))/8
            result += h*j*k*mass
            parity += i*j*k*mass
            base += mass
    if details:
        return result, parity, base
    return result


def main():
    for m in (2,3):
        for law in ("mixed","shared"):
            phi,_ = fixation(6,m,.4,.35,law,61)
            error = max(abs(phi-enumerate_chain(6,m,law)))
            print("N=6",m,law,error)
            assert error < 1e-10
            neutral,_ = fixation(6,m,0.,0.,law)
            np.testing.assert_allclose(neutral,np.arange(7)/6,atol=1e-14,rtol=0)
    for x in (0.,.1,.5,.9,1.):
        cov = mixed(x)
        direct = small_pool(x,cov,sigma=1.,order=120)
        transformed = full_pool(x,[2,3],cov,sigma=1.,order=120,step=.02)
        np.testing.assert_allclose(direct,transformed,atol=1e-9,rtol=0)
    for size, cov in [(1, mixed(.5)), (2, (.1,.1,.9)), (2.5, mixed(.5))]:
        with np.testing.assert_raises(ValueError):
            full_pool(.5, [size], cov)
    for n in (3,8,21,100):
        x = np.arange(n+1)/n
        j = np.arange(1,n)
        for eta,kappa in ((0.,0.),(1.,.3),(1.,1.),(.4,.8)):
            y=x[1:-1]
            f=((n-j-1)*(eta*y-1)-(j-1)*(eta*kappa**2*y-1))/(n-2)
            green=np.minimum.outer(x,y)*(1-np.maximum.outer(x,y))
            direct=n/(n-1)*(green@f)
            closed=n**3*x*(1-x)*weak_polynomial(x,n,eta,kappa)/(12*(n-1)*(n-2))
            np.testing.assert_allclose(direct,closed,atol=1e-12,rtol=0)
    baseline = small_pool(.5,(0,0,0),cost=.001,sigma=1.)[1]
    effect = triple(46)
    assert abs(effect-triple(64)) < 1e-12
    biases = baseline + .375*effect*np.array([-1,0,1])
    assert biases[0] > 0 > biases[2]
    print("Three-way biases at half frequency, theta = -1, 0, 1:",biases)


if __name__ == "__main__":
    main()
