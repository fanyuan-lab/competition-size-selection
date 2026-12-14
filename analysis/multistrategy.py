import numpy as np
from math import comb
from numpy.polynomial.hermite import hermgauss


def gh_nodes(n):
    x, w = hermgauss(n)
    return x * np.sqrt(2.0), w / np.sqrt(np.pi)


def build_cov(strats, v, h, zeta):
    m = len(strats)
    S = np.eye(m) * v
    for a in range(m):
        for b in range(m):
            if a != b:
                S[a, b] = h + (zeta if strats[a] == strats[b] else 0.0)
    return S


def pool_shares(strats, pi, beta, sigma, v, h, zeta, xg, wg):
    m = len(strats)
    cov = build_cov(strats, v, h, zeta)
    if not np.isfinite(cov).all() or v < 0:
        raise ValueError("Invalid covariance.")
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # Exact sharing can make the covariance singular. Only remove roundoff.
        values, vectors = np.linalg.eigh(cov)
        tol = 8 * m * np.finfo(float).eps * np.max(abs(values))
        if values.min() < -tol:
            raise ValueError("Candidate covariance is indefinite.") from None
        L = vectors * np.sqrt(np.maximum(values, 0.))
    grids = np.meshgrid(*([xg] * m), indexing="ij")
    W = np.ones_like(grids[0])
    for d in range(m):
        shape = [1] * m
        shape[d] = -1
        W = W * wg.reshape(shape)
    U = np.stack([g.ravel() for g in grids], axis=1)
    Z = (L @ U.T).T
    mu = np.array([beta * pi[s] for s in strats])
    logits = mu[None, :] + sigma * Z
    logits -= logits.max(axis=1, keepdims=True)
    F = np.exp(logits)
    Psh = F / F.sum(axis=1, keepdims=True)
    Wf = W.ravel()
    Q = np.zeros(3)
    for a in range(m):
        Q[strats[a]] += np.sum(Wf * Psh[:, a])
    return Q


def hyper_prob(n, comp, N, m):
    num = 1.0
    for ni, ki in zip(n, comp):
        if ki > ni:
            return 0.0
        num *= comb(ni, ki)
    return num / comb(N, m)


def solve(N, m, beta, sigma, v, h, zeta, A, xg, wg):
    states = [(i, j, N - i - j) for i in range(N + 1) for j in range(N + 1 - i)]
    idx = {s: k for k, s in enumerate(states)}
    comps = [(a, b, m - a - b) for a in range(m + 1) for b in range(m + 1 - a)]
    R = np.zeros((len(states), 3))
    for si, n in enumerate(states):
        x = np.array(n) / N
        pi = A @ x
        for comp in comps:
            ph = hyper_prob(n, comp, N, m)
            if ph == 0:
                continue
            strats = [s for s in range(3) for _ in range(comp[s])]
            R[si] += ph * pool_shares(strats, pi, beta, sigma, v, h, zeta, xg, wg)
    corners = {}
    for s in states:
        if s[0] == N:
            corners[s] = 0
        elif s[1] == N:
            corners[s] = 1
        elif s[2] == N:
            corners[s] = 2
    trans = [s for s in states if s not in corners]
    tidx = {s: k for k, s in enumerate(trans)}
    T = len(trans)
    M = np.zeros((T, T))
    b = np.zeros((T, 3))  # b for targets 0,1,2
    for s in trans:
        i = tidx[s]
        n = np.array(s)
        pj = R[idx[s]]
        for j in range(3):
            for hh in range(3):
                p = pj[j] * n[hh] / N
                if p == 0:
                    continue
                s2 = list(s)
                s2[j] += 1
                s2[hh] -= 1
                s2 = tuple(s2)
                if s2 in corners:
                    b[i, corners[s2]] += p
                else:
                    M[i, tidx[s2]] += p
    Amat = np.eye(T) - M
    phi = np.linalg.solve(Amat, b)  # phi[:,target]
    mta = np.linalg.solve(Amat, np.ones(T))
    phi_map = {s: phi[tidx[s]] for s in trans}
    mta_map = {s: mta[tidx[s]] for s in trans}
    return phi_map, mta_map


if __name__ == "__main__":
    a, bb = 0.13, 0.10
    A = np.array([[0.0, -a, bb], [bb, 0.0, -a], [-a, bb, 0.0]])
    N = 9
    beta = 0.2
    chi = 1.0
    sigma = np.sqrt(chi * beta)
    v = 1.0
    h = 0.1
    xg, wg = gh_nodes(13)
    print(f"N={N} beta={beta} sigma={sigma:.4f} h={h}  a={a} b={bb}")
    print(f"{'zeta':>5} {'m':>2} {'phi1(1,4,4)':>12} {'phi1(2,3,4)':>12} {'MTA(center)':>12}")
    for zeta in [0.0, 0.4]:
        for m in [2, 3]:
            phi, mta = solve(N, m, beta, sigma, v, h, zeta, A, xg, wg)
            p144 = phi[(1, 4, 4)][0]
            p234 = phi[(2, 3, 4)][0]
            print(f"{zeta:5.1f} {m:2d} {p144:12.5f} {p234:12.5f} {mta[(3, 3, 3)]:12.3f}")
