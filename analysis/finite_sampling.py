"""Composition-conditional Laplace quadrature for the moderate-noise example."""

from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import hypergeom, binom


def scan(order, step):
    """Compare binomial sampling (N=0) with finite populations at x=0.75."""
    z, w = roots_hermitenorm(order)
    w = w / w.sum()
    y = np.arange(-35, 30, step)

    def transforms(grid, var):
        t = np.exp(grid[..., None] + np.sqrt(var) * z)
        e = np.exp(-t)
        return e @ w, (t * e) @ w

    cc = 0.75 * 0.55**2
    lc, dc = transforms(y[None, :] - 0.04 + np.sqrt(cc + 0.75) * z[:, None], 1 - cc)
    ld, _ = transforms(y, 0.25)
    rows = []
    # Average conditional shares over the two candidate-count laws.
    for m in range(2, 65):
        n = np.arange(m + 1)
        shares = np.array(
            [0.0]
            + [
                k * step * (w @ np.sum(dc * lc ** (k - 1) * ld ** (m - k), axis=1))
                for k in range(1, m)
            ]
            + [1.0]
        )
        for N in (40, 64, 100, 1000, 10000, 0):
            if N and m > N:
                continue
            prob = hypergeom.pmf(n, N, 3 * N // 4, m) if N else binom.pmf(n, m, 0.75)
            rows.append((N, m, prob @ shares - 0.75))
    return np.array(rows)


if __name__ == "__main__":
    a = scan(32, 0.12)
    b = scan(48, 0.08)
    print("refinement", max(abs(a[:, 2] - b[:, 2])))
    np.savetxt(
        Path(__file__).with_name("finite_sampling.csv"),
        b,
        delimiter=",",
        header="N_zero_means_independent,m,bias",
        comments="",
    )
    for N in np.unique(b[:, 0]):
        v = b[b[:, 0] == N]
        print(N, v[v[:, 2] > 0, 1][:1], v[v[:, 1] == 38, 2])
