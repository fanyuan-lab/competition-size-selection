"""Compare triple sensitivities to finite differences of the finite population chain."""

import numpy as np
from founder_sizes import grid, logratio
from scipy.special import roots_hermitenorm
from scipy.stats import hypergeom

N = 96
x = np.arange(1, N) / N
k = 0.8
variance = 1.25


def triples(order, step):
    # 1/S^3 = integral t^2 exp(-t S) dt / 2. Use log t as the integration coordinate.
    z, w = roots_hermitenorm(order)
    w /= w.sum()
    y = np.arange(-40, 15, step)

    def moment(count, rho, shift, r):
        tW = np.exp(
            y[:, None, None]
            + shift
            + np.sqrt(variance * rho) * z[None, :, None]
            + np.sqrt(variance * (1 - rho)) * z
        )
        F = np.exp(-tW)
        H = F @ w
        J = (F * tW) @ w
        powers = np.ones((count - r + 1, *H.shape))
        np.cumprod(np.broadcast_to(H, powers[1:].shape), axis=0, out=powers[1:])
        return (powers * J**r) @ w

    result = np.zeros((N - 1, N - 1))
    for i in range(2, N):
        C = moment(i, k * k * i / N, -1.38 / N, 2)
        D = moment(N - i, i / N, 0, 1)
        n, d = np.indices((i - 1, N - i))
        n += 2
        d += 1
        m = n + d
        # Choose two C and one D. The factor 1/4 combines the unordered pair and the integral.
        weights = hypergeom.pmf(n, N, i, m) * n * (n - 1) * d / 4
        result[i - 1] = np.bincount(m.ravel(), (weights * (C @ D.T) * step).ravel(), minlength=N + 1)[2:]
    return result


def rates(t):
    u, d = grid(N, 120, t, [1.38], 36, 0.22)[0, :2]
    return u / (1 - x[:, None]), np.exp(logratio(u, d))


p, ref = rates(k)
curves = np.loadtxt("curves.csv", delimiter=",", skiprows=1)
np.testing.assert_allclose(ref, curves[curves[:, 0] == k, 3], rtol=0, atol=1e-10)
T = triples(36, 0.22)
diff = abs(T - triples(28, 0.27)).max()
print("triple refinement", diff)
assert diff < 1e-9
pred = 4 * variance * k * x[:, None] * T
contrib = []
for col in range(N - 1):
    u = (1 - x) * p[:, col]
    d = x * (1 - p[:, col])
    V = np.linalg.inv(np.diag(u + d) - np.diag(u[:-1], 1) - np.diag(d[1:], -1))
    f = V[:, -1] * u[-1]
    assert abs(N * f[0] - ref[col]) < 1e-8
    s = np.diff(np.r_[0, f, 1])
    w = (1 - x) * s[1:] + x * s[:-1]
    contrib.append(N * V[0] * w * pred[:, col])
C = np.array(contrib)
assert not C[0].any() and not C[:, 0].any() and np.all(C[1:, 1:] > 0)


def central(h):
    a, b = rates(k - h)
    c, d = rates(k + h)
    # Use the negative derivative so a loss as sharing increases has a positive sign.
    return (a - c) / (2 * h), (b - d) / (2 * h)


a, b = central(0.0002)
c, d = central(0.0001)
# Extrapolate the two central differences to remove the leading squared-step error.
e, f = (4 * c - a) / 3, (4 * d - b) / 3
err = abs(f - C.sum(1))
print(
    "errors P, Nphi coarse/fine/extrapolated",
    abs(e - pred).max(),
    abs(b - C.sum(1)).max(),
    abs(d - C.sum(1)).max(),
    err.max(),
)
assert abs(e - pred).max() < 1e-8 and err.max() < 1e-6
shares = C[1:] / C[1:].sum(axis=1)[:, None]
m = np.arange(3, 97)
table = np.c_[
    m,
    ref[1:],
    C.sum(1)[1:],
    f[1:],
    err[1:],
    shares.argmax(1) + 1,
    shares @ np.arange(1, 96),
    shares[:, :48].sum(1),
]

np.savetxt(
    "profile.csv",
    table,
    delimiter=",",
    comments="",
    header="m,Nphi,minus_dNphi,finite_difference,abs_error,peak_count,mean_count,fraction_at_or_below_48",
)
i, j = np.indices(T.shape)
np.savetxt(
    "sensitivity_states.csv",
    np.c_[i.ravel() + 1, j.ravel() + 2, T.ravel(), pred.ravel(), e.ravel(), C.T.ravel()],
    delimiter=",",
    comments="",
    header="i,m,E_UC,minus_dP,finite_difference,contribution_to_minus_dNphi",
)
