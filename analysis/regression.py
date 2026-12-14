"""Boundary tests for the numerical kernels and archive checks."""
from decimal import Decimal, localcontext
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from matched import conditional, fixation
from multistrategy import gh_nodes, pool_shares
from panels import critical, three_pool
from pool import full_pool, large_pool, small_pool
from compare import compare, validate


def deterministic(n, m, beta):
    """Reference chain with direct composition sums and 100-digit arithmetic."""
    with localcontext() as context:
        context.prec = 100
        weight = (-Decimal(beta)/25).exp()
        sums = [Decimal(0), Decimal(1)]
        product = Decimal(1)
        for j in range(1, n):
            p = Decimal(0)
            for k in range(m+1):
                count = comb(j, k)*comb(n-j, m-k)
                p += count*k*weight/(k*weight + m-k)/comb(n,m)
            product *= j*(1-p)/((n-j)*p)
            sums.append(sums[-1]+product)
        return np.array([float(y/sums[-1]) for y in sums])


def main():
    for n in (3, 6, 11):
        for m in (2, 3):
            for beta in (0, 1, 400, 2000):
                ref = deterministic(n, m, beta)
                for law in ("mixed", "shared"):
                    phi, err = fixation(n, m, beta, 0, law)
                    np.testing.assert_allclose(phi, ref, rtol=1e-11, atol=0)
                    assert err < 1e-12
    a = critical(np.array([0, 1]), 1, .3, .3)
    np.testing.assert_allclose(a, 0, atol=3e-11)
    np.testing.assert_array_equal(a, critical(np.array([0., 1.]), 1, .3, .3))
    invalid = (.1, .1, .9)
    for fn, args in ((small_pool, (.5, invalid)), (full_pool, (.5, [3], invalid)),
                     (large_pool, (.5, invalid)), (three_pool, (.5, invalid)),
                     (conditional, (.5, 1, 1, *invalid))):
        with np.testing.assert_raises(ValueError):
            fn(*args)
    # Two identical weights competing against a third independent weight.
    nodes, mass = gh_nodes(25)
    p = pool_shares([0,0,1], np.zeros(3), 0, 1, 1, 0, 1, nodes, mass)
    q = mass @ (2/(2+np.exp(nodes[:, None]-nodes))) @ mass
    np.testing.assert_allclose(p, [q,1-q,0], atol=1e-12, rtol=0)
    with np.testing.assert_raises(ValueError):
        pool_shares([0,0,1], np.zeros(3), 0, 1, 1, 0, 1.1, nodes, mass)
    with TemporaryDirectory() as folder:
        path = Path(folder)/"test.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("README.txt", "incomplete")
        with ZipFile(path) as archive, np.testing.assert_raises(ValueError):
            validate(archive)
        csv = path.with_suffix(".csv")
        csv.write_text("x,y\n1,2\n")
        with np.testing.assert_raises(ValueError):
            compare("y,x\n1,2\n", csv)
    print("Boundary checks passed: 48 deterministic chains, covariance, costs and input validation.")


if __name__ == "__main__":
    main()
